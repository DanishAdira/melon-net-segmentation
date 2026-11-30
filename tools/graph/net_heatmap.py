"""
網目マスクから「分岐点のヒートマップ」を作るスクリプト。

1枚につき、次の3つを横に並べた画像を保存する。
  左  : 中央切り抜き画像（--crop を省略した場合はマスク）
  中央: 細線（白）、分岐点（赤）、線幅が太い線分（黄）を重ねた画像
  右  : グリッドごとの分岐点数のヒートマップ（数値付き）

あわせて、グリッドごとの分岐点数・網目密度・線幅の中央値を CSV に保存する。

処理は net_graph_viz.py と同じ関数を使う（このファイルを net_graph_viz.py と同じフォルダに置く）。
  二値化 → 細線化 → 骨格グラフ（分岐点 = 骨格グラフの分岐点のうち、ひげ除去後も分岐のもの）
後処理の既定値は net_graph_viz.py の推奨設定（--blur 0 --eps 3 --min_obj 10 --min_hole 4）。

線幅の測り方:
  細線上の距離変換×2 を線幅とする。ただし分岐点の位置では距離変換が大きくなるので、
  分岐点–分岐点を結ぶ線分のうち長さ --min_edge_len 以上のものについて、両端から --trim px 以上
  離れた画素だけで中央値を取る（そうしないと、分岐点の周りや短い線分ばかりが「太い」と判定される）。
  その線幅が上位 (100 - --thick_pct)% の線分を「太い線分」として黄色で表示する。

使い方:
  # 1枚
  python net_heatmap.py --mask mask.png --crop crop.jpg --out_dir ./heatmap
  # ディレクトリ（マスクと切り抜きは、ファイル名の撮影日時 YYYYMMDD-HHMM[SS] で対応付ける）
  python net_heatmap.py --mask_dir ./ct/melonA/mask --crop_dir ./ct/melonA/crop --out_dir ./heatmap/melonA
  # 時系列で色をそろえる場合は --vmax を固定する（例: --vmax 15）
"""

import argparse
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.append(str(Path(__file__).resolve().parent))
from net_graph_viz import list_images  # noqa: E402
# 解析・グリッド集計・描画は netcore（gradio アプリと共通。net_graph_viz がパスを追加済み）
from netcore.analysis.binarize import binarize_image, thin_image  # noqa: E402
from netcore.analysis.graph import build_skeleton_graph  # noqa: E402
from netcore.analysis.heatmap import grid_stats  # noqa: E402
from netcore.viz.heatmap import make_figure  # noqa: E402


def analyze(mask, args):
    """マスクから二値画像・細線・骨格グラフ・分岐点座標・線幅マップを作る。"""
    b = binarize_image(mask, args.threshold, blur=args.blur, low=args.low_threshold,
                       min_obj=args.min_obj, min_hole=args.min_hole)
    skel01 = (thin_image(b) > 0).astype(np.uint8)
    G = build_skeleton_graph(skel01, eps=args.eps, min_spur=args.min_spur)
    J = np.array([(d["y"], d["x"]) for _, d in G.nodes(data=True)
                  if d["kind"] == "junction" and d.get("jtype") != "pass"], float).reshape(-1, 2)
    width = cv2.distanceTransform((b > 0).astype(np.uint8), cv2.DIST_L2, 5) * 2
    return b, skel01, G, J, width


def edge_widths(G, width, min_len, trim):
    """分岐点–分岐点の線分ごとに、両端から trim px 以上離れた画素の線幅の中央値を返す。
    返り値: [(線分の画素座標, 線幅), ...]"""
    out = []
    nodes = G.nodes
    for u, v, e in G.edges(data=True):
        if (u == v or nodes[u]["kind"] != "junction" or nodes[v]["kind"] != "junction"
                or e["length"] < min_len):
            continue
        c = e["coords"]
        du = np.hypot(c[:, 0] - nodes[u]["y"], c[:, 1] - nodes[u]["x"])
        dv = np.hypot(c[:, 0] - nodes[v]["y"], c[:, 1] - nodes[v]["x"])
        mid = c[(du > trim) & (dv > trim)]
        if len(mid) >= 3:
            out.append((c, float(np.median(width[mid[:, 0], mid[:, 1]]))))
    return out


def process(mask_path, crop_path, args, out_dir):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"マスクを読み込めません: {mask_path}")
    base = cv2.imread(str(crop_path)) if crop_path else None
    if base is None:
        base = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    b, skel01, G, J, width = analyze(mask, args)
    ew = edge_widths(G, width, args.min_edge_len, args.trim)
    if ew:
        thr = float(np.percentile([w for _, w in ew], args.thick_pct))
        thick_edges = [c for c, w in ew if w >= thr]
    else:
        thr, thick_edges = np.nan, []
    cnt, dens, wid, ys, xs = grid_stats(b, skel01, J, width, args.grid)
    fig, top = make_figure(base, skel01, J, thick_edges, cnt, ys, xs, args.scale, args.vmax,
                           args.alpha)

    stem = Path(mask_path).stem
    header = np.full((30, fig.shape[1], 3), 255, np.uint8)
    cv2.putText(header, f"{stem}   junctions={len(J)}   grid={args.grid}x{args.grid}   "
                        f"color max={top}   thick edge width>={thr:.1f}px",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / f"{stem}_heatmap.png"), np.vstack([header, fig]))

    rows = [{"file": Path(mask_path).name, "row": i, "col": j, "junctions": int(cnt[i, j]),
             "net_density": dens[i, j], "median_width": wid[i, j]}
            for i in range(args.grid) for j in range(args.grid)]
    summary = {"file": Path(mask_path).name, "junctions": len(J),
               "grid_cv_junction": float(cnt.std() / cnt.mean()) if cnt.mean() > 0 else np.nan,
               "net_density": float((b > 0).mean()),
               "thick_edge_threshold": thr, "n_thick_edges": len(thick_edges), "n_edges_measured": len(ew)}
    return rows, summary


def main():
    ap = argparse.ArgumentParser(description="網目マスクから分岐点のヒートマップを作る")
    ap.add_argument("--mask", help="マスク画像（1枚）")
    ap.add_argument("--crop", help="（任意）重ねる中央切り抜き画像（1枚）")
    ap.add_argument("--mask_dir", help="マスク画像のディレクトリ（まとめて処理）")
    ap.add_argument("--crop_dir", help="（任意）中央切り抜き画像のディレクトリ。撮影日時で対応付ける")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--grid", type=int, default=8, help="グリッドの分割数（grid x grid）")
    ap.add_argument("--vmax", type=int, default=0,
                    help="ヒートマップの色の上限（分岐点数）。0 なら画像ごとの最大値。時系列で比べるときは固定する")
    ap.add_argument("--alpha", type=float, default=0.55, help="ヒートマップの不透明度")
    ap.add_argument("--scale", type=int, default=2, help="出力画像の拡大率（マスクに対する倍率）")
    ap.add_argument("--thick_pct", type=float, default=85,
                    help="線幅がこのパーセンタイル以上の線分を「太い線分」として表示")
    ap.add_argument("--min_edge_len", type=int, default=12, help="線幅を測る線分の最小長 [px]")
    ap.add_argument("--trim", type=float, default=4, help="線幅を測るとき、両端から除く距離 [px]")
    # 後処理（net_graph_viz.py と同じ。既定値は推奨設定）
    ap.add_argument("--threshold", type=int, default=100)
    ap.add_argument("--low_threshold", type=int, default=0)
    ap.add_argument("--blur", type=int, default=0)
    ap.add_argument("--min_obj", type=int, default=10)
    ap.add_argument("--min_hole", type=int, default=4)
    ap.add_argument("--eps", type=float, default=3)
    ap.add_argument("--min_spur", type=int, default=6)
    args = ap.parse_args()
    args.vmax = args.vmax or None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mask:
        pairs = [(Path(args.mask), Path(args.crop) if args.crop else None)]
    elif args.mask_dir:
        crops = {t: p for t, p in list_images(args.crop_dir)} if args.crop_dir else {}
        pairs = [(p, crops.get(t)) for t, p in list_images(args.mask_dir)]
        if not pairs:
            raise SystemExit("マスク画像が見つかりません（ファイル名に撮影日時が必要）")
    else:
        raise SystemExit("--mask か --mask_dir を指定してください")

    all_rows, summaries = [], []
    for mask_path, crop_path in pairs:
        try:
            rows, summary = process(mask_path, crop_path, args, out_dir)
        except Exception as e:
            print(f"skip {mask_path.name}: {e}")
            continue
        all_rows += rows
        summaries.append(summary)
        print(f"{mask_path.name}: junctions={summary['junctions']}  "
              f"grid_cv={summary['grid_cv_junction']:.2f}")

    pd.DataFrame(all_rows).to_csv(out_dir / "grid_junctions.csv", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / "summary.csv", index=False)
    print(f"done: {len(summaries)} images -> {out_dir}")


if __name__ == "__main__":
    main()
