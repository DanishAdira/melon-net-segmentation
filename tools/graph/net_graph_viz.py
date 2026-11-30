"""
網目マスクの時系列を「骨格グラフ」と「セルグラフ」に変換し、その変化を可視化する試作スクリプト。

入力: U-Net の網目マスク画像が入ったディレクトリ（ファイル名に YYYYMMDD-HHMM[SS] を含む）
出力:
  out_dir/frames/*.png        各時点のパネル画像（骨格グラフ / セルグラフ / 元画像 or マスク）
  out_dir/net_graph.gif       フレームのアニメーション（--video_formats で gif / mp4 を選択）
  out_dir/net_graph.mp4       同上（mp4）
  out_dir/metrics.csv         各時点のグラフ指標
  out_dir/timeseries/*.png    指標ごとの時系列プロット（1指標1ファイル）
  out_dir/graphs/*.json       （--save_graphs 指定時）各時点のグラフ（node-link形式, GNN用）
  out_dir/skipped_frames.csv  切り抜き画像・マスクが見つからずスキップしたフレームと理由

前処理（ぼかし→二値化→細線化）と分岐点判定（3x3カーネルで中心10+近傍3以上）は既定値では既存実装と同一。
網目が密な領域（密度ムラ）を潰さない設定（推奨。合成網目での検証は synthetic_eval.py）:
  --blur 0 --eps 3 --min_obj 10 --min_hole 4
確率マップ（make_mask.py --save_prob）を入力にする場合はヒステリシス二値化も使える:
  --threshold 127 --low_threshold 64

使い方の例:
  # make_center_crops.py が選んだ画像（crop_selection.json）だけを対象にする（推奨）
  python net_graph_viz.py --src_dir ./masks/melonA --out_dir ./out/melonA \
      --selection ./center/melonA/crop_selection.json --pollination_date 20250815

  # マスクから直接選ぶ（従来の方法）
  python net_graph_viz.py --src_dir ./masks/melonA --out_dir ./out/melonA \
      --per_day --base_times 09:00,13:00,17:00 --day_agg 5 --pollination_date 20250815
"""

import argparse
import sys
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import japanize_matplotlib  # noqa: F401  時系列プロットの日本語表示用
except ImportError:
    pass
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# 網目の解析・描画の本体は net-engine/netcore にある（gradio アプリと共通）
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "net-engine"))
from netcore.analysis.binarize import binarize_image, thin_image  # noqa: E402
from netcore.analysis.graph import build_cell_graph, build_skeleton_graph  # noqa: E402
from netcore.analysis.metrics import (METRIC_LABELS, cell_graph_stats, compute_metrics,  # noqa: E402
                                      edge_length_stats, isolated_component_stats,
                                      legacy_branch_count)
from netcore.io.naming import parse_time  # noqa: E402
from netcore.viz.colors import COL  # noqa: E402
from netcore.viz.draw import draw_cell_graph, draw_skeleton_graph, put  # noqa: E402


# ---------------------------------------------------------------------------
# ファイル選択（既存スクリプトと同じ日時パース規約）
# ---------------------------------------------------------------------------


def list_images(src_dir, exts=(".jpg", ".png")):
    files = [p for p in Path(src_dir).iterdir() if p.suffix.lower() in exts]
    items = [(parse_time(p.stem), p) for p in files]
    items = [(t, p) for t, p in items if t is not None]
    return sorted(items, key=lambda x: x[0])


def select_frames(items, per_day, base_times, day_agg, day_start, day_end,
                  start_date=None, harvest_date=None, base_window=60, mode="nearest"):
    """返り値: [(代表時刻, [画像パス...]), ...]。
    per_day の場合は日ごと・基準時刻ごと（例: 9:00, 16:00 → 1日2時点）に、基準時刻から
    base_window 分以内の画像を day_agg 枚（0 なら全部）。該当画像がない時点は飛ばす。
      mode="nearest": 基準時刻の前後から近い順
      mode="next"   : 基準時刻ちょうど、なければそれ以降に最初に見つかった画像から時刻順"""
    h0, h1 = int(day_start.split(":")[0]), int(day_end.split(":")[0])
    items = [(t, p) for t, p in items if h0 <= t.hour < h1]
    if start_date:
        sd = datetime.strptime(start_date, "%Y%m%d")
        items = [(t, p) for t, p in items if t >= sd]
    if harvest_date:
        hd = datetime.strptime(harvest_date, "%Y%m%d")
        items = [(t, p) for t, p in items if t < hd]
    if not per_day:
        return [(t, [p]) for t, p in items]

    bases = sorted(tuple(map(int, b.split(":"))) for b in base_times)
    by_day = defaultdict(list)
    for t, p in items:
        by_day[t.date()].append((t, p))
    frames = []
    for d in sorted(by_day):
        for bh, bm in bases:
            base = datetime(d.year, d.month, d.day, bh, bm)
            if mode == "next":
                cands = [((t - base).total_seconds(), p) for t, p in by_day[d] if t >= base]
            else:
                cands = [(abs((t - base).total_seconds()), p) for t, p in by_day[d]]
            cands.sort(key=lambda x: x[0])
            if base_window > 0:
                cands = [c for c in cands if c[0] <= base_window * 60]
            if not cands:
                continue
            frames.append((base, [p for _, p in (cands[:day_agg] if day_agg > 0 else cands)]))
    return frames


def frames_from_selection(sel_path, mask_items, crop_dir=None):
    """make_center_crops.py の crop_selection.json からフレームを作る。
    返り値: ([(代表時刻, [マスク], [切り抜き画像]), ...], [(時刻, スキップ理由), ...], per_day)
    マスクと切り抜き画像の両方がそろう画像だけを使い、1枚もなければそのフレームはスキップ。"""
    with open(sel_path) as f:
        sel = json.load(f)
    crop_dir = Path(crop_dir) if crop_dir else Path(sel_path).parent
    mask_index = {t: p for t, p in mask_items}
    frames, skipped = [], []
    for fr in sel["frames"]:
        masks, crops, n_mask, n_crop = [], [], 0, 0
        for im in fr["images"]:
            mp = mask_index.get(datetime.fromisoformat(im["time"]))
            cp = crop_dir / im["crop"]
            n_mask += mp is not None
            n_crop += cp.exists()
            if mp is not None and cp.exists():
                masks.append(mp)
                crops.append(cp)
        if masks:
            frames.append((datetime.strptime(fr["base"], "%Y%m%d-%H%M"), masks, crops))
        else:
            reason = ("切り抜き画像なし" if n_crop == 0 else "マスクなし" if n_mask == 0
                      else "マスクと切り抜き画像の撮影時刻が一致しない")
            skipped.append((fr["base"], reason))
    return frames, skipped, bool(sel.get("per_day"))


# ---------------------------------------------------------------------------
# 前処理
#   既定値（blur=9, low=0, min_obj=0, min_hole=0）は既存実装と同一。
#   blur(9,9) は二値マスクに対しては「線を太らせて小さなセルを埋める」処理になり、
#   網目が密な領域ほど分岐点が消える。--blur 0 と --min_obj / --min_hole の組み合わせを推奨。
# ---------------------------------------------------------------------------


def align_to(ref, img):
    """img を ref に平行移動で合わせる（位相相関）。返り値: (合わせた二値画像, シフト量[px])。
    マスクは画像ごとの YOLO BBox で切り抜かれているので、BBox のずれが網目全体の平行移動になる。"""
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(ref.astype(np.float32), img.astype(np.float32), win)
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    out = cv2.warpAffine(img.astype(np.uint8), M, ref.shape[::-1], flags=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_REPLICATE)
    return out > 0, float(np.hypot(dx, dy))


def load_binary(paths, threshold, align=True, return_info=False, bin_kw=None):
    """複数枚なら二値マスクの多数決で1枚にまとめる（遮蔽・影の一時的なノイズを抑える）。
    ・統合前に、中央の1枚を基準に位相相関で平行移動を合わせる（ずれたまま重ねると
      輪郭がギザギザになり、細線化でひげや小さなループが大量に出るため）
    ・同票（偶数枚で半々）のときは基準の値を使う（>= 0.5 だと和集合側に偏るため）"""
    bins, loaded = [], []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if bins and img.shape != bins[0].shape:
            img = cv2.resize(img, bins[0].shape[::-1], interpolation=cv2.INTER_NEAREST)
        bins.append(binarize_image(img, threshold, **(bin_kw or {})) > 0)
        loaded.append(p)
    if not bins:
        return (None, {}) if return_info else None
    ref_i = len(bins) // 2
    ref = bins[ref_i]
    shifts = [0.0]
    if align and len(bins) > 1:
        aligned = []
        for i, b in enumerate(bins):
            if i == ref_i:
                aligned.append(b)
                continue
            a, sh = align_to(ref, b)
            aligned.append(a)
            shifts.append(sh)
        bins = aligned
    frac = np.mean(np.stack(bins), axis=0)
    vote = (frac > 0.5) | ((frac == 0.5) & ref)
    out = vote.astype(np.uint8) * 255
    # ref_path: 統合後のマスクはこの画像の座標になる（切り抜き画像はこれに対応するものを重ねる）
    info = {"mask_shift_max": max(shifts), "mask_shift_mean": float(np.mean(shifts[1:]))
            if len(shifts) > 1 else 0.0, "ref_path": loaded[ref_i]}
    return (out, info) if return_info else out


# ---------------------------------------------------------------------------
# 骨格グラフ・セルグラフ・指標・描画の本体は netcore にある:
#   netcore.analysis.graph（build_skeleton_graph / build_cell_graph）
#   netcore.analysis.metrics（compute_metrics など・METRIC_LABELS）
#   netcore.viz.draw（draw_skeleton_graph / draw_cell_graph / put）
# ここには時系列のパネル・プロット・動画など、この CLI だけで使うものを残す
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 描画
# ---------------------------------------------------------------------------


def center_crop_original(path, shape, ratio=1.0):
    """元画像を読み込み、マスクと同じ大きさにする。
    ratio=1.0: make_center_crops.py の出力（中心切り抜き済み）をそのまま使う
    ratio=0.5: 果実のBBox切り抜き画像から中央50%を取り出す（既存の合成処理と同じ）"""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if ratio < 1:
        oh, ow = img.shape[:2]
        m = (1 - ratio) / 2
        img = img[int(oh * m):int(oh * (1 - m)), int(ow * m):int(ow * (1 - m))]
    return cv2.resize(img, (shape[1], shape[0]))


def make_panel(G, C, lab, skel01, binary, m, header, s, area_ref, orig=None):
    H, W = skel01.shape
    if orig is not None:
        left = orig.copy()
        left[skel01 == 1] = (0, 0, 255)
    else:
        left = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    left = cv2.resize(left, (W * s, H * s), interpolation=cv2.INTER_NEAREST)
    mid = draw_skeleton_graph(G, (H, W), s)
    right = draw_cell_graph(C, lab, skel01, s, area_ref)
    put(left, "image / mask" if orig is not None else "mask", (8, 20))
    put(mid, f"skeleton graph  J={m['n_junction']}  tips={m['n_end_interior']}", (8, 20))
    put(mid, f"T {m['frac_T']:.2f} / Y {m['frac_Y']:.2f} / X {m['frac_X']:.2f}"
        if m["n_junction"] else "no junction", (8, 40))
    put(right, f"cell graph  cells={m['n_cells_interior']}  "
               f"areaCV={m['cell_area_cv']:.2f}" if m["n_cells_interior"] > 1
        else f"cell graph  cells={m['n_cells_interior']}", (8, 20))
    body = np.hstack([left, np.full((H * s, 6, 3), 255, np.uint8), mid,
                      np.full((H * s, 6, 3), 255, np.uint8), right])
    top = np.full((30, body.shape[1], 3), 255, np.uint8)
    cv2.putText(top, header, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    leg = np.full((26, body.shape[1], 3), 255, np.uint8)
    x = 8
    for name, key in [("vertical edge", "edge_v"), ("horizontal edge", "edge_h"),
                      ("T-junction", "T"), ("Y-junction", "Y"), ("X (deg>=4)", "X"),
                      ("crack tip", "end"), ("ROI-border end", "border_end")]:
        cv2.circle(leg, (x + 6, 13), 6, COL[key], -1, cv2.LINE_AA)
        cv2.putText(leg, name, (x + 16, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1,
                    cv2.LINE_AA)
        x += 22 + 8 * len(name)
    cv2.putText(leg, "cells: color=log area (gray=ROI border)", (x + 4, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    return np.vstack([top, body, leg])


def within_day_consistency(df, cols, sat_frac=0.8, q=0.95):
    """(4) 同じ日の中での順序の崩れ。網目は日内で減らないので、9時 ≤ 13時 ≤ 17時 になるはず。
    daily  : 日ごと・指標ごとの逆転ペア数、最大の相対低下、日内の相対レンジ
    summary: 指標ごとのノイズ下限（日内の相対低下の q 分位点）と、基準時刻ごとの系統的な偏り"""
    d = df.copy()
    d["date"] = d["time"].str[:8]
    d = d.sort_values("time")
    rows = []
    for date, g in d.groupby("date"):
        if len(g) < 2:
            continue
        r = {"date": date, "n_frames": len(g)}
        for c in cols:
            x = g[c].to_numpy(float)
            i, j = np.triu_indices(len(x), 1)
            drops = np.clip(x[i] - x[j], 0, None)              # 早い時刻の方が大きい組
            r[f"{c}_inversions"] = int((drops > 0).sum())      # 3時点なら 0〜3
            r[f"{c}_max_rel_drop"] = float((drops / np.maximum(x[i], 1)).max())
            r[f"{c}_range_rel"] = float((x.max() - x.min()) / max(np.median(x), 1))
        rows.append(r)
    daily = pd.DataFrame(rows)

    # ノイズ下限と時刻ごとの偏りは、形成がほぼ止まった飽和期の日だけで推定する
    # （形成期は日内で本当に増えるので、ばらつきに生育が混ざる）
    summ = []
    for c in cols:
        dm = d.groupby("date")[c].median()
        sat_days = dm[dm >= sat_frac * dm.max()].index if dm.max() > 0 else dm.index[:0]
        s = {"metric": c, "n_sat_days": len(sat_days)}
        if len(daily) and len(sat_days):
            dd = daily[daily["date"].isin(sat_days)]
            s["noise_rel_drop_q"] = float(dd[f"{c}_max_rel_drop"].quantile(q))
            s["inversion_rate"] = float(dd[f"{c}_inversions"].mean() / 3)
            sat = d[d["date"].isin(sat_days)].copy()
            sat["dev"] = sat[c] / sat["date"].map(dm) - 1      # その日の中央値からの相対ずれ
            for bt, v in sat.groupby("base_time")["dev"].median().items():
                s[f"bias_{bt}"] = float(v)
        summ.append(s)
    return daily, pd.DataFrame(summ)


def plot_timeseries(df, xcol, xlabel, out_dir, title, group_col=None):
    """指標ごとに1枚ずつ保存する。group_col 指定時は基準時刻ごとに別の線で描く。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = sorted(df[group_col].unique()) if group_col else [None]
    for col, name in METRIC_LABELS.items():
        if col not in df or df[col].notna().sum() == 0:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for g in groups:
            sub = df if g is None else df[df[group_col] == g]
            ax.plot(sub[xcol], sub[col], marker="o", ms=3,
                    label=None if g is None else f"基準時刻 {g}")
        ax.set_title(f"{name}（{title}）", fontsize=12)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(name)
        ax.grid(alpha=.3)
        if group_col:
            ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / f"{col}.png", dpi=130)
        plt.close(fig)


def save_mp4(panels, path, fps):
    h, w = panels[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        print(f"警告: mp4 を書き出せませんでした ({path})")
        return
    for p in panels:
        writer.write(p if p.shape[:2] == (h, w) else cv2.resize(p, (w, h)))
    writer.release()


def graph_to_json(G, C):
    def clean(d):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()
                if k != "coords"}
    return {
        "skeleton": {"nodes": [dict(id=int(n), **clean(d)) for n, d in G.nodes(data=True)],
                     "edges": [dict(u=int(u), v=int(v), **clean(d))
                               for u, v, d in G.edges(data=True)]},
        "cells": {"nodes": [dict(id=int(n), **clean(d)) for n, d in C.nodes(data=True)],
                  "edges": [dict(u=int(u), v=int(v), **d) for u, v, d in C.edges(data=True)]},
    }


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="網目マスクの時系列をグラフ化して可視化する（試作）")
    ap.add_argument("--src_dir", required=True, help="U-Net の網目マスク画像ディレクトリ")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--selection", default=None,
                    help="make_center_crops.py が出力した crop_selection.json。指定すると、これに載っている"
                         "画像だけを対象にする（--per_day / --base_times などの選択条件は使わない）")
    ap.add_argument("--orig_dir", default=None,
                    help="（任意）元画像のディレクトリ。マスクと同じ撮影日時の画像を重ねる。"
                         "--selection 指定時は省略可（JSON と同じディレクトリを使う）")
    ap.add_argument("--orig_crop", type=float, default=1.0,
                    help="元画像から取り出す中央の割合。make_center_crops.py の出力なら1.0、"
                         "BBox切り抜き画像なら0.5")
    ap.add_argument("--per_day", action="store_true", help="1日を基準時刻ごとのフレームにまとめる")
    ap.add_argument("--base_times", "--base_time", dest="base_times", default="09:00,13:00,17:00",
                    help="per_day時の基準時刻（カンマ区切り）。1日あたりこの数の時点を取る")
    ap.add_argument("--base_window", type=int, default=60,
                    help="基準時刻から何分以内の画像を候補にするか（0なら制限なし）")
    ap.add_argument("--day_agg", type=int, default=5,
                    help="per_day時、基準時刻に近いN枚の二値マスクを多数決で統合")
    ap.add_argument("--day_start", default="06:00")
    ap.add_argument("--day_end", default="18:00")
    ap.add_argument("--start_date", default=None, help="YYYYMMDD")
    ap.add_argument("--harvest_date", default=None, help="YYYYMMDD（この日以降を除外）")
    ap.add_argument("--pollination_date", default=None, help="YYYYMMDD（横軸を交配後日数に）")
    ap.add_argument("--threshold", type=int, default=100)
    ap.add_argument("--no_align", action="store_true",
                    help="複数枚の統合前の位置合わせ（位相相関）を行わない（従来の動作）")
    ap.add_argument("--eps", type=float, default=5,
                    help="分岐点クラスタ統合の距離（既存5px）。網目が密な領域では隣の分岐点まで統合されるので3以下を推奨")
    ap.add_argument("--blur", type=int, default=9,
                    help="二値化前の平均ぼかし（既存9）。0で無効。密な領域のセルを埋めてしまうため0を推奨")
    ap.add_argument("--low_threshold", type=int, default=0,
                    help=">0でヒステリシス二値化（確率マップ入力時。例: --threshold 127 --low_threshold 64）")
    ap.add_argument("--min_obj", type=int, default=0, help="この面積[px]未満の孤立網目片を除去（例: 10）")
    ap.add_argument("--min_hole", type=int, default=0,
                    help="この面積[px]未満の穴を埋める（小さいセルを消さないよう小さく。例: 4）")
    ap.add_argument("--min_spur", type=int, default=6, help="この長さ未満の端点ひげを除去(px)")
    ap.add_argument("--min_cell_area", type=int, default=20)
    ap.add_argument("--t_angle", type=float, default=150, help="最大接合角がこれ以上ならT字、未満ならY字")
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--min_shared_boundary", type=int, default=3,
                    help="セルの隣接とみなす共有境界の最小画素数（交差点での対角接触を除く）")
    ap.add_argument("--min_cells", type=int, default=5,
                    help="セル数がこれ未満の時点ではセルあたりの指標を出さない")
    ap.add_argument("--min_isolated_len", type=int, default=15,
                    help="孤立した線分のうち、これ未満の長さ(px)をノイズ候補として数える")
    ap.add_argument("--consistency_cols", default="skeleton_length,n_junction,n_cells_interior",
                    help="同じ日の中で減らないはずの指標（順序の崩れを調べる）")
    ap.add_argument("--scale", type=int, default=2, help="描画の拡大率")
    ap.add_argument("--max_frames", type=int, default=0, help="0なら全フレーム（多いときは間引く）")
    ap.add_argument("--gif_ms", type=int, default=400, help="1フレームの表示時間(ms)。mp4のfpsにも使う")
    ap.add_argument("--video_formats", default="gif,mp4",
                    help="アニメーションの出力形式（カンマ区切り: gif, mp4）")
    ap.add_argument("--save_graphs", action="store_true", help="各時点のグラフをJSONで保存")
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    if args.save_graphs:
        (out / "graphs").mkdir(exist_ok=True)

    # frames: [(代表時刻, [マスク], [重ねる切り抜き画像の候補])]
    mask_items = list_images(args.src_dir)
    skipped = []
    if args.selection:
        frames, skipped, grouped = frames_from_selection(args.selection, mask_items, args.orig_dir)
        if args.start_date:
            frames = [f for f in frames if f[0] >= datetime.strptime(args.start_date, "%Y%m%d")]
        if args.harvest_date:
            frames = [f for f in frames if f[0] < datetime.strptime(args.harvest_date, "%Y%m%d")]
    else:
        grouped = args.per_day
        base_times = [b.strip() for b in args.base_times.split(",") if b.strip()]
        sel = select_frames(mask_items, args.per_day, base_times,
                            args.day_agg, args.day_start, args.day_end,
                            args.start_date, args.harvest_date, args.base_window)
        orig_index = {t: p for t, p in list_images(args.orig_dir)} if args.orig_dir else {}
        frames = []
        for t, paths in sel:
            # マスク(pr...)と元画像(ct...)は先頭が異なるので、撮影日時で対応付ける
            keys = [parse_time(Path(p).stem) for p in paths]
            frames.append((t, paths, [orig_index[k] for k in keys if k in orig_index]))
    want_orig = bool(args.selection or args.orig_dir)
    if args.max_frames and len(frames) > args.max_frames:
        idx = np.linspace(0, len(frames) - 1, args.max_frames).round().astype(int)
        frames = [frames[i] for i in idx]
    if not frames:
        raise SystemExit("対象画像がありません（ファイル名の日時・時間帯フィルタを確認）")
    poll = datetime.strptime(args.pollination_date, "%Y%m%d") if args.pollination_date else None

    bin_kw = dict(blur=args.blur, low=args.low_threshold, min_obj=args.min_obj,
                  min_hole=args.min_hole)
    rows, panels, cache = [], [], []
    for t, paths, crops in tqdm(frames, desc="graph"):
        binary, align_info = load_binary(paths, args.threshold, align=not args.no_align,
                                         return_info=True, bin_kw=bin_kw)
        if binary is None:
            skipped.append((t.strftime("%Y%m%d-%H%M"), "マスクを読み込めない"))
            continue
        # 切り抜き画像を重ねる設定のときは、見つからないフレームをグラフ化せずに飛ばす
        # 位置合わせの基準にしたマスクと同じ画像の切り抜きを優先する（別の画像だとBBoxのずれ分ずれる）
        ref_path = align_info.pop("ref_path")
        if crops and ref_path in paths:
            i = paths.index(ref_path)
            if i < len(crops):
                crops = [crops[i]] + crops[:i] + crops[i + 1:]
        orig = None
        for cp in crops:
            orig = center_crop_original(cp, binary.shape, args.orig_crop)
            if orig is not None:
                break
        if want_orig and orig is None:
            skipped.append((t.strftime("%Y%m%d-%H%M"),
                            "切り抜き画像を読み込めない" if crops else "切り抜き画像なし"))
            continue
        skel = thin_image(binary)
        skel01 = (skel > 0).astype(np.uint8)
        G = build_skeleton_graph(skel01, eps=args.eps, min_spur=args.min_spur, t_angle=args.t_angle)
        C, lab = build_cell_graph(skel01, args.min_cell_area, args.min_shared_boundary)
        m = compute_metrics(G, C, skel01, args.grid)
        m.update(edge_length_stats(G))
        iso = isolated_component_stats(G, args.min_isolated_len)
        m.update(iso)
        m["tip_ratio_attached"] = (iso["n_end_attached"] / m["n_junction"]
                                   if m["n_junction"] else np.nan)
        m.update(cell_graph_stats(G, C, lab))
        # (1) セルあたりの分岐点数: 3方向分岐が主体なら 2 に近づく（交差主体なら 1）
        m["junctions_per_cell"] = (m["n_junction"] / m["n_cells_interior"]
                                   if m["n_cells_interior"] >= args.min_cells else np.nan)
        # (2) 区画の形の指標 A/ℓ²（正方形 1、正六角形 約2.6）
        m["cell_shape_factor"] = (m["cell_area_mean"] / m["edge_len_mean"] ** 2
                                  if m["n_cells_interior"] >= args.min_cells
                                  and m["edge_len_mean"] > 0 else np.nan)
        m["legacy_branch_points"] = legacy_branch_count(skel, args.eps)
        m["time"] = t.strftime("%Y%m%d-%H%M")
        m["base_time"] = t.strftime("%H:%M") if grouped else ""
        m["n_images"] = len(paths)
        m.update(align_info)
        m["days_after_pollination"] = ((t - poll).total_seconds() / 86400) if poll else np.nan
        rows.append(m)
        cache.append((t, paths, binary, skel01, G, C, lab, m, orig))
        if args.save_graphs:
            with open(out / "graphs" / f"{m['time']}.json", "w") as f:
                json.dump(graph_to_json(G, C), f)

    if skipped:
        pd.DataFrame(skipped, columns=["time", "reason"]).to_csv(out / "skipped_frames.csv",
                                                                 index=False)
        print(f"{len(skipped)} フレームをスキップしました (see {out / 'skipped_frames.csv'})")
    if not cache:
        raise SystemExit("グラフ化できるフレームがありません")

    # セルの色を全フレーム共通のスケールにする（面積の変化が色で見えるように）
    all_areas = [d["area"] for *_, C, _, _, _ in cache for _, d in C.nodes(data=True)
                 if not d["border"] and not d["tiny"]]
    area_ref = max(np.percentile(all_areas, 99), 2) if all_areas else 2

    for t, paths, binary, skel01, G, C, lab, m, orig in cache:
        dap = f"  DAP {m['days_after_pollination']:.1f}" if poll else ""
        header = f"{m['time']}{dap}   legacy branch points = {m['legacy_branch_points']}"
        panel = make_panel(G, C, lab, skel01, binary, m, header, args.scale, area_ref, orig)
        cv2.imwrite(str(out / "frames" / f"{m['time']}.png"), panel)
        panels.append(panel)

    df = pd.DataFrame(rows)
    first = ["time", "base_time", "days_after_pollination", "n_images", "mask_shift_max",
             "legacy_branch_points"]
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(out / "metrics.csv", index=False)

    multi_base = grouped and df["base_time"].nunique() > 1
    if multi_base:
        cols = [c.strip() for c in args.consistency_cols.split(",") if c.strip() in df]
        daily, summary = within_day_consistency(df, cols)
        daily.to_csv(out / "daily_consistency.csv", index=False)
        summary.to_csv(out / "consistency_summary.csv", index=False)

    xcol, xlabel = ("days_after_pollination", "交配後日数 [日]") if poll else ("frame", "フレーム番号")
    if not poll:
        df["frame"] = range(len(df))
    plot_timeseries(df, xcol, xlabel, out / "timeseries", Path(args.src_dir).name,
                    group_col="base_time" if multi_base else None)

    formats = {f.strip().lower() for f in args.video_formats.split(",") if f.strip()}
    if panels and "gif" in formats:
        imgs = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)) for p in panels]
        imgs[0].save(out / "net_graph.gif", save_all=True, append_images=imgs[1:],
                     duration=args.gif_ms, loop=0, optimize=True)
    if panels and "mp4" in formats:
        save_mp4(panels, out / "net_graph.mp4", 1000 / args.gif_ms)
    print(f"done: {len(df)} frames -> {out}")


if __name__ == "__main__":
    main()
