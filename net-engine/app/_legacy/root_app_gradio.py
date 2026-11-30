"""
make_ct_mask_skeleton_prob.py と net_graph_viz.py の処理を、gradio の UI 上で1枚ずつ実行するアプリ。

入力: 元画像（YOLO で果実を検出して切り抜く。検出を使わず入力全体を果実として扱うことも可）
      入力画像は「アプリを動かしているマシン（Ubuntu）」のファイルを UI 上のファイルブラウザで選ぶ。
      パスを直接入力することもできる。ブラウザ側（Windows）からのアップロードは不要。
出力（それぞれ表示するか選択可）:
  果実領域 / 中央切り抜き / マスク / 細線化 / オーバーレイ / 骨格グラフ / セルグラフ / 分岐点ヒートマップ、
  果実領域は U-Net に入力する前の果実全体（YOLO の BBox で切り抜いたもの。検出オフなら入力全体）を
  元の解像度のまま出力する（U-Net 入力時のリサイズ・正規化は掛けない）。
  指標の表、まとめてダウンロード（zip）
  分岐点ヒートマップは net_heatmap.py の右側の図（グリッドごとの分岐点数、数値付き）のみを出力し、
  グリッドごとの分岐点数・網目密度・線幅の中央値を CSV（_heatmap_grid.csv）にも保存する。
  保存先ディレクトリ（Ubuntu 上）を指定すると、同じファイルをそこにも保存する。
  保存先は入力ファイル名の撮影日時（YYYYMMDD-HHMM）で 保存先/YYYY/MM 以下に振り分ける
  （例: 22-27_01_HDR_20260218-1000.jpg → 保存先/2026/02）。その下を種類別・画像ごとに分けることも可。
  撮影日時を読めないファイル名は 保存先/unknown_date に保存する。
  オーバーレイは「中央切り抜き・マスク・細線・分岐点と端点」から重ねるものを選ぶ。

処理は既存スクリプトと同じ関数を使う:
  切り抜き      : make_center_crops.py（YOLO の最初の BBox → 中央 crop_ratio）
  マスク        : make_ct_mask_skeleton_prob.py（= make_mask_probability_map.py --out_size 256）
  細線化・グラフ : net_graph_viz.py（二値化 → skeletonize → 骨格グラフ / セルグラフ / 指標）
後処理の既定値は net_graph_viz.py の推奨設定（--blur 0 --eps 3 --min_obj 10 --min_hole 4）。
U-Net の推論結果は入力画像と切り抜き・マスクの設定が同じ間キャッシュするので、後処理の値だけを
変えて再実行すると推論は省略される。

使い方:
  pip install gradio            # FileExplorer を使うので gradio 4 以上
  python net-engine/app/net_app_gradio.py --model_path net-engine/models/best_model.pth \
      --data_root /home/hidayat/data
  # VS Code の Remote-SSH ならポート 7860 が自動転送されるので、Windows のブラウザで
  # http://localhost:7860 を開く（処理とファイルの読み書きはすべて Ubuntu 側で行われる）

注意: ファイルブラウザは --data_root 以下を UI に公開する。--share（gradio の公開リンク）や
      --host 0.0.0.0 と組み合わせると、そのディレクトリを外部から閲覧できてしまうので使わないこと。
"""

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# 処理本体は tools/graph のスクリプトを使う（このファイルは net-engine/app に置く）
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "tools" / "graph"))
from make_ct_mask_skeleton import load_unet  # noqa: E402  (tools/segmentation と net-engine もパスに追加する)
from make_ct_mask_skeleton_prob import predict_mask_prob  # noqa: E402
from make_center_crops import YOLO_PATH, center_crop, crop_bbox, detect_bbox, out_name  # noqa: E402
from mask_skeleton_overlay import COL as OV_COL  # noqa: E402
from net_graph_viz import (COL, METRIC_LABELS, binarize_image, build_cell_graph,  # noqa: E402
                           build_skeleton_graph, cell_graph_stats, compute_metrics,
                           draw_cell_graph, draw_skeleton_graph, edge_length_stats,
                           isolated_component_stats, legacy_branch_count, parse_time, put,
                           thin_image)
from net_heatmap import grid_stats, make_figure as make_heatmap_figure  # noqa: E402
from augmentations import get_augmentation_validation  # noqa: E402

OUTPUTS = ["果実領域", "中央切り抜き", "マスク", "細線化", "オーバーレイ", "骨格グラフ", "セルグラフ", "分岐点ヒートマップ"]
LAYERS = ["中央切り抜き", "マスク", "細線", "分岐点・端点"]
FILE_TAGS = {"果実領域": "fruit", "中央切り抜き": "crop", "マスク": "mask", "細線化": "skeleton", "オーバーレイ": "overlay",
             "骨格グラフ": "skeleton_graph", "セルグラフ": "cell_graph", "分岐点ヒートマップ": "heatmap"}
# 保存先の構成（撮影日時はファイル名の YYYYMMDD-HHMM から読む）
SAVE_LAYOUTS = ["年/月", "年/月/種類別", "年/月/画像ごと"]
UNKNOWN_DATE_DIR = "unknown_date"
MASK_ALPHA = 0.4


def green_lut():
    """ヒートマップ用のグリーン系カラーマップ（少ない = 淡い緑 → 多い = 濃い緑）。BGR の 256x1x3。"""
    anchors = [(0.0, (225, 245, 215)), (0.5, (110, 190, 110)), (1.0, (0, 85, 35))]   # (位置, RGB)
    x = np.linspace(0, 1, 256)
    rgb = np.stack([np.interp(x, [a for a, _ in anchors], [c[i] for _, c in anchors]) for i in range(3)], 1)
    return rgb[:, ::-1].round().astype(np.uint8).reshape(256, 1, 3)


HEAT_CMAP = green_lut()

LEGEND = """
**果実領域**: U-Net に入力する前の果実全体（YOLO の BBox で切り抜いたもの。元の解像度）
**オーバーレイ**: 緑の半透明 = マスク / 赤 = 細線 / 点 = 分岐点・端点（色は骨格グラフと同じ）
**骨格グラフ**: 線分 青 = 縦方向 / 橙 = 横方向。点 赤 = T字分岐 / 緑 = Y字分岐 / 紫 = X字（次数4以上）/
白 = その他の分岐 / 灰 = ひげ除去で分岐でなくなった点 / 黄 = 亀裂の先端 / 濃い灰 = 切り抜きの縁で切れた端点
**セルグラフ**: セルの色 = log(面積)（暗い灰色 = 縁に接するセル・極小セル）、白い点と線 = 内部セルとその隣接
**分岐点ヒートマップ**: 中央切り抜きに重ねた、グリッドごとの分岐点数（数値付き。色の上限は「色の上限」、0 なら画像ごとの最大値）
"""

ARGS = None          # 起動時の引数（モデルのパス）
_MODELS = {}         # 読み込んだモデル
_CACHE = {"key": None, "value": None}   # 直前の推論結果


def get_models():
    if not _MODELS:
        from ultralytics import YOLO
        _MODELS["yolo"] = YOLO(ARGS.yolo_path)
        _MODELS["unet"], _MODELS["device"] = load_unet(ARGS.model_path)
    return _MODELS


def infer(path, use_yolo, conf, crop_ratio, size, out_size, legacy_scale, save_prob):
    """果実領域（BGR。U-Net に入力する前の果実全体）・中央切り抜き（BGR）・マスク（0-255）を返す。
    設定が同じなら前回の結果を使う。"""
    key = (path, use_yolo, conf, crop_ratio, size, out_size, legacy_scale, save_prob)
    if _CACHE["key"] == key:
        return _CACHE["value"]
    m = get_models()
    image = np.array(Image.open(path).convert("RGB"))
    if use_yolo:
        xyxyn = detect_bbox(m["yolo"], path, conf)
        if xyxyn is None:
            raise gr.Error("果実を検出できませんでした（信頼度の下限を下げるか、YOLO 検出をオフにしてください）")
        fruit = crop_bbox(image, xyxyn)
        if fruit.size == 0:
            raise gr.Error("検出した BBox が空でした")
    else:
        fruit = image

    center = center_crop(fruit, crop_ratio)
    if size > 0:
        center = cv2.resize(center, (size, size), interpolation=cv2.INTER_AREA)
    center_bgr = cv2.cvtColor(center, cv2.COLOR_RGB2BGR)

    transform = get_augmentation_validation(match_train_scale=not legacy_scale)
    mask = predict_mask_prob(m["unet"], transform, m["device"], fruit, out_size, save_prob)
    fruit_bgr = cv2.cvtColor(fruit, cv2.COLOR_RGB2BGR)
    _CACHE.update(key=key, value=(fruit_bgr, center_bgr, mask))
    return fruit_bgr, center_bgr, mask


def analyze(mask, p):
    """net_graph_viz.py の main と同じ手順で細線化・グラフ化・指標計算を行う。"""
    binary = binarize_image(mask, p["threshold"], blur=p["blur"], low=p["low_threshold"],
                            min_obj=p["min_obj"], min_hole=p["min_hole"])
    skel = thin_image(binary)
    skel01 = (skel > 0).astype(np.uint8)
    G = build_skeleton_graph(skel01, eps=p["eps"], min_spur=p["min_spur"], t_angle=p["t_angle"])
    C, lab = build_cell_graph(skel01, p["min_cell_area"], p["min_shared_boundary"])
    m = compute_metrics(G, C, skel01, p["grid"])
    m.update(edge_length_stats(G))
    iso = isolated_component_stats(G, p["min_isolated_len"])
    m.update(iso)
    m["tip_ratio_attached"] = iso["n_end_attached"] / m["n_junction"] if m["n_junction"] else np.nan
    m.update(cell_graph_stats(G, C, lab))
    m["junctions_per_cell"] = (m["n_junction"] / m["n_cells_interior"]
                               if m["n_cells_interior"] >= p["min_cells"] else np.nan)
    m["cell_shape_factor"] = (m["cell_area_mean"] / m["edge_len_mean"] ** 2
                              if m["n_cells_interior"] >= p["min_cells"] and m["edge_len_mean"] > 0
                              else np.nan)
    m["legacy_branch_points"] = legacy_branch_count(skel, p["eps"])
    return binary, skel, skel01, G, C, lab, m


def make_heatmap(center_bgr, binary, skel01, G, hp, scale, stem):
    """net_heatmap.py と同じ手順で、グリッドごとの分岐点数のヒートマップ（数値付き）を作る。
    分岐点 = 骨格グラフの分岐点のうち、ひげ除去後も分岐のもの（jtype が pass でないもの）。
    返り値: (ヒートマップ画像, グリッドごとの分岐点数・網目密度・線幅の中央値の表)"""
    J = np.array([(d["y"], d["x"]) for _, d in G.nodes(data=True)
                  if d["kind"] == "junction" and d.get("jtype") != "pass"], float).reshape(-1, 2)
    width = cv2.distanceTransform((binary > 0).astype(np.uint8), cv2.DIST_L2, 5) * 2
    cnt, dens, wid, ys, xs = grid_stats(binary, skel01, J, width, hp["grid"])
    fig, top = make_heatmap_figure(center_bgr, skel01, J, [], cnt, ys, xs, scale,
                                   hp["vmax"] or None, hp["alpha"], HEAT_CMAP)
    heat = fig[:, -skel01.shape[1] * scale:]   # net_heatmap の3枚組の右端（ヒートマップ）だけ使う
    header = np.full((44, heat.shape[1], 3), 255, np.uint8)
    for k, txt in enumerate([stem, f"junctions={len(J)}  grid={hp['grid']}x{hp['grid']}  color max={top}"]):
        cv2.putText(header, txt, (6, 17 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1,
                    cv2.LINE_AA)
    g = hp["grid"]
    grid_df = pd.DataFrame([{"row": i, "col": j, "junctions": int(cnt[i, j]),
                             "net_density": dens[i, j], "median_width": wid[i, j]}
                            for i in range(g) for j in range(g)])
    return np.vstack([header, heat]), grid_df


def make_overlay(center_bgr, mask, skel, G, layers):
    """選んだものを中央切り抜きの解像度で重ねる（中央切り抜きを選ばなければ黒地）。"""
    h, w = center_bgr.shape[:2]
    img = center_bgr.copy() if "中央切り抜き" in layers else np.zeros_like(center_bgr)
    up = lambda im: cv2.resize(im, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    if "マスク" in layers:
        raw = up(mask)
        tint = np.full_like(img, OV_COL["mask"])
        img[raw] = cv2.addWeighted(img, 1 - MASK_ALPHA, tint, MASK_ALPHA, 0)[raw]
    if "細線" in layers:
        img[up(skel)] = OV_COL["on"]
    if "分岐点・端点" in layers:
        sy, sx = h / skel.shape[0], w / skel.shape[1]
        r = max(3, int(round(1.5 * sx)))
        for _, d in G.nodes(data=True):
            key = d.get("jtype", d["kind"]) if d["kind"] == "junction" else d["kind"]
            cv2.circle(img, (int((d["x"] + 0.5) * sx), int((d["y"] + 0.5) * sy)), r, COL[key], -1,
                       cv2.LINE_AA)
    return img


def save_dated(files, src, prefix, save_dir, layout):
    """files: [(種類, パス)] を、入力ファイル名の撮影日時で save_dir/YYYY/MM 以下に振り分けてコピーする。
      年/月          : save_dir/YYYY/MM/ファイル
      年/月/種類別    : save_dir/YYYY/MM/{crop,mask,skeleton,...}/ファイル（バッチ処理の出力と同じ分け方）
      年/月/画像ごと  : save_dir/YYYY/MM/{prefix}_{元のファイル名}/ファイル
    撮影日時を読めないファイル名は save_dir/unknown_date 以下に保存する。返り値: (保存先, 日時を読めたか)"""
    t = parse_time(src.stem)
    base = Path(save_dir).expanduser() / (Path(f"{t:%Y}", f"{t:%m}") if t else Path(UNKNOWN_DATE_DIR))
    for tag, f in files:
        if layout == "年/月/種類別":
            d = base / tag
        elif layout == "年/月/画像ごと":
            d = base / out_name(src, prefix, "")
        else:
            d = base
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, d / f.name)
    return base, t is not None


def metrics_table(m):
    rows = [(name, m[col]) for col, name in METRIC_LABELS.items() if col in m]
    return pd.DataFrame(
        [(n, f"{v:.4g}" if isinstance(v, float) else v) for n, v in rows], columns=["指標", "値"])


# ---------------------------------------------------------------------------
# サーバ（Ubuntu）側のファイル選択
# ---------------------------------------------------------------------------
def on_select(selected):
    """ファイルブラウザで選んだファイルを、パス欄とプレビューに反映する。
    プレビューは numpy 配列で返すので、gradio の allowed_paths の設定は不要。"""
    if not selected:
        return gr.update(), None
    path = selected[0] if isinstance(selected, list) else selected
    if Path(path).is_dir():
        return gr.update(), None
    return path, preview_image(path)


def preview_image(path):
    """パス欄の画像を読み込んでプレビュー用に返す（読めなければ None）。"""
    try:
        p = Path(str(path).strip())
        return np.array(Image.open(p).convert("RGB")) if p.is_file() else None
    except Exception:
        return None


def run(path, outputs, layers, prefix, save_dir, save_layout, use_yolo, conf, crop_ratio, size, out_size,
        legacy_scale, save_prob, threshold, blur, low_threshold, min_obj, min_hole, eps, min_spur,
        t_angle, min_cell_area, min_shared_boundary, grid, min_cells, min_isolated_len, scale,
        heat_grid, heat_vmax, heat_alpha):
    path = str(path or "").strip()
    if not path:
        raise gr.Error("入力画像を選ぶか、パスを入力してください")
    if not Path(path).is_file():
        raise gr.Error(f"ファイルが見つかりません: {path}")
    p = dict(threshold=int(threshold), blur=int(blur), low_threshold=int(low_threshold),
             min_obj=int(min_obj), min_hole=int(min_hole), eps=float(eps), min_spur=int(min_spur),
             t_angle=float(t_angle), min_cell_area=int(min_cell_area),
             min_shared_boundary=int(min_shared_boundary), grid=int(grid), min_cells=int(min_cells),
             min_isolated_len=int(min_isolated_len))
    fruit_bgr, center_bgr, mask = infer(path, use_yolo, float(conf), float(crop_ratio), int(size),
                             int(out_size), legacy_scale, save_prob)
    binary, skel, skel01, G, C, lab, m = analyze(mask, p)
    s = max(1, int(scale))
    hp = dict(grid=max(1, int(heat_grid)), vmax=int(heat_vmax), alpha=float(heat_alpha))
    src = Path(path)
    grid_df = None

    images = {}   # 名前: BGR 画像
    if "果実領域" in outputs:
        images["果実領域"] = fruit_bgr
    if "中央切り抜き" in outputs:
        images["中央切り抜き"] = center_bgr
    if "マスク" in outputs:
        images["マスク"] = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    if "細線化" in outputs:
        images["細線化"] = cv2.cvtColor(skel, cv2.COLOR_GRAY2BGR)
    if "オーバーレイ" in outputs:
        images["オーバーレイ"] = make_overlay(center_bgr, mask, skel, G, layers)
    if "骨格グラフ" in outputs:
        g = draw_skeleton_graph(G, skel01.shape, s)
        put(g, f"J={m['n_junction']}  tips={m['n_end_interior']}", (8, 20))
        if m["n_junction"]:
            put(g, f"T {m['frac_T']:.2f} / Y {m['frac_Y']:.2f} / X {m['frac_X']:.2f}", (8, 40))
        images["骨格グラフ"] = g
    if "セルグラフ" in outputs:
        areas = [d["area"] for _, d in C.nodes(data=True) if not d["border"] and not d["tiny"]]
        area_ref = max(np.percentile(areas, 99), 2) if areas else 2
        c = draw_cell_graph(C, lab, skel01, s, area_ref)
        put(c, f"cells={m['n_cells_interior']}", (8, 20))
        images["セルグラフ"] = c
    if "分岐点ヒートマップ" in outputs:
        images["分岐点ヒートマップ"], grid_df = make_heatmap(center_bgr, binary, skel01, G, hp, s,
                                                         src.stem)

    # ダウンロード用に保存（マスク・細線は可逆の png）
    table = metrics_table(m)
    out_dir = Path(tempfile.mkdtemp(prefix="net_app_"))
    files = []   # [(種類, パス)]
    for name, img in images.items():
        f = out_dir / out_name(src, prefix, f"_{FILE_TAGS[name]}.png")
        cv2.imwrite(str(f), img)
        files.append((FILE_TAGS[name], f))
    f = out_dir / out_name(src, prefix, "_metrics.csv")
    pd.DataFrame([{"file": src.name, **m}]).to_csv(f, index=False)
    files.append(("metrics", f))
    if grid_df is not None:
        f = out_dir / out_name(src, prefix, "_heatmap_grid.csv")
        grid_df.insert(0, "file", src.name)
        grid_df.to_csv(f, index=False)
        files.append(("heatmap", f))
    zip_path = out_dir / out_name(src, prefix, ".zip")
    with zipfile.ZipFile(zip_path, "w") as z:
        for _, f in files:
            z.write(f, f.name)

    # 保存先（Ubuntu 上のディレクトリ）が指定されていれば、撮影日時で YYYY/MM に振り分けて保存する
    save_dir = str(save_dir or "").strip()
    if save_dir:
        try:
            dst, dated = save_dated(files, src, prefix, save_dir, save_layout)
        except OSError as e:
            raise gr.Error(f"保存先に書き込めませんでした: {save_dir} ({e})")
        if dated:
            gr.Info(f"{len(files)} ファイルを保存しました: {dst}")
        else:
            gr.Warning(f"ファイル名から撮影日時を読めなかったので {dst} に保存しました")

    gallery = [(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), name) for name, img in images.items()]
    return gallery, table, str(zip_path)


def build_ui():
    with gr.Blocks(title="網目の切り抜き・マスク・細線化・グラフ化") as demo:
        gr.Markdown("## 網目の切り抜き・マスク・細線化・グラフ化\n"
                    "Ubuntu 上の元画像を選び、出力したい画像を選んで「実行」を押してください。")
        with gr.Row():
            with gr.Column(scale=1):
                explorer = gr.FileExplorer(glob=ARGS.glob, file_count="single",
                                           root_dir=ARGS.data_root, height=300,
                                           label=f"入力画像（Ubuntu: {ARGS.data_root}）")
                path_box = gr.Textbox(label="入力画像のパスを指定してください")
                preview = gr.Image(type="numpy", interactive=False, label="入力画像のプレビュー",
                                   height=240)
                outputs = gr.CheckboxGroup(OUTPUTS, value=OUTPUTS, label="出力する画像")
                layers = gr.CheckboxGroup(LAYERS, value=["中央切り抜き", "細線"],
                                          label="オーバーレイに重ねるもの")
                save_dir = gr.Textbox("", label="保存先ディレクトリ（Ubuntu 上。空なら zip のダウンロードのみ）")
                save_layout = gr.Radio(SAVE_LAYOUTS, value="年/月",
                                       label="保存先の構成（撮影日時はファイル名から読む）")
                btn = gr.Button("実行", variant="primary")
                with gr.Accordion("切り抜き・マスクの設定", open=False):
                    use_yolo = gr.Checkbox(True, label="YOLO で果実を検出して切り抜く"
                                                         "（オフなら入力全体を果実として扱う）")
                    conf = gr.Slider(0, 1, 0, step=0.01, label="YOLO の信頼度の下限")
                    crop_ratio = gr.Slider(0.1, 1, 0.5, step=0.05, label="中央切り抜きの割合（0.5 = マスクと同じ領域）")
                    size = gr.Number(512, precision=0, label="中央切り抜きの出力サイズ [px]（0 で元の画素数）")
                    out_size = gr.Number(256, precision=0, label="マスクの出力サイズ [px]（0 でモデル出力のまま）")
                    legacy_scale = gr.Checkbox(False, label="従来の 256px 入力（学習時と倍率が違う）")
                    save_prob = gr.Checkbox(False, label="マスクを確率マップのまま使う（二値化しない）")
                    prefix = gr.Textbox("pr-ct", label="保存ファイル名の接頭辞")
                with gr.Accordion("後処理（二値化・細線化）", open=False):
                    threshold = gr.Slider(0, 255, 100, step=1, label="二値化の閾値")
                    blur = gr.Slider(0, 15, 0, step=1, label="平均ぼかしのカーネルサイズ（0 で無効）")
                    low_threshold = gr.Slider(0, 255, 0, step=1,
                                              label="ヒステリシスの下側閾値（0 で無効。確率マップのときのみ有効）")
                    min_obj = gr.Number(10, precision=0, label="この面積 [px] 未満の孤立網目片を除去")
                    min_hole = gr.Number(4, precision=0, label="この面積 [px] 未満の穴を埋める")
                with gr.Accordion("グラフ化", open=False):
                    eps = gr.Number(3, label="分岐点をまとめる距離 eps [px]")
                    min_spur = gr.Number(6, precision=0, label="この長さ [px] 未満のひげを除去")
                    t_angle = gr.Number(150, label="T字とみなす最大接合角 [°]")
                    min_cell_area = gr.Number(20, precision=0, label="極小セルとみなす面積 [px]")
                    min_shared = gr.Number(3, precision=0, label="セルの隣接とみなす共有境界 [px]")
                    grid = gr.Number(4, precision=0, label="均一性を調べるグリッド数")
                    min_cells = gr.Number(5, precision=0, label="セルあたりの指標を出す最小セル数")
                    min_isolated_len = gr.Number(15, precision=0, label="ノイズ候補とする孤立線分の長さ [px]")
                    scale = gr.Number(2, precision=0, label="グラフ画像・ヒートマップの拡大率")
                with gr.Accordion("分岐点ヒートマップ", open=False):
                    heat_grid = gr.Number(8, precision=0, label="グリッドの分割数（N x N）")
                    heat_vmax = gr.Number(0, precision=0,
                                          label="色の上限（分岐点数。0 なら画像ごとの最大値。時系列で比べるなら固定）")
                    heat_alpha = gr.Slider(0, 1, 0.55, step=0.05, label="ヒートマップの不透明度")
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="出力", columns=3, object_fit="contain", height="auto")
                files = gr.File(label="ダウンロード（選んだ画像と指標の zip）")
                table = gr.Dataframe(label="指標", wrap=True)
                gr.Markdown(LEGEND)

        explorer.change(on_select, inputs=explorer, outputs=[path_box, preview])
        path_box.submit(preview_image, inputs=path_box, outputs=preview)
        btn.click(run,
                  inputs=[path_box, outputs, layers, prefix, save_dir, save_layout, use_yolo, conf, crop_ratio,
                          size, out_size, legacy_scale, save_prob, threshold, blur, low_threshold,
                          min_obj, min_hole, eps, min_spur, t_angle, min_cell_area, min_shared,
                          grid, min_cells, min_isolated_len, scale, heat_grid, heat_vmax, heat_alpha],
                  outputs=[gallery, table, files])
    return demo


def main():
    global ARGS
    ap = argparse.ArgumentParser(description="網目の切り抜き・マスク・細線化・グラフ化を gradio で実行")
    ap.add_argument("--model_path", default=str(ROOT / "net-engine" / "models" / "best_model.pth"),
                    help="U-Net の学習済みモデル")
    ap.add_argument("--yolo_path", default=YOLO_PATH)
    ap.add_argument("--data_root", default=str(Path.home()),
                    help="ファイルブラウザで表示する Ubuntu 側のディレクトリ（既定: ホーム）")
    ap.add_argument("--glob", default="**/*.jpg",
                    help="ファイルブラウザに表示するファイルのパターン（例: '**/*.png'）")
    ap.add_argument("--host", default="127.0.0.1",
                    help="既定のままにすること（0.0.0.0 にすると data_root を同じネットワークに公開する）")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true",
                    help="gradio の公開リンクを発行する（data_root が外部から見えるので非推奨）")
    ARGS = ap.parse_args()
    ARGS.data_root = str(Path(ARGS.data_root).expanduser().resolve())
    build_ui().launch(server_name=ARGS.host, server_port=ARGS.port, share=ARGS.share)


if __name__ == "__main__":
    main()