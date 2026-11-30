"""
make_ct_mask_skeleton_prob.py と net_graph_viz.py の処理を、gradio の UI 上で1枚ずつ実行するアプリ。

入力: 元画像（YOLO で果実を検出して切り抜く。検出を使わず入力全体を果実として扱うことも可）
      ブラウザからアップロードするか、アプリを動かしているマシン上のパスを直接入力する（パスが優先）。
出力（それぞれ表示するか選択可）:
  果実領域 / 中央切り抜き / マスク / 細線化 / オーバーレイ / 骨格グラフ / セルグラフ / 分岐点ヒートマップ、
  果実領域は U-Net に入力する前の果実全体（YOLO の BBox で切り抜いたもの。検出オフなら入力全体）を
  元の解像度のまま出力する（U-Net 入力時のリサイズ・正規化は掛けない）。
  指標の表、まとめてダウンロード（zip）
  オーバーレイは「中央切り抜き・マスク・細線・分岐点と端点」から重ねるものを選ぶ。
  分岐点ヒートマップは net_heatmap.py の右側の図（グリッドごとの分岐点数、数値付き）のみを出力し、
  グリッドごとの分岐点数・網目密度・線幅の中央値を CSV（_heatmap_grid.csv）にも保存する。
  保存先ディレクトリを指定すると、入力ファイル名の撮影日時（YYYYMMDD-HHMM）で 保存先/YYYY/MM 以下にも保存する
  （例: 22-27_01_HDR_20260218-1000.jpg → 保存先/2026/02）。その下を種類別・画像ごとに分けることも可。
  撮影日時を読めないファイル名は 保存先/unknown_date に保存する。

分岐点の曖昧さ評価（ε を変えると分岐点数が変わる問題の評価）:
  build_skeleton_graph は分岐画素の連結成分の重心を DBSCAN(eps, min_samples=1) で統合している。
  これは重心の single-linkage 階層クラスタリングを高さ eps で切ったものと厳密に同じなので、
  linkage を1回計算すれば、各統合が何 px で起きるか（統合距離 d）がすべて分かる。
  eps_lo < d <= eps_hi の統合を「曖昧候補」とし、候補ごとに次を記録する（_junction_candidates.csv）:
    d [px]、元画像の画素に換算した d、果実の径で正規化した d、その位置の網目幅 w と d/w、
    統合される2つの分岐点（eps_lo での分岐点）の次数・種類・枝の向き（縦/横の本数）、
    2点を直接結ぶ線分の長さ、撮影日時・起点日からの日数・個体ID
  d/w <= 閾値 の候補は「細線化による偽の分岐」とみなす（単一フレームのみで判断するベースライン）。
  集計（指標の表・_metrics.csv）: eps_lo / eps_hi での分岐点数、候補数、曖昧候補に関わる分岐点の割合、
  ベースライン補正後の分岐点数、eps = 1〜10 px での分岐点数。
  保存先を指定すると、保存先の直下の junction_ambiguity_summary.csv / junction_ambiguity_candidates.csv
  に画像ごとの結果を追記する（同じ画像・同じ eps_lo / eps_hi の行は置き換え）。時期・個体ごとの集計に使う。

処理の本体は net-engine/netcore にある（tools/graph の既存スクリプトと同じ計算）:
  切り抜き      : netcore.inference.crop（YOLO の最初の BBox → 中央 crop_ratio。make_center_crops.py と同じ）
  マスク        : netcore.inference.segment（make_ct_mask_skeleton_prob.py（= make_mask_probability_map.py --out_size 256）と同じ）
  細線化・グラフ : netcore.analysis（二値化 → skeletonize → 骨格グラフ / セルグラフ / 指標。net_graph_viz.py と同じ）
  曖昧さ評価    : netcore.analysis.ambiguity
  描画          : netcore.viz
後処理の既定値は net_graph_viz.py の推奨設定（--blur 0 --eps 3 --min_obj 10 --min_hole 4）。
U-Net の推論結果は入力画像と切り抜き・マスクの設定が同じ間キャッシュするので、後処理の値だけを
変えて再実行すると推論は省略される。

使い方:
  pip install gradio
  python net-engine/app/net_app_gradio.py --model_path net-engine/models/best_model.pth
  # ブラウザで http://localhost:7860 を開く（別PCから使う場合は --host 0.0.0.0）

注意: パス入力欄では、アプリを動かしているマシン上の任意の画像を読み込める。--host 0.0.0.0 や
      --share（gradio の公開リンク）で外部に公開すると、そのマシンの画像を外から読めてしまう。
"""

import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

# 処理の本体は net-engine/netcore を使う（net-engine/models・augmentations も同じ場所から読む）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netcore.analysis.ambiguity import (AMB_CANDIDATES_CSV, AMB_LABELS, AMB_SUMMARY_CSV,  # noqa: E402
                                        ambiguity_params, evaluate_ambiguity, parse_origin)
from netcore.analysis.analyze import analyze  # noqa: E402
from netcore.analysis.metrics import METRIC_LABELS  # noqa: E402
from netcore.config import DEFAULT_MODEL_PATH, YOLO_PATH  # noqa: E402
from netcore.inference.crop import center_crop, crop_bbox, detect_bbox  # noqa: E402
from netcore.inference.models import ModelStore  # noqa: E402
from netcore.inference.segment import get_augmentation_validation, predict_mask_prob  # noqa: E402
from netcore.io.files import SAVE_LAYOUTS, append_csv, save_dated  # noqa: E402
from netcore.io.naming import out_name  # noqa: E402
from netcore.ui import gradio_errors  # noqa: E402
from netcore.viz.draw import (LAYERS, draw_ambiguity, draw_cell_graph, draw_skeleton_graph,  # noqa: E402
                              make_overlay, put)
from netcore.viz.heatmap import make_heatmap  # noqa: E402

OUTPUTS = ["果実領域", "中央切り抜き", "マスク", "細線化", "オーバーレイ", "骨格グラフ", "セルグラフ", "分岐点ヒートマップ",
           "分岐点の曖昧候補"]
FILE_TAGS = {"果実領域": "fruit", "中央切り抜き": "crop", "マスク": "mask", "細線化": "skeleton", "オーバーレイ": "overlay",
             "骨格グラフ": "skeleton_graph", "セルグラフ": "cell_graph", "分岐点ヒートマップ": "heatmap",
             "分岐点の曖昧候補": "junction_ambiguity"}
LEGEND = """
**果実領域**: U-Net に入力する前の果実全体（YOLO の BBox で切り抜いたもの。元の解像度）
**オーバーレイ**: 緑の半透明 = マスク / 赤 = 細線 / 点 = 分岐点・端点（色は骨格グラフと同じ）
**骨格グラフ**: 線分 青 = 縦方向 / 橙 = 横方向。点 赤 = T字分岐 / 緑 = Y字分岐 / 紫 = X字（次数4以上）/
白 = その他の分岐 / 灰 = ひげ除去で分岐でなくなった点 / 黄 = 亀裂の先端 / 濃い灰 = 切り抜きの縁で切れた端点
**セルグラフ**: セルの色 = log(面積)（暗い灰色 = 縁に接するセル・極小セル）、白い点と線 = 内部セルとその隣接
**分岐点ヒートマップ**: 中央切り抜きに重ねた、グリッドごとの分岐点数（数値付き。色の上限は「色の上限」、0 なら画像ごとの最大値）
**分岐点の曖昧候補**: 灰 = 細線 / 白い点 = eps_lo での分岐点 / 線で結んだ2点 = eps_lo < d ≤ eps_hi で統合される曖昧候補
（赤 = d/w ≤ 閾値で細線化による偽の分岐とみなすもの、水色 = それ以外で本当に2つの分岐の可能性が高いもの）
"""
_STORE = None        # モデル（main で ModelStore を作る。最初に使うときに読み込む）
_CACHE = {"key": None, "value": None}   # 直前の推論結果


def get_models():
    return _STORE.get()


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


def metrics_table(m):
    rows = [(name, m[col]) for col, name in {**METRIC_LABELS, **AMB_LABELS}.items() if col in m]
    return pd.DataFrame(
        [(n, f"{v:.4g}" if isinstance(v, float) else v) for n, v in rows], columns=["指標", "値"])


def preview_image(path):
    """パス欄の画像を読み込んでプレビュー用に返す（読めなければ None）。
    numpy 配列で返すので、gradio の allowed_paths の設定は不要。"""
    try:
        p = Path(str(path).strip())
        return np.array(Image.open(p).convert("RGB")) if p.is_file() else None
    except Exception:
        return None


@gradio_errors
def run(upload, path_text, outputs, layers, prefix, save_dir, save_layout, use_yolo, conf, crop_ratio,
        size, out_size, legacy_scale, save_prob, threshold, blur, low_threshold, min_obj, min_hole,
        eps, min_spur, t_angle, min_cell_area, min_shared_boundary, grid, min_cells,
        min_isolated_len, scale, heat_grid, heat_vmax, heat_alpha,
        amb_eps_lo, amb_eps_hi, amb_dw_thr, amb_id, amb_origin):
    # パスが入力されていればアップロードより優先する
    path = str(path_text or "").strip()
    if path:
        path = str(Path(path).expanduser())
        if not Path(path).is_file():
            raise gr.Error(f"ファイルが見つかりません: {path}")
    elif upload:
        path = upload
    else:
        raise gr.Error("画像をアップロードするか、パスを入力してください")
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

    # 分岐点の曖昧さ評価（eps_lo < d <= eps_hi で統合される分岐点の組）
    ap = ambiguity_params(amb_eps_lo, amb_eps_hi, amb_dw_thr)
    origin = parse_origin(amb_origin)
    fh, fw = fruit_bgr.shape[:2]
    summ, cand, G_lo, meta = evaluate_ambiguity(skel01, binary, mask.shape, p, ap, (fw, fh),
                                                float(crop_ratio), src, amb_id, origin)
    m.update(summ)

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
    if "分岐点の曖昧候補" in outputs:
        images["分岐点の曖昧候補"] = draw_ambiguity(skel01, G_lo, cand, s, summ)

    # ダウンロード用に保存（マスク・細線は可逆の png）
    table = metrics_table(m)
    out_dir = Path(tempfile.mkdtemp(prefix="net_app_"))
    files = []   # [(種類, パス)]
    for name, img in images.items():
        f = out_dir / out_name(src, prefix, f"_{FILE_TAGS[name]}.png")
        cv2.imwrite(str(f), img)
        files.append((FILE_TAGS[name], f))
    f = out_dir / out_name(src, prefix, "_metrics.csv")
    pd.DataFrame([{**meta, **m}]).to_csv(f, index=False)
    files.append(("metrics", f))
    f = out_dir / out_name(src, prefix, "_junction_candidates.csv")
    cand.to_csv(f, index=False)
    files.append(("junction_ambiguity", f))
    if grid_df is not None:
        f = out_dir / out_name(src, prefix, "_heatmap_grid.csv")
        grid_df.insert(0, "file", src.name)
        grid_df.to_csv(f, index=False)
        files.append(("heatmap", f))
    zip_path = out_dir / out_name(src, prefix, ".zip")
    with zipfile.ZipFile(zip_path, "w") as z:
        for _, f in files:
            z.write(f, f.name)

    # 保存先（アプリを動かしているマシン上）が指定されていれば、撮影日時で YYYY/MM に振り分けて保存する
    save_dir = str(save_dir or "").strip()
    if save_dir:
        try:
            dst, dated = save_dated(files, src, prefix, save_dir, save_layout)
            # 時期・個体ごとの集計用に、曖昧さ評価の結果を保存先の直下の累積 CSV に追記する
            root = Path(save_dir).expanduser()
            summ_row = pd.DataFrame([{**meta, **summ}])
            append_csv(root / AMB_SUMMARY_CSV, summ_row, src.name, ap["eps_lo"], ap["eps_hi"])
            append_csv(root / AMB_CANDIDATES_CSV, cand, src.name, ap["eps_lo"], ap["eps_hi"])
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
                    "元画像を入力し、出力したい画像を選んで「実行」を押してください。")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="filepath", label="入力画像（元画像をアップロード）")
                path_box = gr.Textbox(label="入力画像のパス（アプリを動かしているマシン上。"
                                            "入力するとアップロードより優先。Enter でプレビュー）")
                preview = gr.Image(type="numpy", interactive=False, label="パスで指定した画像のプレビュー",
                                   height=240)
                outputs = gr.CheckboxGroup(OUTPUTS, value=OUTPUTS, label="出力する画像")
                layers = gr.CheckboxGroup(LAYERS, value=["中央切り抜き", "細線"],
                                          label="オーバーレイに重ねるもの")
                save_dir = gr.Textbox("", label="保存先ディレクトリ（アプリを動かしているマシン上。"
                                                "空なら zip のダウンロードのみ）")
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
                with gr.Accordion("分岐点の曖昧さ評価", open=False):
                    amb_eps_lo = gr.Number(3, label="eps_lo [px]（これより大きい距離での統合を曖昧候補とする）")
                    amb_eps_hi = gr.Number(5, label="eps_hi [px]（この距離以下で統合されるものまで）")
                    amb_dw_thr = gr.Number(1.0, label="d/w の閾値（これ以下を細線化による偽の分岐とみなす）")
                    amb_id = gr.Textbox("", label="個体ID（空ならファイル名から撮影日時を除いたもの）")
                    amb_origin = gr.Textbox("", label="起点日（網目の発生日・ECT など。YYYYMMDD。"
                                                      "指定すると起点からの日数を記録）")
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="出力", columns=3, object_fit="contain", height="auto")
                files = gr.File(label="ダウンロード（選んだ画像と指標の zip）")
                table = gr.Dataframe(label="指標", wrap=True)
                gr.Markdown(LEGEND)

        path_box.submit(preview_image, inputs=path_box, outputs=preview)
        btn.click(run,
                  inputs=[inp, path_box, outputs, layers, prefix, save_dir, save_layout, use_yolo, conf,
                          crop_ratio, size, out_size, legacy_scale, save_prob, threshold, blur, low_threshold, min_obj, min_hole,
                          eps, min_spur, t_angle, min_cell_area, min_shared, grid, min_cells,
                          min_isolated_len, scale, heat_grid, heat_vmax, heat_alpha,
                          amb_eps_lo, amb_eps_hi, amb_dw_thr, amb_id, amb_origin],
                  outputs=[gallery, table, files])
    return demo


def main():
    global _STORE
    ap = argparse.ArgumentParser(description="網目の切り抜き・マスク・細線化・グラフ化を gradio で実行")
    ap.add_argument("--model_path", default=str(DEFAULT_MODEL_PATH),
                    help="U-Net の学習済みモデル")
    ap.add_argument("--yolo_path", default=YOLO_PATH)
    ap.add_argument("--host", default="127.0.0.1",
                    help="別PCから使う場合は 0.0.0.0（パス入力欄からこのマシンの画像を読めるので注意）")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true",
                    help="gradio の公開リンクを発行する（パス入力欄からこのマシンの画像を読めるので非推奨）")
    args = ap.parse_args()
    _STORE = ModelStore(args.model_path, args.yolo_path)
    build_ui().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
