"""
元画像から「中心切り抜き画像・網目マスク・細線化画像」を一括で作るスクリプト。
1枚の YOLO 推論から切り抜きとマスクを作るので、両者の位置は構造的に一致する。

処理手順（1枚ごと）:
  1. YOLO の最初の検出 BBox で果実を切り抜く（make_mask.py / make_center_crops.py と同じ）
  2. BBox 切り抜きの中央 crop_ratio（既定 0.5 → 25%〜75%）を中心切り抜き画像として保存
  3. BBox 切り抜き全体を U-Net に入力し、網目マスク（閾値 0.5 の二値）を保存
  4. マスクを net_graph_viz.py と同じ処理（平均ぼかし → 二値化 → skeletonize）で細線化して保存
     二値化のオプション（--blur / --low_threshold / --min_obj / --min_hole）も net_graph_viz.py と同じ。
     net_graph_viz.py の推奨設定に合わせる場合: --blur 0 --min_obj 10 --min_hole 4
  5. 細線から net_graph_viz.py と同じ骨格グラフを作り、分岐点・端点を検出
     （--eps / --min_spur / --t_angle も net_graph_viz.py と同じ。細線画像そのものは変えない）
  6. 中心切り抜きに細線を重ねた画像を保存（マスクは重ねない。細線の色は mask_skeleton_overlay.py と同じ赤）
  7. 中心切り抜き・マスク・細線化・骨格グラフを横に並べた確認用パネルを保存

出力（ファイル名は '{prefix}_元のファイル名'。rt_ で始まる場合は rt_ を置換。既定の prefix は pr-ct）:
  output_dir/crop/*.jpg         中心切り抜き画像
  output_dir/mask/*.png         網目マスク（0/255）
  output_dir/skeleton/*.png     細線化画像（0/255）
  output_dir/overlay/*.png      切り抜き + 細線(赤)（--no_overlay で省略）
  output_dir/panel/*.jpg        中心切り抜き | マスク | 細線化 | 骨格グラフ（--no_panel で省略）
  output_dir/junctions.csv      各画像の分岐点数・端点数（net_graph_viz.py の metrics.csv と同じ列名）
  output_dir/failed.txt         処理できなかった画像と理由

使い方の例:
  python make_ct_mask_skeleton.py --input_dir ./images/melonA --output_dir ./ct/melonA \
      --model_path ../../net-engine/models/best_model.pth --start 20260206 --end 20260330
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

# 切り抜き・細線化・描画は netcore（gradio アプリと共通）を使う
# 網目の解析・描画の本体は net-engine/netcore にある（gradio アプリと共通）
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "net-engine"))
sys.path.append(str(Path(__file__).resolve().parents[1] / "segmentation"))
from netcore.analysis.binarize import binarize_image, thin_image  # noqa: E402
from netcore.analysis.graph import build_skeleton_graph  # noqa: E402
from netcore.analysis.metrics import legacy_branch_count  # noqa: E402
from netcore.config import YOLO_PATH  # noqa: E402
from netcore.inference.crop import center_crop, crop_bbox, detect_bbox  # noqa: E402
from netcore.inference.models import load_unet  # noqa: E402,F401  make_ct_mask_skeleton_prob からも使う
from netcore.io.naming import out_name, parse_time  # noqa: E402
from netcore.viz.colors import OV_COL as OVERLAY_COL  # noqa: E402
from netcore.viz.draw import draw_skeleton_graph, put  # noqa: E402
from make_mask import filter_by_period, parse_arg_time  # noqa: E402

# net-engine の場所（環境変数 MELON_ENGINE_DIR で上書き可能）
sys.path.append(os.environ.get("MELON_ENGINE_DIR", str(Path(__file__).resolve().parents[2] / "net-engine")))
from augmentations import get_augmentation_validation  # noqa: E402

SUBDIRS = ("crop", "mask", "skeleton", "overlay", "panel")
SKEL_COLOR = OVERLAY_COL["on"]  # BGR の赤


def predict_mask(net_model, transform, device, fruit):
    """BBox 切り抜き全体（RGB）を U-Net に通し、0/255 の二値マスクを返す。"""
    x = transform(image=fruit)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(net_model(x)).squeeze().cpu().numpy()
    return ((prob > 0.5) * 255).astype(np.uint8)


def junction_stats(G, skel, eps):
    """骨格グラフから分岐点・端点を数える（net_graph_viz.compute_metrics と同じ数え方）。"""
    kinds = [(d["kind"], d.get("jtype")) for _, d in G.nodes(data=True)]
    return {
        "n_junction": sum(k == "junction" and j != "pass" for k, j in kinds),
        "n_end_interior": sum(k == "end" for k, _ in kinds),
        "n_end_border": sum(k == "border_end" for k, _ in kinds),
        "legacy_branch_points": legacy_branch_count(skel, eps),
    }


def make_overlay(center_bgr, skel):
    """中心切り抜きに細線（赤。mask_skeleton_overlay.py と同じ色）だけを重ねる。
    細線は切り抜きの解像度に拡大して重ねる。"""
    h, w = center_bgr.shape[:2]
    sk = cv2.resize(skel, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    img = center_bgr.copy()
    img[sk] = SKEL_COLOR
    return img


def make_panel(center_bgr, mask, skel, G, stats, header):
    """中心切り抜き | マスク | 細線化 | 骨格グラフ を横に並べる（大きさはマスクに合わせる）。"""
    h, w = mask.shape
    cols = [cv2.resize(center_bgr, (w, h)),
            cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(skel, cv2.COLOR_GRAY2BGR),
            draw_skeleton_graph(G, (h, w), 1)]
    for c, label in zip(cols, ("center crop", "mask", "skeleton", "skeleton graph")):
        put(c, label, (8, 20))
    put(cols[3], f"J={stats['n_junction']}  tips={stats['n_end_interior']}", (8, 40))
    sep = np.full((h, 6, 3), 255, np.uint8)
    body = np.hstack([x for c in cols for x in (c, sep)][:-1])
    top = np.full((30, body.shape[1], 3), 255, np.uint8)
    cv2.putText(top, header, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([top, body])


def process(img_path, melon_model, predict, args, out):
    """1枚を処理して保存する。失敗した場合は理由の文字列、成功なら分岐点数などの dict を返す。
    predict: BBox 切り抜き（RGB）を受け取り、保存・細線化に使う 0-255 のマスクを返す関数。"""
    image = np.array(Image.open(img_path).convert("RGB"))
    xyxyn = detect_bbox(melon_model, img_path, args.conf)
    if xyxyn is None:
        return "no detection"
    fruit = crop_bbox(image, xyxyn)
    if fruit.size == 0:
        return "empty bbox"

    # 中心切り抜き画像
    center = center_crop(fruit, args.crop_ratio)
    if args.size > 0:
        center = cv2.resize(center, (args.size, args.size), interpolation=cv2.INTER_AREA)
    center_bgr = cv2.cvtColor(center, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out / "crop" / out_name(img_path, args.prefix, ".jpg")), center_bgr)

    # 網目マスク・細線化画像（細線が劣化しないよう png で保存）
    mask = predict(fruit)
    skel = thin_image(binarize_image(mask, args.threshold, blur=args.blur, low=args.low_threshold,
                                     min_obj=args.min_obj, min_hole=args.min_hole))
    cv2.imwrite(str(out / "mask" / out_name(img_path, args.prefix, ".png")), mask)
    cv2.imwrite(str(out / "skeleton" / out_name(img_path, args.prefix, ".png")), skel)

    # 分岐点の検出（eps で近接する分岐点を1つにまとめる）
    G = build_skeleton_graph((skel > 0).astype(np.uint8), eps=args.eps, min_spur=args.min_spur,
                             t_angle=args.t_angle)
    stats = junction_stats(G, skel, args.eps)

    if not args.no_overlay:
        cv2.imwrite(str(out / "overlay" / out_name(img_path, args.prefix, ".png")),
                    make_overlay(center_bgr, skel))
    if not args.no_panel:
        panel = make_panel(center_bgr, mask, skel, G, stats, img_path.name)
        cv2.imwrite(str(out / "panel" / out_name(img_path, args.prefix, ".jpg")), panel)
    t = parse_time(img_path.stem)
    return {"time": t.strftime("%Y%m%d-%H%M%S") if t else "", "file": img_path.name, **stats}


def add_common_args(ap):
    """U-Net の入出力スケール以外の引数（別バージョンのスクリプトと共通）。"""
    ap.add_argument("--input_dir", required=True, help="元画像（*.jpg）のディレクトリ")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--model_path", required=True, help="U-Net の学習済みモデル")
    ap.add_argument("--prefix", default="pr-ct",
                    help="出力ファイル名の接頭辞（'rt_' は '{prefix}_' に置換、それ以外は先頭に付与）")
    ap.add_argument("--start", default=None,
                    help="対象期間の開始日時 (YYYYMMDD / YYYYMMDD-HH / YYYYMMDD-HHMM)。未指定なら制限なし")
    ap.add_argument("--end", default=None,
                    help="対象期間の終了日時 (YYYYMMDD / YYYYMMDD-HH / YYYYMMDD-HHMM)。指定した日・時・分の終わりまで含む")
    ap.add_argument("--crop_ratio", type=float, default=0.5,
                    help="BBox切り抜きの中央から取り出す割合（0.5=25〜75%%。マスクの領域と同じ）")
    ap.add_argument("--size", type=int, default=512, help="中心切り抜き画像の出力サイズ（0なら元の画素数のまま）")
    ap.add_argument("--threshold", type=int, default=100, help="細線化前の二値化の閾値（net_graph_viz と同じ値に）")
    ap.add_argument("--blur", type=int, default=9,
                    help="細線化前の平均ぼかし（既存9）。0で無効。密な領域のセルを埋めてしまうため0を推奨")
    ap.add_argument("--low_threshold", type=int, default=0,
                    help=">0でヒステリシス二値化（確率マップ入力時のみ意味がある。二値マスクでは変化しない）")
    ap.add_argument("--eps", type=float, default=5,
                    help="分岐点クラスタ統合の距離（既存5px）。網目が密な領域では隣の分岐点まで統合されるので3以下を推奨")
    ap.add_argument("--min_obj", type=int, default=0, help="この面積[px]未満の孤立網目片を除去（例: 10）")
    ap.add_argument("--min_hole", type=int, default=0,
                    help="この面積[px]未満の穴を埋める（小さいセルを消さないよう小さく。例: 4）")
    ap.add_argument("--min_spur", type=int, default=6, help="この長さ未満の端点ひげを除去(px)")
    ap.add_argument("--t_angle", type=float, default=150, help="最大接合角がこれ以上ならT字、未満ならY字")
    ap.add_argument("--conf", type=float, default=0.0, help="YOLOの信頼度がこれ未満ならスキップ")
    ap.add_argument("--yolo_path", default=YOLO_PATH)
    ap.add_argument("--no_overlay", action="store_true", help="切り抜きに細線を重ねた画像を保存しない")
    ap.add_argument("--no_panel", action="store_true", help="確認用パネル画像を保存しない")


def run(args, make_predict):
    """make_predict(): モデル読み込み後に呼び、predict(fruit) -> 0-255 マスク の関数を返す。"""
    start_dt = parse_arg_time(args.start) if args.start else None
    end_dt = parse_arg_time(args.end, is_end=True) if args.end else None
    if start_dt is not None and end_dt is not None and start_dt > end_dt:
        raise ValueError(f"--start ({args.start}) is later than --end ({args.end})")

    out = Path(args.output_dir)
    for d in SUBDIRS:
        if (d == "panel" and args.no_panel) or (d == "overlay" and args.no_overlay):
            continue
        (out / d).mkdir(parents=True, exist_ok=True)

    image_paths = sorted(Path(args.input_dir).glob("*.jpg"))
    image_paths = filter_by_period(image_paths, start_dt, end_dt)
    if not image_paths:
        raise SystemExit("対象画像がありません（入力ディレクトリ・期間指定を確認）")
    print(f"Target images: {len(image_paths)}")

    from ultralytics import YOLO
    melon_model = YOLO(args.yolo_path)
    predict = make_predict()

    rows, failed = [], []
    for img_path in tqdm(image_paths):
        try:
            res = process(img_path, melon_model, predict, args, out)
        except Exception as e:
            res = str(e)
        if isinstance(res, str):
            failed.append((img_path.name, res))
        else:
            rows.append(res)

    pd.DataFrame(rows).to_csv(out / "junctions.csv", index=False)
    print(f"done: {len(rows)} saved -> {out}")
    if failed:
        with open(out / "failed.txt", "w") as f:
            for name, reason in failed:
                f.write(f"{name}\t{reason}\n")
        print(f"{len(failed)} failed (see {out / 'failed.txt'})")


def main():
    ap = argparse.ArgumentParser(description="元画像から中心切り抜き・網目マスク・細線化画像を一括作成")
    add_common_args(ap)
    ap.add_argument("--match_train_scale", action="store_true",
                    help="U-Net 入力を学習時と同じ倍率（512px）にする。既定は make_mask.py と同じ 256px")
    args = ap.parse_args()

    def make_predict():
        net_model, device = load_unet(args.model_path)
        transform = get_augmentation_validation(match_train_scale=args.match_train_scale)
        return lambda fruit: predict_mask(net_model, transform, device, fruit)

    run(args, make_predict)


if __name__ == "__main__":
    main()
