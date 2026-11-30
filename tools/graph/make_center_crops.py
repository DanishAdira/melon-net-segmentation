"""
果実画像から「網目マスクと同じ領域」の中心切り抜き画像を作るスクリプト。
切り抜いた画像の一覧を crop_selection.json に保存し、net_graph_viz.py の --selection に渡すと
同じ画像だけがグラフ化される（マスク側の撮影間隔が変わっても対象がずれない）。

切り抜き手順（マスク作成スクリプト make_mask と同一）:
  1. YOLO の最初の検出 BBox（正規化 xyxyn）で果実を切り抜く
  2. BBox 切り抜きの中央 crop_ratio（既定 0.5 → 25%〜75%）を切り出す
  3. マスクと同じ大きさ（既定 512x512）にリサイズ

画像の選び方（--per_day）:
  日ごと・基準時刻ごとに、基準時刻ちょうどの画像、なければそれ以降に最初に見つかった画像から
  時刻順に試し、切り抜きに成功した day_agg 枚を採用する（YOLO で検出できない画像は飛ばして次へ）。
  基準時刻から base_window 分以内に1枚もなければ、その時点は欠損として JSON に記録する。

使い方の例:
  # 1日2時点（9:00, 16:00）を切り抜き、crop_selection.json を作る
  python make_center_crops.py --input_dir ./images/melonA --output_dir ./center/melonA \
      --per_day --base_times 09:00,16:00 --start_date 20260206 --harvest_date 20260330

  # 位置合わせの確認（マスクを重ねた画像を数枚出す）
  python make_center_crops.py --input_dir ./images/melonA --output_dir ./center/melonA \
      --mask_dir ./masks/melonA --check_overlay 10

  # U-Net も同時に走らせ、マスクと切り抜きを1回のYOLO推論で作る（位置が構造的に一致）
  python make_center_crops.py --input_dir ./images/melonA --output_dir ./center/melonA \
      --model_path ./unet.pth --mask_out_dir ./masks/melonA
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

# net_graph_viz.py のフレーム選択をそのまま使う
sys.path.append(str(Path(__file__).resolve().parent))
from net_graph_viz import list_images, select_frames  # noqa: E402
# 切り抜き・日時の読み取りは netcore（gradio アプリと共通。net_graph_viz がパスを追加済み）
from netcore.config import YOLO_PATH  # noqa: E402
from netcore.inference.crop import center_crop, crop_bbox, detect_bbox  # noqa: E402
from netcore.io.naming import out_name, parse_time  # noqa: E402

# net-engine の場所（環境変数 MELON_ENGINE_DIR で上書き可能）
ENGINE_DIR = os.environ.get("MELON_ENGINE_DIR", str(Path(__file__).resolve().parents[2] / "net-engine"))
SELECTION_NAME = "crop_selection.json"


# ---------------------------------------------------------------------------
# 切り抜き（純粋な関数として分離。マスク作成側と同じ計算）
# ---------------------------------------------------------------------------


def make_crop(img_path, melon_model, args, out, net=None):
    """1枚を切り抜いて保存する。成功なら (切り抜きのファイル名, BGR画像)、失敗なら理由の文字列。"""
    image = np.array(Image.open(img_path).convert("RGB"))
    xyxyn = detect_bbox(melon_model, img_path, args.conf)
    if xyxyn is None:
        return "no detection"
    fruit = crop_bbox(image, xyxyn)
    if fruit.size == 0:
        return "empty bbox"

    if args.save_bbox_crop:
        cv2.imwrite(str(out / "bbox" / out_name(img_path, args.prefix, ".jpg")),
                    cv2.cvtColor(fruit, cv2.COLOR_RGB2BGR))

    center = center_crop(fruit, args.crop_ratio)
    if args.size > 0:
        center = cv2.resize(center, (args.size, args.size), interpolation=cv2.INTER_AREA)
    center_bgr = cv2.cvtColor(center, cv2.COLOR_RGB2BGR)
    name = out_name(img_path, args.prefix, ".jpg")
    cv2.imwrite(str(out / name), center_bgr)

    if net is not None:
        import torch
        net_model, transform, device, mask_out = net
        # マスク作成スクリプトと同じ入力（BBox切り抜き全体）を U-Net に渡す
        x = transform(image=fruit)["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            pred = (torch.sigmoid(net_model(x)) > 0.5).float().squeeze().cpu().numpy()
        cv2.imwrite(str(mask_out / out_name(img_path, "pr", ".jpg")),
                    (pred * 255).astype(np.uint8))
    return name, center_bgr


# ---------------------------------------------------------------------------
# 位置合わせ確認用の重ね合わせ
# ---------------------------------------------------------------------------
def find_mask_for(img_path, mask_index):
    t = parse_time(img_path.stem)
    return mask_index.get(t) if t else None


def overlay_check(center_img_bgr, mask_path, out_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return False
    base = cv2.resize(center_img_bgr, (mask.shape[1], mask.shape[0]))
    color = base.copy()
    color[mask > 127] = (0, 0, 255)
    blended = cv2.addWeighted(base, 0.6, color, 0.4, 0)
    edge = cv2.Canny(mask, 50, 150) > 0
    blended[edge] = (0, 255, 255)
    cv2.imwrite(str(out_path), np.hstack([base, blended]))
    return True


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="網目マスクと同じ領域の中心切り抜き画像を作成")
    ap.add_argument("--input_dir", required=True, help="元画像（*.jpg）のディレクトリ")
    ap.add_argument("--output_dir", required=True, help="中心切り抜き画像の出力先")
    ap.add_argument("--crop_ratio", type=float, default=0.5,
                    help="BBox切り抜きの中央から取り出す割合（0.5=25〜75%%、1.0=果実全体）")
    ap.add_argument("--size", type=int, default=512,
                    help="出力サイズ（マスクと同じ大きさにする。0なら元の画素数のまま）")
    ap.add_argument("--prefix", default="ct", help="出力ファイル名の接頭辞（'rt_' は '{prefix}_' に置換、それ以外は先頭に付与。マスクは 'pr'）")
    ap.add_argument("--save_bbox_crop", action="store_true",
                    help="BBox切り抜き（果実全体）も output_dir/bbox に保存")
    ap.add_argument("--conf", type=float, default=0.0, help="YOLOの信頼度がこれ未満ならスキップ")
    ap.add_argument("--yolo_path", default=YOLO_PATH)
    # 画像の選択（指定しなければ全画像）
    ap.add_argument("--per_day", action="store_true",
                    help="日ごと・基準時刻ごとに、基準時刻以降で最初に見つかった画像から選ぶ")
    ap.add_argument("--base_times", "--base_time", dest="base_times", default="09:00,16:00",
                    help="基準時刻（カンマ区切り）")
    ap.add_argument("--base_window", type=int, default=60,
                    help="基準時刻から何分後までの画像を候補にするか（0なら制限なし）")
    ap.add_argument("--day_agg", type=int, default=5,
                    help="1時点あたりに採用する枚数（net_graph_viz でマスクを多数決で統合する枚数）")
    ap.add_argument("--day_start", default="06:00")
    ap.add_argument("--day_end", default="18:00")
    ap.add_argument("--start_date", default=None)
    ap.add_argument("--harvest_date", default=None)
    # 位置合わせ確認
    ap.add_argument("--mask_dir", default=None, help="既存マスクのディレクトリ（重ね合わせ確認用）")
    ap.add_argument("--select_from_masks", action="store_true",
                    help="--mask_dir にマスクがある撮影日時の画像だけを選択対象にする")
    ap.add_argument("--check_overlay", type=int, default=0,
                    help="重ね合わせ確認画像をN枚出力（--mask_dir か --mask_out_dir が必要）")
    # 任意: U-Net も同時実行
    ap.add_argument("--model_path", default=None, help="指定すると U-Net でマスクも同時に作る")
    ap.add_argument("--mask_out_dir", default=None)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.save_bbox_crop:
        (out / "bbox").mkdir(exist_ok=True)

    items = list_images(args.input_dir, exts=(".jpg",))
    if args.select_from_masks:
        if not args.mask_dir:
            raise SystemExit("--select_from_masks には --mask_dir が必要です")
        mask_times = {t for t, _ in list_images(args.mask_dir)}
        items = [(t, p) for t, p in items if t in mask_times]
    base_times = [b.strip() for b in args.base_times.split(",") if b.strip()]
    # 候補は基準時刻以降の画像を時刻順にすべて受け取り、切り抜きに成功した順に採用する
    frames = select_frames(items, args.per_day, base_times, 0,
                           args.day_start, args.day_end, args.start_date, args.harvest_date,
                           args.base_window, mode="next")
    if not frames:
        raise SystemExit("対象画像がありません（ファイル名の日時・時間帯フィルタを確認）")
    n_need = max(1, args.day_agg) if args.per_day else 1
    print(f"{len(frames)} frames selected")

    from ultralytics import YOLO
    melon_model = YOLO(args.yolo_path)

    net = None
    if args.model_path:
        import torch
        sys.path.append(ENGINE_DIR)
        from models import create_model
        from augmentations import get_augmentation_validation
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net_model = create_model({"name": "UNet", "encoder_name": "resnet34",
                                  "encoder_weights": "imagenet"})
        net_model.load_state_dict(torch.load(args.model_path, map_location=device)["model_state_dict"])
        net_model = net_model.to(device).eval()
        mask_out = Path(args.mask_out_dir or out / "masks")
        mask_out.mkdir(parents=True, exist_ok=True)
        net = (net_model, get_augmentation_validation(), device, mask_out)

    mask_dir = args.mask_dir or (args.mask_out_dir if args.model_path else None)
    if args.check_overlay and mask_dir:
        (out / "overlay_check").mkdir(exist_ok=True)

    n_ok, n_overlay, failed = 0, 0, []
    selection, missing = [], []
    mask_index = None
    # 確認画像は期間全体から均等に選ぶ（網目発生前だけに偏らないように）
    check_idx = (set(np.linspace(0, len(frames) - 1, args.check_overlay).round().astype(int))
                 if args.check_overlay and mask_dir else set())
    for i, (base, cands) in enumerate(tqdm(frames)):
        chosen = []
        for img_path in cands:
            if len(chosen) >= n_need:
                break
            try:
                res = make_crop(img_path, melon_model, args, out, net)
            except Exception as e:
                res = str(e)
            if isinstance(res, str):
                failed.append((img_path.name, res))
                continue
            name, center_bgr = res
            chosen.append({"time": parse_time(img_path.stem).isoformat(),
                           "source": img_path.name, "crop": name})
            n_ok += 1
            if i in check_idx and len(chosen) == 1:
                if mask_index is None or net is not None:
                    mask_index = {t: p for t, p in list_images(mask_dir)}
                mp = find_mask_for(img_path, mask_index)
                if mp and overlay_check(center_bgr, mp,
                                        out / "overlay_check" / f"check_{img_path.stem}.jpg"):
                    n_overlay += 1
        if chosen:
            selection.append({"base": base.strftime("%Y%m%d-%H%M"), "images": chosen})
        else:
            missing.append(base.strftime("%Y%m%d-%H%M"))

    with open(out / SELECTION_NAME, "w") as f:
        json.dump({"version": 1,
                   "created": datetime.now().isoformat(timespec="seconds"),
                   "input_dir": str(Path(args.input_dir).resolve()),
                   "per_day": args.per_day, "base_times": base_times, "day_agg": n_need,
                   "base_window": args.base_window,
                   "start_date": args.start_date, "harvest_date": args.harvest_date,
                   "missing": missing, "frames": selection}, f, ensure_ascii=False, indent=1)

    print(f"done: {n_ok} saved -> {out}")
    print(f"selection: {len(selection)} frames -> {out / SELECTION_NAME}")
    if missing:
        print(f"{len(missing)} frames had no usable image (listed in 'missing')")
    if args.check_overlay:
        print(f"overlay checks: {n_overlay} -> {out / 'overlay_check'}")
    if failed:
        with open(out / "failed.txt", "w") as f:
            for name, reason in failed:
                f.write(f"{name}\t{reason}\n")
        print(f"{len(failed)} failed (see {out / 'failed.txt'})")


if __name__ == "__main__":
    main()
