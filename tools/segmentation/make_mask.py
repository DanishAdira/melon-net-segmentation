import torch
import os
import sys
from pathlib import Path
# net-engine の場所（環境変数 MELON_ENGINE_DIR で上書き可能）
sys.path.append(os.environ.get("MELON_ENGINE_DIR", str(Path(__file__).resolve().parents[2] / "net-engine")))
from models import create_model
from augmentations import get_augmentation_validation
from ultralytics import YOLO
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import numpy as np
import cv2
from tqdm import tqdm
import argparse
import re
from datetime import datetime, timedelta

# ファイル名中の撮影日時 (例: 20230809-1611)
TIME_PATTERN = re.compile(r"(\d{8}-\d{4})")

def parse_image_time(img_path):
    """ファイル名から撮影日時を取得する。見つからなければ None を返す。
    対応例:
      rt_01_01_HDR_20230809-1611.jpg
      07_01_HDR_20250116-1610.jpg
      22-26_01_HDR_20250528-1252.jpg
      PiNode38_daiwa-field-04_daiwa_20260513-1243_HDR1.jpg
    """
    m = TIME_PATTERN.search(img_path.stem)
    if m is None:
        return None
    return datetime.strptime(m.group(1), "%Y%m%d-%H%M")

def parse_arg_time(time_str, is_end=False):
    """コマンドライン引数の日時文字列 (YYYYMMDD / YYYYMMDD-HH / YYYYMMDD-HHMM) を datetime に変換する。
    is_end=True の場合、指定した日・時・分の終わりまでを含むように調整する。
    """
    # strptime は %H や %M に1桁も許すため ("20250820-06" が 00:06 と解釈され得る)、桁数で書式を決める
    formats = {
        r"\d{8}-\d{4}": ("%Y%m%d-%H%M", timedelta(minutes=1)),
        r"\d{8}-\d{2}": ("%Y%m%d-%H", timedelta(hours=1)),
        r"\d{8}": ("%Y%m%d", timedelta(days=1)),
    }
    for pattern, (fmt, unit) in formats.items():
        if not re.fullmatch(pattern, time_str):
            continue
        try:
            dt = datetime.strptime(time_str, fmt)
        except ValueError:
            break
        return dt + unit - timedelta(microseconds=1) if is_end else dt
    raise ValueError(
        f"Invalid datetime format: '{time_str}'. Please use YYYYMMDD, YYYYMMDD-HH or YYYYMMDD-HHMM "
        "(e.g. 20250820 / 20250820-06 / 20250820-0630)."
    )

def filter_by_period(image_paths, start_dt=None, end_dt=None):
    """撮影日時が [start_dt, end_dt] に含まれる画像のみを返す。どちらも None なら全画像を返す。"""
    if start_dt is None and end_dt is None:
        return image_paths

    filtered = []
    for img_path in image_paths:
        img_time = parse_image_time(img_path)
        if img_time is None:
            print(f"Skip (datetime not found in filename): {img_path.name}")
            continue
        if start_dt is not None and img_time < start_dt:
            continue
        if end_dt is not None and img_time > end_dt:
            continue
        filtered.append(img_path)
    return filtered

def mask_name(img_path):
    """マスク画像のファイル名を返す。
    rt_ で始まるファイルは従来通り rt_ を pr_ に置換し、
    それ以外は元のファイル名を削らずに先頭へ pr_ を付与する。
    """
    name = img_path.name
    if name.startswith("rt_"):
        return "pr_" + name[len("rt_"):]
    return "pr_" + name

def make_mask(melon_model, net_model, img_path, output_dir):
    image = np.array(Image.open(img_path).convert('RGB'))
    result = melon_model(img_path)[0]
    bbox = list(result.boxes.xyxyn[0].cpu().numpy())  # xyxynは(x_min, y_min, x_max, y_max)の順で正規化されている
    x1, y1, x2, y2 = bbox[0]*image.shape[1], bbox[1]*image.shape[0], bbox[2]*image.shape[1], bbox[3]*image.shape[0]
    image = image[int(y1):int(y2), int(x1):int(x2)]

    # 512x512にリサイズ/正規化/テンソル化
    transform = get_augmentation_validation()
    img = transform(image=image)['image'].unsqueeze(0).to(device)

    output = net_model(img)
    prob = torch.sigmoid(output)
    pred = (prob > 0.50).float().squeeze().cpu().numpy()

    # マスク画像を保存
    cv2.imwrite(f'{output_dir}/{mask_name(img_path)}', (pred * 255).astype(np.uint8))

if __name__ == "__main__":
    # デバイス設定
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    args = argparse.ArgumentParser()
    args.add_argument("--input_dir", type=str, required=True)
    args.add_argument("--output_dir", type=str, required=True)
    args.add_argument("--model_path", type=str, required=True)
    args.add_argument("--start", type=str, default=None,
                      help="対象期間の開始日時 (YYYYMMDD / YYYYMMDD-HH / YYYYMMDD-HHMM)。未指定なら制限なし")
    args.add_argument("--end", type=str, default=None,
                      help="対象期間の終了日時 (YYYYMMDD / YYYYMMDD-HH / YYYYMMDD-HHMM)。指定した日・時・分の終わりまで含む。未指定なら制限なし")
    parsed = args.parse_args()

    input_dir = parsed.input_dir
    output_dir = parsed.output_dir
    model_path = parsed.model_path
    start_dt = parse_arg_time(parsed.start) if parsed.start else None
    end_dt = parse_arg_time(parsed.end, is_end=True) if parsed.end else None
    if start_dt is not None and end_dt is not None and start_dt > end_dt:
        raise ValueError(f"--start ({parsed.start}) is later than --end ({parsed.end})")
    #yolo_path = "/home/hidayat/MelonNetSegmentation/fruit-detect/results/runs/yolo11n-seg-melon6/weights/best.pt" # 変更箇所
    yolo_path = str(Path(__file__).resolve().parents[2] / "model_weight" / "yolo-seg.pt")   # 共有の重み

    if not Path(output_dir).exists():
        Path(output_dir).mkdir(parents=True)

    # 学習済みのモデルをロード
    net_model = create_model({"name": "UNet", "encoder_name": "resnet34", "encoder_weights": "imagenet"})
    net_model.load_state_dict(torch.load(model_path)['model_state_dict'])
    net_model = net_model.to(device)
    net_model.eval()

    # melon_model = YOLO(yolo_path)

    # for img_path in tqdm(Path(input_dir).glob("*.jpg")):
    #     make_mask(melon_model, net_model, img_path, output_dir)
    melon_model = YOLO(yolo_path)

    image_paths = sorted(Path(input_dir).glob("*.jpg")) # 先にリスト化
    image_paths = filter_by_period(image_paths, start_dt, end_dt)
    print(f"Target images: {len(image_paths)}")

    for img_path in tqdm(image_paths):
        try:
            make_mask(melon_model, net_model, img_path, output_dir)
        except Exception as e:
            # エラーが発生した場合、ファイル名とエラー内容を表示して処理を続行
            print(f"Error processing {img_path.name}: {e}")
            continue