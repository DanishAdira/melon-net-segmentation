import torch
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageFile
from tqdm import tqdm

# melon-net-segmentation の engine ディレクトリへのパス
sys.path.append('/home/hidayat/MelonNetSegmentation/engine')  # ← 自分の環境に合わせる
from models import create_model
from augmentations import get_augmentation_validation

ImageFile.LOAD_TRUNCATED_IMAGES = True


def load_bbox_from_crop_json(crop_dir, stem):
    """
    proposal.py が出力した crop/{i:04d}.json から追跡 bbox を読む。
    stem は "I_0059" or "R_0059" のような画像ファイル名の拡張子なし部分。
    """
    # "I_0059" / "R_0059" → "0059"
    frame_id = stem.split("_", 1)[1] if "_" in stem else stem
    json_path = Path(crop_dir) / f"{frame_id}.json"
    if not json_path.exists():
        return None
    with open(json_path) as f:
        b = json.load(f)
    return int(b["x"]), int(b["y"]), int(b["w"]), int(b["h"])


def make_mask(net_model, img_path, output_dir, crop_dir, device, transform):
    image = np.array(Image.open(img_path).convert('RGB'))
    H, W = image.shape[:2]

    bbox = load_bbox_from_crop_json(crop_dir, img_path.stem)
    if bbox is None:
        print(f"skip (no crop json for {img_path.name})")
        return
    x, y, w, h = bbox
    # 画像範囲内にクリップ
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        print(f"skip (empty crop for {img_path.name})")
        return

    img = transform(image=crop)['image'].unsqueeze(0).to(device)
    output = net_model(img)
    prob = torch.sigmoid(output)
    pred = (prob > 0.50).float().squeeze().cpu().numpy()

    out_name = f"pr_{img_path.stem}.png"
    cv2.imwrite(str(Path(output_dir) / out_name),
                (pred * 255).astype(np.uint8))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True,
                        help="影除去出力ディレクトリ（例: videos/proposal/pinode46_20260825）")
    parser.add_argument("--crop_dir", type=str, required=True,
                        help="追跡 bbox が入った crop ディレクトリ（例: 上記/crop）")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True,
                        help="U-Net の best_model.pth パス")
    parser.add_argument("--prefix", type=str, default="R_",
                        help="処理対象のファイル名プレフィックス（I_ / R_ / S_）")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    net_model = create_model({
        "name": "UNet",
        "encoder_name": "resnet34",
        "encoder_weights": "imagenet",
    })
    net_model.load_state_dict(torch.load(args.model_path)['model_state_dict'])
    net_model = net_model.to(device)
    net_model.eval()

    transform = get_augmentation_validation()

    image_paths = sorted(Path(args.input_dir).glob(f"{args.prefix}*.png"))
    if not image_paths:
        print(f"no images matched {args.input_dir}/{args.prefix}*.png")

    for img_path in tqdm(image_paths):
        try:
            make_mask(net_model, img_path, args.output_dir,
                      args.crop_dir, device, transform)
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
            continue