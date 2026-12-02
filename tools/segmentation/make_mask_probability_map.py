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
from make_mask import parse_arg_time, filter_by_period, mask_name

def make_mask(melon_model, net_model, img_path, output_dir, save_prob=False, legacy_scale=False,
              out_size=0):
    """save_prob=True で、0.5で二値化せず確率マップ(0-255)をそのまま保存する。
    後段（calc_net_metrics.py / net_graph_viz.py）で閾値やヒステリシス二値化を選べるようにするため。
    legacy_scale=True で従来の256px入力（学習時と倍率が異なる）に戻す。
    out_size>0 で出力をそのサイズに縮小（例: 256 にすると従来と同じ画素スケールで指標を比較できる）。"""
    image = np.array(Image.open(img_path).convert('RGB'))
    result = melon_model(img_path)[0]
    bbox = list(result.boxes.xyxyn[0].cpu().numpy())  # xyxynは(x_min, y_min, x_max, y_max)の順で正規化されている
    x1, y1, x2, y2 = bbox[0]*image.shape[1], bbox[1]*image.shape[0], bbox[2]*image.shape[1], bbox[3]*image.shape[0]
    image = image[int(y1):int(y2), int(x1):int(x2)]

    # 512x512にリサイズ -> 中央256pxを切り出し -> (legacy_scale でなければ)512x512に拡大/正規化/テンソル化
    transform = get_augmentation_validation(match_train_scale=not legacy_scale)
    img = transform(image=image)['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        output = net_model(img)
    prob = torch.sigmoid(output).squeeze().cpu().numpy()
    if out_size and prob.shape[0] != out_size:
        prob = cv2.resize(prob, (out_size, out_size), interpolation=cv2.INTER_AREA)
    out = prob if save_prob else (prob > 0.50).astype(np.float32)

    # マスク画像を保存（save_prob のときは確率×255。拡張子は可逆の png にする）
    name = mask_name(img_path)
    if save_prob:
        name = str(Path(name).with_suffix(".png"))
    cv2.imwrite(f'{output_dir}/{name}', (out * 255).round().astype(np.uint8))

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
    args.add_argument("--save_prob", action="store_true", help="二値化せず確率マップ(0-255)を保存")
    args.add_argument("--legacy_scale", action="store_true", help="従来の256px入力（学習時と倍率が違う）")
    args.add_argument("--out_size", type=int, default=0, help="出力サイズ（0ならモデル出力のまま。legacy_scale なしで512、ありで256）")

    opt = args.parse_args()
    input_dir = opt.input_dir
    output_dir = opt.output_dir
    model_path = opt.model_path
    start_dt = parse_arg_time(opt.start) if opt.start else None
    end_dt = parse_arg_time(opt.end, is_end=True) if opt.end else None
    if start_dt is not None and end_dt is not None and start_dt > end_dt:
        raise ValueError(f"--start ({opt.start}) is later than --end ({opt.end})")
    yolo_path = str(Path(__file__).resolve().parents[2] / "model_weight" / "yolo-seg.pt")   # 共有の重み

    if not Path(output_dir).exists():
        Path(output_dir).mkdir(parents=True)

    # 学習済みのモデルをロード
    net_model = create_model({"name": "UNet", "encoder_name": "resnet34", "encoder_weights": "imagenet"})
    net_model.load_state_dict(torch.load(model_path)['model_state_dict'])
    net_model = net_model.to(device)
    net_model.eval()

    melon_model = YOLO(yolo_path)

    image_paths = sorted(Path(input_dir).glob("*.jpg")) # 先にリスト化
    image_paths = filter_by_period(image_paths, start_dt, end_dt)
    print(f"Target images: {len(image_paths)}")

    for img_path in tqdm(image_paths):
        try:
            make_mask(melon_model, net_model, img_path, output_dir,
                      save_prob=opt.save_prob, legacy_scale=opt.legacy_scale, out_size=opt.out_size)
        except Exception as e:
            # エラーが発生した場合、ファイル名とエラー内容を表示して処理を続行
            print(f"Error processing {img_path.name}: {e}")
            continue
