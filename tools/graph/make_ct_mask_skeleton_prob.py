"""
make_ct_mask_skeleton.py の別バージョン。網目マスクを make_mask_probability_map.py と同じ設定
（既定: 学習時と同じ倍率で入力 → 出力を --out_size 256 に縮小）で作る。
切り抜き・細線化・分岐点検出・重ね合わせ・出力先は make_ct_mask_skeleton.py と同じ。

マスクの作り方（make_mask_probability_map.py --out_size 256 と同一）:
  1. BBox 切り抜き → Resize(512) → CenterCrop(256) → Resize(512)（学習時と同じ倍率）→ U-Net
  2. sigmoid の確率マップを INTER_AREA で out_size（既定 256）に縮小
  3. 閾値 0.5 で二値化（--save_prob なら確率×255 のまま保存し、そのまま細線化に使う）

--save_prob のとき:
  細線化前の二値化は確率マップに対して行うので、--threshold は確率×255 の閾値になる
  （既定 100 ≒ 確率 0.39。二値マスクと同じ 0.5 にするなら --threshold 127）。
  --low_threshold によるヒステリシス二値化もこのときだけ意味を持つ。

使い方の例:
  python make_ct_mask_skeleton_prob.py --input_dir ./images/melonA --output_dir ./ct256/melonA \
      --model_path ../../net-engine/models/best_model.pth --start 20260206 --end 20260330
"""

import argparse
import sys
from pathlib import Path


sys.path.append(str(Path(__file__).resolve().parent))
from make_ct_mask_skeleton import add_common_args, run  # noqa: E402  （net-engine をパスに追加する）
from netcore.inference.models import load_unet  # noqa: E402
from netcore.inference.segment import predict_mask_prob  # noqa: E402
from augmentations import get_augmentation_validation  # noqa: E402  (make_ct_mask_skeleton が net-engine をパスに追加済み)


def main():
    ap = argparse.ArgumentParser(
        description="元画像から中心切り抜き・網目マスク（make_mask_probability_map.py と同じ設定）・細線化画像を一括作成")
    add_common_args(ap)
    ap.add_argument("--out_size", type=int, default=256,
                    help="マスクの出力サイズ（既定256。0ならモデル出力のまま=512、--legacy_scale なら256）")
    ap.add_argument("--legacy_scale", action="store_true", help="従来の256px入力（学習時と倍率が違う）")
    ap.add_argument("--save_prob", action="store_true",
                    help="二値化せず確率マップ(0-255)をマスクとして保存し、そのまま細線化に使う")
    args = ap.parse_args()

    def make_predict():
        net_model, device = load_unet(args.model_path)
        transform = get_augmentation_validation(match_train_scale=not args.legacy_scale)
        return lambda fruit: predict_mask_prob(net_model, transform, device, fruit,
                                               args.out_size, args.save_prob)

    run(args, make_predict)


if __name__ == "__main__":
    main()
