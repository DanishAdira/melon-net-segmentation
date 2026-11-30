"""U-Net による網目のマスクの推論。前処理（get_augmentation_validation）は学習と同じものを使う。
"""

import cv2
import numpy as np
import torch

from augmentations import get_augmentation_validation  # noqa: F401  net-engine/augmentations（学習と共有）


def predict_mask_prob(net_model, transform, device, fruit, out_size=256, save_prob=False):
    """make_mask_probability_map.make_mask と同じ計算で 0-255 のマスクを返す。"""
    x = transform(image=fruit)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(net_model(x)).squeeze().cpu().numpy()
    if out_size and prob.shape[0] != out_size:
        prob = cv2.resize(prob, (out_size, out_size), interpolation=cv2.INTER_AREA)
    out = prob if save_prob else (prob > 0.50).astype(np.float32)
    return (out * 255).round().astype(np.uint8)
