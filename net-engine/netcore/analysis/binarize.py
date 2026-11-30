"""前処理: 二値化（ぼかし・ヒステリシス・小さな網目片と穴の除去）と細線化。
既定値（blur=9, low=0, min_obj=0, min_hole=0）は既存実装と同一。
blur(9,9) は二値マスクに対しては「線を太らせて小さなセルを埋める」処理になり、
網目が密な領域ほど分岐点が消える。blur=0 と min_obj / min_hole の組み合わせを推奨。
"""

import cv2
import numpy as np
from skimage.measure import label
from skimage.morphology import skeletonize


def _remove_small(b, min_area, connectivity):
    """b の連結成分のうち面積 min_area 未満を消す（skimage のバージョン差を避けて自前実装）。"""
    if min_area <= 0:
        return b
    lab = label(b, connectivity=connectivity)
    areas = np.bincount(lab.ravel())
    keep = areas >= min_area
    keep[0] = False
    return keep[lab]


def binarize_image(image_array, threshold=100, blur=9, low=0, min_obj=0, min_hole=0):
    """image_array: U-Net の二値マスク(0/255) または確率マップ(0-255, make_mask.py --save_prob)。
    blur    : 平均ぼかしのカーネルサイズ（0 で無効）
    low     : >0 ならヒステリシス二値化。threshold 超の画素に連結する low 超の画素も網目にする
              （確率マップ入力のときのみ意味がある。二値マスクでは変化しない）
    min_obj : この面積[px]未満の孤立した網目片を消す
    min_hole: この面積[px]未満の穴（網目のすき間）を埋める。小さいセルを消さないよう小さく保つ"""
    img = cv2.blur(image_array, (blur, blur)) if blur and blur > 1 else image_array
    if low and low > 0:
        from skimage.filters import apply_hysteresis_threshold
        b = apply_hysteresis_threshold(img, low, threshold)
    else:
        b = img > threshold
    b = _remove_small(b, min_obj, connectivity=2)
    b = ~_remove_small(~b, min_hole, connectivity=1)
    return b.astype(np.uint8) * 255


def thin_image(binary_image):
    return skeletonize(binary_image // 255).astype(np.uint8) * 255
