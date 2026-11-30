"""5. 切り抜き
最後の座標系で中心 c・一辺 2r の正方形（= 仮想の BBox。U-Net の前処理がその中央 50%、
一辺 r を使う）を、各フレームの座標系に写して切り抜く。画像の外は黒で埋め、
見えている範囲のマスクを一緒に返す（位置はずらさない）。
"""

import cv2
import numpy as np


def crop_matrix(c_common, r_common, T_frame, S):
    """出力画像（S x S）の画素 → フレームの画素の 3x3 行列。
    出力は共通の座標系で中心 c・一辺 2r の正方形（軸に平行）。T_frame はそのフレームの区間の変換。"""
    k = 2 * r_common / S
    A = np.array([[k, 0, c_common[0] - r_common], [0, k, c_common[1] - r_common], [0, 0, 1]], float)
    return np.linalg.inv(T_frame) @ A


def warp_crop(image, Minv, S, interp=cv2.INTER_LINEAR):
    """Minv（出力の画素 → 元画像の画素）で切り抜く。画像の外は黒。返り値: (切り抜き, 見えている範囲 0/255)"""
    flags = interp | cv2.WARP_INVERSE_MAP
    crop = cv2.warpAffine(image, Minv[:2], (S, S), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpAffine(np.full(image.shape[:2], 255, np.uint8), Minv[:2], (S, S),
                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return crop, valid


def square_corners(Minv, S, ratio=1.0):
    """出力画像の中央 ratio の正方形の4隅を、フレームの画素座標で返す（元画像に描く用）。"""
    a, b = S * (1 - ratio) / 2, S * (1 + ratio) / 2
    q = np.array([[a, a, 1], [b, a, 1], [b, b, 1], [a, b, 1]], float)
    return (Minv @ q.T).T[:, :2]
