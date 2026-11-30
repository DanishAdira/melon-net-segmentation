"""相似変換（3x3 行列）と、画角調整の前後の SIFT の対応点による推定。
座標系: 区間 k の点 x は T_k(x) = s R x + t で共通の座標系（最後の区間の画素座標）に写る。
"""

import math

import cv2
import numpy as np

IDENTITY = np.eye(3)


def to3(M):
    return np.vstack([np.asarray(M, float).reshape(2, 3), [0, 0, 1]])


def sim_scale(T):
    return float(math.sqrt(abs(np.linalg.det(T[:2, :2]))))


def sim_angle(T):
    return float(math.degrees(math.atan2(T[1, 0], T[0, 0])))


def apply_T(T, cx, cy, r):
    x, y, _ = T @ np.array([cx, cy, 1.0])
    return float(x), float(y), float(r * sim_scale(T))


def circle_similarity(a, b):
    """円 a = (cx, cy, r) → 円 b への相似変換（回転なし）。SIFT が使えないときの代わり。"""
    s = b[2] / a[2]
    return np.array([[s, 0, b[0] - s * a[0]], [0, s, b[1] - s * a[1]], [0, 0, 1]], float)


def fruit_mask(shape, poly, dilate=0):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
    if dilate > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1)))
    return m


def estimate_similarity(img_a, img_b, mask_a=None, mask_b=None, max_side=1600, ratio=0.75,
                        min_inliers=15, ransac_thr=4.0):
    """画像 a の座標 → 画像 b の座標の相似変換を SIFT の対応点から推定する（果実の領域のみ）。
    返り値: (3x3 行列 または None, インライア数)"""
    def prep(img, mask):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        k = min(1.0, max_side / max(g.shape[:2]))
        if k < 1:
            g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            if mask is not None:
                mask = cv2.resize(mask, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        g = cv2.createCLAHE(2.0, (8, 8)).apply(g)   # 照明の違いを少し揃える
        return g, mask, k

    ga, ma, ka = prep(img_a, mask_a)
    gb, mb, kb = prep(img_b, mask_b)
    sift = cv2.SIFT_create(nfeatures=4000)
    kpa, da = sift.detectAndCompute(ga, ma)
    kpb, db = sift.detectAndCompute(gb, mb)
    if da is None or db is None or len(kpa) < 3 or len(kpb) < 3:
        return None, 0
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, *rest in knn if rest and m.distance < ratio * rest[0].distance]
    if len(good) < min_inliers:
        return None, len(good)
    pa = np.float32([kpa[m.queryIdx].pt for m in good]) / ka   # 元の解像度の座標に戻す
    pb = np.float32([kpb[m.trainIdx].pt for m in good]) / kb
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=ransac_thr,
                                         maxIters=5000, confidence=0.999)
    n_inl = int(inl.sum()) if inl is not None else 0
    if M is None or n_inl < min_inliers:
        return None, n_inl
    return to3(M), n_inl
