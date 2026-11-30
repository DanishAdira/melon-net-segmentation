"""1. 検出と見切れの判定
YOLO（セグメンテーション版）の果実マスクの輪郭点と BBox。BBox が画像の端から delta px 以内なら見切れ。
"""

import numpy as np


def resample_contour(poly, step=2.0):
    """多角形の輪郭を、弧長 step px ごとの点に打ち直す（頂点の密度の偏りで RANSAC の票が偏らないように）。"""
    poly = np.asarray(poly, float).reshape(-1, 2)
    if len(poly) < 3:
        return poly
    closed = np.vstack([poly, poly[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return poly
    t = np.arange(0, s[-1], step)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], 1)


def detect_fruit(yolo, path, conf=0.0, step=2.0):
    """YOLO（セグメンテーション版）で果実を検出する。最も信頼度の高い1つを使う。
    返り値: dict(box=(x1, y1, x2, y2) 画素, contour=Nx2 の輪郭点, poly=元の多角形, conf, shape=(H, W))
    または None（未検出・信頼度不足）。"""
    res = yolo(str(path), verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return None
    k = int(np.argmax(res.boxes.conf.cpu().numpy()))
    c = float(res.boxes.conf[k])
    if conf > 0 and c < conf:
        return None
    H, W = res.orig_shape
    box = tuple(float(v) for v in res.boxes.xyxy[k].cpu().numpy())
    poly = None
    if res.masks is not None and len(res.masks.xy) > k and len(res.masks.xy[k]) >= 3:
        poly = np.asarray(res.masks.xy[k], float)   # 元画像の画素座標の輪郭（findContours 相当）
    if poly is None:   # セグメンテーションでないモデル: BBox の内接楕円で代用
        x1, y1, x2, y2 = box
        a = np.linspace(0, 2 * np.pi, 180, endpoint=False)
        poly = np.stack([(x1 + x2) / 2 + (x2 - x1) / 2 * np.cos(a),
                         (y1 + y2) / 2 + (y2 - y1) / 2 * np.sin(a)], 1)
    return dict(box=box, poly=poly, contour=resample_contour(poly, step), conf=c, shape=(H, W))


def edge_flags(box, shape, delta=2.0):
    """BBox が画像の上下左右の端から delta px 以内にあれば、その向きに見切れているとみなす。"""
    H, W = shape
    x1, y1, x2, y2 = box
    return dict(cut_top=y1 <= delta, cut_bottom=y2 >= H - delta,
                cut_left=x1 <= delta, cut_right=x2 >= W - delta)
