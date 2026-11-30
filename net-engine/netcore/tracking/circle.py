"""2. 円の当てはめ（RANSAC → Taubin 法の最小二乗）
画像の端から delta px 以内の輪郭点を除き、3点を通る円で RANSAC。半径が前回の推定値の
r_lo〜r_hi 倍の外にある円は除外する。出力: 中心・半径・見えている弧の割合・残差。
"""

import math

import numpy as np


def circle_from_3(p):
    """3点を通る円 (cx, cy, r)。一直線に近ければ None。"""
    (x1, y1), (x2, y2), (x3, y3) = p
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return cx, cy, math.hypot(x1 - cx, y1 - cy)


def fit_circle_kasa(pts):
    """Kåsa 法: x² + y² + D x + E y + F = 0 の線形最小二乗。"""
    x, y = pts[:, 0], pts[:, 1]
    A = np.stack([x, y, np.ones_like(x)], 1)
    D, E, F = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)[0]
    cx, cy = -D / 2, -E / 2
    return cx, cy, math.sqrt(max(cx * cx + cy * cy - F, 0))


def fit_circle_taubin(pts):
    """Taubin 法（Chernov の実装に準拠）。短い弧でも Kåsa 法より半径が小さく偏りにくい。"""
    if len(pts) < 3:
        return None
    mean = pts.mean(0)
    u, v = (pts - mean).T
    z = u * u + v * v
    zm = z.mean()
    z0 = (z - zm) / (2 * math.sqrt(zm)) if zm > 0 else z
    Z = np.stack([z0, u, v], 1)
    try:
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    except np.linalg.LinAlgError:
        return fit_circle_kasa(pts)
    a = Vt[2]
    a0 = a[0] / (2 * math.sqrt(zm)) if zm > 0 else a[0]
    a3 = -zm * a0
    if abs(a0) < 1e-12:
        return fit_circle_kasa(pts)
    cx, cy = -a[1] / (2 * a0) + mean[0], -a[2] / (2 * a0) + mean[1]
    r = math.sqrt(max(a[1] ** 2 + a[2] ** 2 - 4 * a0 * a3, 0)) / (2 * abs(a0))
    return cx, cy, r


def arc_fraction(pts, cx, cy, bins=72):
    """中心から見た点の角度が占める範囲 ÷ 360°（5° ごとの区間のうち点がある区間の割合）。"""
    if len(pts) == 0:
        return 0.0
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    idx = ((ang + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    return len(np.unique(idx)) / bins


def fit_circle_ransac(contour, shape, delta=2.0, tau_frac=0.02, n_iter=300, r_prior=None,
                      r_lo=0.8, r_hi=1.2, min_frac=0.15, rng=None):
    """輪郭点に円を当てはめる。
    tau_frac: インライアとみなす |距離 − 半径| の上限（半径に対する割合）
    r_prior : 前回の半径の推定値。あれば r_lo〜r_hi 倍の外の円を除外する（候補がなければ制約なしでやり直す）
    min_frac: インライアの弧の割合がこれ未満なら失敗とする
    返り値: dict(cx, cy, r, arc_frac, resid, n_inlier, n_points, prior_used, prior_violated) または None"""
    rng = rng or np.random.default_rng(0)
    H, W = shape
    pts = np.asarray(contour, float)
    keep = ((pts[:, 0] > delta) & (pts[:, 0] < W - 1 - delta) &
            (pts[:, 1] > delta) & (pts[:, 1] < H - 1 - delta))
    pts = pts[keep]
    n = len(pts)
    if n < 10:
        return None
    r_max = 2 * max(H, W)   # 画像よりはるかに大きい円（ほぼ直線への当てはめ）は除く

    def search(constrain):
        best, best_n = None, 0
        for _ in range(n_iter):
            c = circle_from_3(pts[rng.choice(n, 3, replace=False)])
            if c is None or not 2 < c[2] < r_max:
                continue
            if constrain and not r_lo * r_prior <= c[2] <= r_hi * r_prior:
                continue
            inl = np.abs(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) - c[2]) < tau_frac * c[2]
            k = int(inl.sum())
            if k > best_n:
                best, best_n = inl, k
        return best

    constrained = bool(r_prior)
    inl = search(True) if constrained else None
    violated = constrained and inl is None
    if inl is None:
        inl = search(False)
    if inl is None or inl.sum() < 5:
        return None
    # インライアだけで最小二乗 → 決めた円でインライアを取り直して、もう1回
    q = pts[inl]
    c = fit_circle_taubin(q)
    for _ in range(2):
        if c is None:
            return None
        inl = np.abs(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) - c[2]) < tau_frac * c[2]
        if inl.sum() < 5:
            return None
        q = pts[inl]
        c = fit_circle_taubin(q)
    if c is None:
        return None
    cx, cy, r = c
    frac = arc_fraction(q, cx, cy)
    if frac < min_frac:
        return None
    resid = float(np.sqrt(np.mean((np.hypot(q[:, 0] - cx, q[:, 1] - cy) - r) ** 2)))
    return dict(cx=float(cx), cy=float(cy), r=float(r), arc_frac=float(frac), resid=resid,
                n_inlier=int(len(q)), n_points=int(n), prior_used=constrained and not violated,
                prior_violated=bool(violated))
