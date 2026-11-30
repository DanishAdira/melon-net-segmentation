"""
果実の位置・大きさを時系列で追跡し、見切れても同じ果面（果実の中央領域）を切り抜くための処理。
net_timeseries_tracked_app_gradio.py から使う。UI（gradio）には依存しない。

段階:
  1. 検出と見切れの判定  detect_fruit / edge_flags
     YOLO（セグメンテーション版）の果実マスクの輪郭点と BBox。BBox が画像の端から delta px 以内なら見切れ。
  2. 円の当てはめ        fit_circle_ransac（RANSAC → Taubin 法の最小二乗）
     画像の端から delta px 以内の輪郭点を除き、3点を通る円で RANSAC。半径が前回の推定値の
     r_lo〜r_hi 倍の外にある円は除外する。出力: 中心・半径・見えている弧の割合・残差。
  3. 画角調整の検出と座標の引き継ぎ  detect_view_changes / estimate_similarity
     前向きカルマンフィルタの予測から観測が thr σ 以上外れ、次の観測もその新しい位置に
     乗っていれば画角調整（次で戻れば外れ値）。調整日時の指定があればそれも使う。
     調整前後のフレームの果実領域で SIFT の対応点を取り、相似変換を estimateAffinePartial2D（RANSAC）で
     推定して、それより前の推定値をすべて最後の座標系に写す。
  4. 時系列の平滑化      kalman_rts / isotonic_increasing
     状態 (cx, cy, r, vx, vy, vr) の等速モデル。観測誤差は 1 / 見えている弧の割合² に比例。
     RTS スムーザで後ろ向きに修正し、半径には単調回帰（減らないように）をかける。
  5. 切り抜き            crop_matrix / warp_crop
     最後の座標系で中心 c・一辺 2r の正方形（= 仮想の BBox。U-Net の前処理がその中央 50%、
     一辺 r を使う）を、各フレームの座標系に写して切り抜く。画像の外は黒で埋め、
     見えている範囲のマスクを一緒に返す（位置はずらさない）。

座標系: 「フレームの座標系」= その画像の画素座標。「共通の座標系」= 最後の区間（最後の画角調整より後）の
画素座標。区間 k の点 x は T_k(x) = s R x + t で共通の座標系に写る（T_k は 3x3 の行列で持つ）。
"""

import math

import cv2
import numpy as np

IDENTITY = np.eye(3)


# ---------------------------------------------------------------------------
# 1. 検出と見切れの判定
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 2. 円の当てはめ
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 相似変換（3x3 行列）
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 4. カルマンフィルタ + RTS スムーザ
# ---------------------------------------------------------------------------
class CVModel:
    """状態 (cx, cy, r, vx, vy, vr) の等速モデル。時間の単位は日。
    sig_pos / sig_r : 弧がすべて見えているときの観測誤差の標準偏差 [px]
    q_pos / q_r     : 加速度（ランダム）の強さ [px / 日^1.5]。大きいほど観測に素早く追従する"""

    def __init__(self, sig_pos, sig_r, q_pos, q_r, min_arc=0.05):
        self.sig = np.array([sig_pos, sig_pos, sig_r], float)
        self.q = np.array([q_pos, q_pos, q_r], float) ** 2
        self.min_arc = min_arc
        self.Hm = np.hstack([np.eye(3), np.zeros((3, 3))])

    def F(self, dt):
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        return F

    def Q(self, dt):
        dt = max(dt, 0.0)
        Q = np.zeros((6, 6))
        for i in range(3):
            Q[i, i] = self.q[i] * dt ** 3 / 3
            Q[i, i + 3] = Q[i + 3, i] = self.q[i] * dt ** 2 / 2
            Q[i + 3, i + 3] = self.q[i] * dt
        return Q + 1e-9 * np.eye(6)

    def R(self, arc):
        return np.diag((self.sig / max(arc, self.min_arc)) ** 2)

    def init(self, z, arc, vel_sd):
        x = np.concatenate([z, np.zeros(3)])
        P = np.zeros((6, 6))
        P[:3, :3] = self.R(arc)
        P[3:, 3:] = np.diag(np.asarray(vel_sd, float) ** 2)
        return x, P

    def predict(self, x, P, dt):
        F = self.F(dt)
        return F @ x, F @ P @ F.T + self.Q(dt)

    def innovation(self, x, P, z, arc):
        nu = z - self.Hm @ x
        S = self.Hm @ P @ self.Hm.T + self.R(arc)
        return nu, S, float(math.sqrt(max(nu @ np.linalg.solve(S, nu), 0)))

    def update(self, x, P, z, arc):
        nu, S, _ = self.innovation(x, P, z, arc)
        K = P @ self.Hm.T @ np.linalg.inv(S)
        x = x + K @ nu
        P = (np.eye(6) - K @ self.Hm) @ P
        return x, (P + P.T) / 2


def transform_state(x, P, T):
    """状態とその共分散を相似変換 T で写す（位置・速度は s R で、半径・その速度は s 倍）。"""
    s = sim_scale(T)
    A = np.zeros((6, 6))
    A[:2, :2] = A[3:5, 3:5] = T[:2, :2]
    A[2, 2] = A[5, 5] = s
    x = A @ x
    x[:2] += T[:2, 2]
    return x, A @ P @ A.T


def kalman_rts(t, Z, arc, model, vel_sd):
    """t: 日（昇順）、Z: Nx3 の観測（NaN の行は観測なし）、arc: 見えている弧の割合。
    最初の観測より前の時点は推定しない（NaN）。返り値: (平滑化した状態 Nx6, 共分散 Nx6x6)"""
    N = len(t)
    xs_f, Ps_f, xs_p, Ps_p = np.full((N, 6), np.nan), np.full((N, 6, 6), np.nan), \
        np.full((N, 6), np.nan), np.full((N, 6, 6), np.nan)
    obs = ~np.isnan(Z).any(1)
    if not obs.any():
        return xs_f, Ps_f
    i0 = int(np.argmax(obs))
    x, P = model.init(Z[i0], arc[i0], vel_sd)
    xs_p[i0], Ps_p[i0], xs_f[i0], Ps_f[i0] = x, P, x, P
    for i in range(i0 + 1, N):
        x, P = model.predict(x, P, t[i] - t[i - 1])
        xs_p[i], Ps_p[i] = x, P
        if obs[i]:
            x, P = model.update(x, P, Z[i], arc[i])
        xs_f[i], Ps_f[i] = x, P
    xs, Ps = xs_f.copy(), Ps_f.copy()
    for i in range(N - 2, i0 - 1, -1):
        F = model.F(t[i + 1] - t[i])
        C = Ps_f[i] @ F.T @ np.linalg.pinv(Ps_p[i + 1])
        xs[i] = xs_f[i] + C @ (xs[i + 1] - xs_p[i + 1])
        Ps[i] = Ps_f[i] + C @ (Ps[i + 1] - Ps_p[i + 1]) @ C.T
    return xs, Ps


def isotonic_increasing(y, w=None):
    """単調非減少への重み付き最小二乗の当てはめ（PAV 法）。NaN はそのまま残す。"""
    y = np.asarray(y, float)
    out = y.copy()
    ok = ~np.isnan(y)
    v = y[ok]
    ww = np.ones_like(v) if w is None else np.asarray(w, float)[ok]
    blocks = []   # [平均, 重み, 個数]
    for yi, wi in zip(v, ww):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, n2 = blocks.pop()
            m1, w1, n1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    out[ok] = np.concatenate([[m] * n for m, _, n in blocks]) if blocks else v
    return out


# ---------------------------------------------------------------------------
# 3. 画角調整の検出（前向きフィルタ）
# ---------------------------------------------------------------------------
def detect_view_changes(t, Z, arc, model, vel_sd, thr=4.0, forced=(), get_transform=None):
    """観測の時系列から画角調整（区間の切れ目）と外れ値を見つけ、各区間から共通の座標系への変換を求める。
    t, Z, arc: kalman_rts と同じ（Z はフレームの座標系のまま）
    forced    : 必ず区間を切るフレームの番号（調整日時の記録から）
    get_transform(i_prev, i_new): フレーム i_prev → i_new の相似変換を返す関数 → (3x3 または None, 方法の文字列)
    返り値: dict(segment=各フレームの区間番号, T=各区間 → 共通の座標系の 3x3 のリスト,
                 outlier=外れ値の bool 配列, maha=予測からのずれ [σ], changes=[{...}])"""
    N = len(t)
    obs = ~np.isnan(Z).any(1)
    forced = set(int(i) for i in forced)
    seg = np.zeros(N, int)
    outlier = np.zeros(N, bool)
    maha = np.full(N, np.nan)
    M_next = []   # M_next[k]: 区間 k → 区間 k+1 の変換
    changes = []
    x = P = None
    last = None   # 直前に採用した観測の番号
    k = 0
    idx = list(np.where(obs)[0])
    for n, i in enumerate(idx):
        if x is None:
            x, P = model.init(Z[i], arc[i], vel_sd)
            last = i
            seg[i:] = k
            continue
        xp, Pp = model.predict(x, P, t[i] - t[last])
        _, _, d = model.innovation(xp, Pp, Z[i], arc[i])
        maha[i] = d
        is_forced = any(last < f <= i for f in forced)
        jump = is_forced
        if not jump and d > thr:
            # 次の観測が、この観測（新しい位置）に乗っていれば画角調整、そうでなければ外れ値
            nxt = idx[n + 1] if n + 1 < len(idx) else None
            if nxt is not None:
                S2 = model.R(arc[i]) + model.R(arc[nxt]) + model.Q(t[nxt] - t[i])[:3, :3]
                nu2 = Z[nxt] - Z[i]
                d2 = float(math.sqrt(max(nu2 @ np.linalg.solve(S2, nu2), 0)))
                jump = d2 <= thr
            if not jump:
                outlier[i] = True
                continue
        if jump:
            M, how = get_transform(last, i) if get_transform else (None, "")
            if M is None:   # 調整前の座標系での予測位置 → 調整後の観測（成長の分は予測に入っている）
                M = circle_similarity(tuple(xp[:3]), tuple(Z[i]))
                how = (how + " → " if how else "") + "円の対応で代用"
            M_next.append(M)
            k += 1
            seg[i:] = k
            changes.append(dict(index=int(i), prev_index=int(last), forced=is_forced, maha=d,
                                method=how, scale=sim_scale(M), angle=sim_angle(M),
                                tx=float(M[0, 2]), ty=float(M[1, 2])))
            x, P = transform_state(x, P, M)
            xp, Pp = model.predict(x, P, t[i] - t[last])
            # 変換が合っていなければ（予測から大きく外れる）、その観測から始め直す
            if model.innovation(xp, Pp, Z[i], arc[i])[2] > thr:
                x, P = model.init(Z[i], arc[i], vel_sd)
                changes[-1]["restart"] = True
                last = i
                continue
        x, P = model.update(xp, Pp, Z[i], arc[i])
        last = i
    # 区間 k → 最後の区間（共通の座標系）
    K = len(M_next)
    T = [IDENTITY.copy() for _ in range(K + 1)]
    for kk in range(K - 1, -1, -1):
        T[kk] = T[kk + 1] @ M_next[kk]
    return dict(segment=seg, T=T, outlier=outlier, maha=maha, changes=changes)


# ---------------------------------------------------------------------------
# 5. 切り抜き
# ---------------------------------------------------------------------------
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
