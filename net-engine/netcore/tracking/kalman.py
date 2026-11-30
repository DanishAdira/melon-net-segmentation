"""3. 画角調整の検出 / 4. 時系列の平滑化
状態 (cx, cy, r, vx, vy, vr) の等速モデル。観測誤差は 1 / 見えている弧の割合² に比例。
前向きカルマンフィルタの予測から観測が thr σ 以上外れ、次の観測もその新しい位置に乗っていれば
画角調整（次で戻れば外れ値）。RTS スムーザで後ろ向きに修正し、半径には単調回帰（減らないように）をかける。
"""

import math

import numpy as np

from .transform import IDENTITY, circle_similarity, sim_angle, sim_scale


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
