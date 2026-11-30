"""分岐点の曖昧さ評価（ε を変えると分岐点数が変わる問題の評価）:
  build_skeleton_graph は分岐画素の連結成分の重心を DBSCAN(eps, min_samples=1) で統合している。
  これは重心の single-linkage 階層クラスタリングを高さ eps で切ったものと厳密に同じなので、
  linkage を1回計算すれば、各統合が何 px で起きるか（統合距離 d）がすべて分かる。
  eps_lo < d <= eps_hi の統合を「曖昧候補」とし、候補ごとに次を記録する（_junction_candidates.csv）:
    d [px]、元画像の画素に換算した d、果実の径で正規化した d、その位置の網目幅 w と d/w、
    統合される2つの分岐点（eps_lo での分岐点）の次数・種類・枝の向き（縦/横の本数）、
    2点を直接結ぶ線分の長さ、撮影日時・起点日からの日数・個体ID
  d/w <= 閾値 の候補は「細線化による偽の分岐」とみなす（単一フレームのみで判断するベースライン）。
  集計（指標の表・_metrics.csv）: eps_lo / eps_hi での分岐点数、候補数、曖昧候補に関わる分岐点の割合、
  ベースライン補正後の分岐点数、eps = 1〜10 px での分岐点数。
  保存先を指定すると、保存先の直下の junction_ambiguity_summary.csv / junction_ambiguity_candidates.csv
  に画像ごとの結果を追記する（同じ画像・同じ eps_lo / eps_hi の行は置き換え）。時期・個体ごとの集計に使う。
  時系列では ambiguity_summaries で個体 x 日ごと・個体ごとに集計する。
"""

from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import convolve
from scipy.spatial.distance import cdist
from skimage.measure import label, regionprops

from ..errors import InputError
from ..io.naming import individual_id, parse_time
from .graph import build_skeleton_graph

# 分岐点の曖昧さ評価の指標（指標の表での表記）
AMB_LABELS = {
    "amb_n_clusters_lo": "分岐点数（統合のみ, eps_lo）",
    "amb_n_clusters_hi": "分岐点数（統合のみ, eps_hi）",
    "amb_n_junction_lo": "分岐点数（グラフ化, eps_lo）",
    "amb_n_junction_hi": "分岐点数（グラフ化, eps_hi）",
    "amb_n_candidates": "曖昧候補の数（eps_lo < d ≤ eps_hi の統合）",
    "amb_frac_involved": "曖昧候補に関わる分岐点の割合",
    "amb_n_artifact": "うち d/w ≤ 閾値（細線化による偽の分岐とみなす）",
    "amb_n_clusters_baseline": "分岐点数（d/w ベースラインで補正）",
    "amb_fruit_diam_px": "果実の径 [元画像 px]",
    "amb_px_scale": "マスク 1px あたりの元画像 px",
}
AMB_EPS_CURVE = range(1, 11)   # 分岐点数を記録する eps [px]（統合のみの数。linkage から求める）
AMB_SUMMARY_CSV = "junction_ambiguity_summary.csv"
AMB_CANDIDATES_CSV = "junction_ambiguity_candidates.csv"


def junction_centroids(skel01):
    """build_skeleton_graph と同じ条件（8近傍に3画素以上）の分岐画素を連結成分にまとめ、
    各成分の重心（DBSCAN に渡しているもの）と画素座標を返す。"""
    nbr = (convolve(skel01, np.ones((3, 3), int), mode="constant", cval=0) - skel01) * skel01
    regs = regionprops(label((skel01 == 1) & (nbr >= 3), connectivity=2))
    return np.array([r.centroid for r in regs], float).reshape(-1, 2), [r.coords for r in regs]


def junction_ambiguity(skel01, binary, p, ap, px_scale, fruit_diam):
    """eps_lo < d <= eps_hi で統合される分岐点の組（曖昧候補）を求める。
    DBSCAN(min_samples=1) = single-linkage を高さ eps で切ったもの、なので linkage を1回だけ計算する。
    返り値: (集計の dict, 候補ごとの DataFrame, eps_lo で作った骨格グラフ)"""
    lo, hi, thr = ap["eps_lo"], ap["eps_hi"], ap["dw_thr"]
    cents, coords = junction_centroids(skel01)
    n = len(cents)
    kw = dict(min_spur=p["min_spur"], t_angle=p["t_angle"])
    G_lo = build_skeleton_graph(skel01, eps=lo, **kw)
    G_hi = build_skeleton_graph(skel01, eps=hi, **kw)
    n_junc = lambda G: sum(1 for _, d in G.nodes(data=True)
                           if d["kind"] == "junction" and d.get("jtype") != "pass")
    if n >= 2:
        Z = linkage(cents, method="single")
        lo_lab = fcluster(Z, lo, criterion="distance")   # 統合距離 <= lo（DBSCAN の eps と同じ境界）
    else:
        Z, lo_lab = np.zeros((0, 4)), np.arange(1, n + 1)
    n_at = lambda e: n - int((Z[:, 2] <= e).sum())         # 高さ e で切ったときのクラスタ数

    # eps_lo での分岐点（クラスタ）→ G_lo のノード。ノード座標は build_skeleton_graph と同じく
    # クラスタに属する分岐画素の平均なので、最も近いノードがそのクラスタのノード
    jn = [(k, d["y"], d["x"]) for k, d in G_lo.nodes(data=True) if d["kind"] == "junction"]
    jpos = np.array([(y, x) for _, y, x in jn], float).reshape(-1, 2)
    node_of = {}
    for c in np.unique(lo_lab):
        pos = np.vstack([coords[i] for i in np.where(lo_lab == c)[0]]).mean(axis=0)
        node_of[c] = jn[int(np.argmin(np.hypot(*(jpos - pos).T)))][0]

    width = cv2.distanceTransform((binary > 0).astype(np.uint8), cv2.DIST_L2, 5) * 2
    H, W = width.shape

    def w_at(y, x):   # 網目幅 = 距離変換 x 2。重心が細線から少し外れることがあるので 3x3 の最大
        yi, xi = int(round(y)), int(round(x))
        return float(width[max(yi - 1, 0):min(yi + 2, H), max(xi - 1, 0):min(xi + 2, W)].max())

    def branches(k):   # 分岐点につながる枝の向き（縦・横の本数）
        v = [e["vertical"] for _, _, e in G_lo.edges(k, data=True)]
        return sum(v), len(v) - sum(v)

    members = {i: [i] for i in range(n)}
    rows, involved = [], set()
    for k, (a, b, d, _) in enumerate(Z):
        ma, mb = members.pop(int(a)), members.pop(int(b))
        members[n + k] = ma + mb
        if not lo < d <= hi:
            continue
        # この統合を起こした最も近い重心の組 → それぞれが属する eps_lo での分岐点
        D = cdist(cents[ma], cents[mb])
        ia, ib = np.unravel_index(np.argmin(D), D.shape)
        ca, cb = lo_lab[ma[ia]], lo_lab[mb[ib]]
        involved |= {ca, cb}
        na, nb = node_of[ca], node_of[cb]
        A, B = G_lo.nodes[na], G_lo.nodes[nb]
        wa, wb = w_at(A["y"], A["x"]), w_at(B["y"], B["x"])
        wm = (wa + wb) / 2
        dw = d / wm if wm > 0 else np.nan
        (va, ha), (vb, hb) = branches(na), branches(nb)
        direct = [e["length"] for e in (G_lo.get_edge_data(na, nb) or {}).values()]
        rows.append({
            "cand_id": len(rows), "d_px": float(d), "d_orig_px": float(d * px_scale),
            "d_rel_fruit": float(d * px_scale / fruit_diam) if fruit_diam else np.nan,
            "w_a": wa, "w_b": wb, "w_mean": wm, "d_over_w": dw, "likely_artifact": bool(dw <= thr),
            "y_a": A["y"], "x_a": A["x"], "y_b": B["y"], "x_b": B["x"],
            "degree_a": A["degree"], "degree_b": B["degree"],
            "jtype_a": A.get("jtype", ""), "jtype_b": B.get("jtype", ""),
            "n_vertical_a": va, "n_horizontal_a": ha, "n_vertical_b": vb, "n_horizontal_b": hb,
            "pair_vertical": bool(abs(B["y"] - A["y"]) > abs(B["x"] - A["x"])),
            "direct_edge_len": min(direct) if direct else np.nan,
        })
    cand = pd.DataFrame(rows)
    n_lo = n_at(lo)
    n_art = int(cand["likely_artifact"].sum()) if len(cand) else 0
    summ = {"amb_eps_lo": lo, "amb_eps_hi": hi, "amb_dw_thr": thr,
            "amb_n_clusters_lo": n_lo, "amb_n_clusters_hi": n_at(hi),
            "amb_n_junction_lo": n_junc(G_lo), "amb_n_junction_hi": n_junc(G_hi),
            "amb_n_candidates": len(cand),
            "amb_frac_involved": len(involved) / n_lo if n_lo else np.nan,
            "amb_n_artifact": n_art, "amb_n_clusters_baseline": n_lo - n_art,
            "amb_fruit_diam_px": fruit_diam, "amb_px_scale": px_scale}
    summ.update({f"amb_n_clusters_eps{e}": n_at(e) for e in AMB_EPS_CURVE})
    return summ, cand, G_lo


def ambiguity_params(eps_lo, eps_hi, dw_thr):
    ap = dict(eps_lo=float(eps_lo), eps_hi=float(eps_hi), dw_thr=float(dw_thr))
    if not ap["eps_lo"] < ap["eps_hi"]:
        raise InputError("曖昧さ評価の eps_lo は eps_hi より小さくしてください")
    return ap


def parse_origin(text):
    """起点日（YYYYMMDD）を datetime にする。空なら None。"""
    s = str(text or "").strip()
    if not s:
        return None
    try:
        return datetime.strptime(s.replace("-", "").replace("/", ""), "%Y%m%d")
    except ValueError:
        raise InputError(f"起点日を読めません: {text}（例: 20260215）")


def evaluate_ambiguity(skel01, binary, mask_shape, p, ap, fruit_wh, crop_ratio, src, ind_id, origin):
    """1枚の曖昧さ評価。画素スケール（マスク 1px が元画像の何 px か）と果実の径を求め、
    候補の表に画像の情報（ファイル名・個体ID・撮影日時・起点からの日数・eps）を付ける。
    返り値: (集計の dict, 候補の DataFrame, eps_lo の骨格グラフ, 画像の情報の dict)"""
    fw, fh = fruit_wh
    r = min(crop_ratio, 1.0)
    px_scale = (fw * r / mask_shape[1] + fh * r / mask_shape[0]) / 2
    summ, cand, G_lo = junction_ambiguity(skel01, binary, p, ap, px_scale, (fw + fh) / 2)
    shot = parse_time(src.stem)
    meta = {"file": src.name, "individual_id": str(ind_id or "").strip() or individual_id(src),
            "shot_time": f"{shot:%Y%m%d-%H%M%S}" if shot else "",
            "days_from_origin": (shot - origin).total_seconds() / 86400 if shot and origin else np.nan}
    head = list(meta) + ["amb_eps_lo", "amb_eps_hi", "amb_dw_thr"]
    cand = cand.assign(**meta, **{k: summ[k] for k in head[len(meta):]})
    cand = cand[head + [c for c in cand.columns if c not in head]]
    return summ, cand, G_lo, meta


def ambiguity_summaries(df, cand):
    """曖昧な分岐点集合を、個体 x 日ごと（時期による推移）と個体ごと（個体差）に集計する。
    candidate_rate = 曖昧候補の数 / eps_lo での分岐点数（各統合で分岐点が1つ減るので、
    eps_lo → eps_hi で分岐点数が何割減るかと同じ）"""
    d = df.assign(date=df["time"].str[:8])
    c = cand.assign(date=cand["shot_time"].str[:8]) if len(cand) else None

    def agg(g, cg):
        n_lo, n_c = g["amb_n_clusters_lo"].sum(), g["amb_n_candidates"].sum()
        has = cg is not None and len(cg)
        return {"n_frames": len(g), "n_clusters_lo": int(n_lo), "n_candidates": int(n_c),
                "candidate_rate": n_c / n_lo if n_lo else np.nan,
                "frac_involved_mean": g["amb_frac_involved"].mean(),
                "frac_involved_sd": g["amb_frac_involved"].std(),
                "artifact_share": g["amb_n_artifact"].sum() / n_c if n_c else np.nan,
                "d_over_w_median": cg["d_over_w"].median() if has else np.nan,
                "d_rel_fruit_median": cg["d_rel_fruit"].median() if has else np.nan}

    daily = []
    for (ind, date), g in d.groupby(["individual_id", "date"]):
        cg = c[(c["individual_id"] == ind) & (c["date"] == date)] if c is not None else None
        daily.append({"individual_id": ind, "date": date,
                      "days_after_pollination": g["days_after_pollination"].mean(),
                      "days_from_origin": g["days_from_origin"].mean(), **agg(g, cg)})
    by_ind = []
    for ind, g in d.groupby("individual_id"):
        cg = c[c["individual_id"] == ind] if c is not None else None
        by_ind.append({"individual_id": ind, "first_date": g["date"].min(), "last_date": g["date"].max(),
                       **agg(g, cg)})
    return pd.DataFrame(daily), pd.DataFrame(by_ind)
