"""骨格グラフ・セルグラフからの指標と、その日本語表記（METRIC_LABELS）。
"""

import math
from collections import defaultdict

import networkx as nx
import numpy as np
from scipy.ndimage import convolve
from scipy.stats import chi2
from sklearn.cluster import DBSCAN

from .graph import merge_pass_nodes

KERNEL = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]])


def legacy_branch_count(skel, eps=5):
    """既存の分岐点数（比較用）。"""
    if skel.sum() == 0:
        return 0
    filtered = convolve(skel // 255, KERNEL, mode="constant", cval=0)
    pts = np.column_stack(np.where(filtered >= 13))
    if len(pts) == 0:
        return 0
    return len(set(DBSCAN(eps=eps, min_samples=1).fit(pts).labels_))


def edge_length_stats(G):
    """分岐点–分岐点を結ぶエッジ（=網目の区画の1辺）の長さの統計。
    端点・ROI境界につながるエッジは長さが途中で切れているので除外する。"""
    H = merge_pass_nodes(G)
    jj = [e["length"] for u, v, e in H.edges(data=True)
          if u != v and H.nodes[u]["kind"] == "junction" and H.nodes[v]["kind"] == "junction"]
    if not jj:
        return {"n_edges_jj": 0, "edge_len_mean": np.nan, "edge_len_median": np.nan}
    return {"n_edges_jj": len(jj), "edge_len_mean": float(np.mean(jj)),
            "edge_len_median": float(np.median(jj))}


def isolated_component_stats(G, min_len=15):
    """骨格グラフの連結成分のうち、分岐点を1つも含まないもの（=どこにもつながっていない線分）。
    ROI境界に達する成分は ROI 外の網目とつながっている可能性があるので別扱いにする。"""
    r = {"n_isolated": 0, "n_isolated_short": 0, "n_isolated_border": 0,
         "isolated_length": 0, "n_end_attached": 0}
    for comp in nx.connected_components(G):
        kinds = [G.nodes[n]["kind"] for n in comp]
        has_junction = any(G.nodes[n]["kind"] == "junction" and G.nodes[n].get("jtype") != "pass"
                           for n in comp)
        if has_junction:                               # 網目本体につながった成分
            r["n_end_attached"] += sum(k == "end" for k in kinds)
            continue
        if "border_end" in kinds:
            r["n_isolated_border"] += 1
            continue
        length = sum(e["length"] for _, _, e in G.subgraph(comp).edges(data=True))
        r["n_isolated"] += 1
        r["n_isolated_short"] += int(length < min_len)
        r["isolated_length"] += int(length)
    r["n_isolated"] += G.graph.get("isolated_rings", 0)   # 分岐のない閉曲線
    return r


def morans_i(values, pairs, n_perm=199, seed=0):
    """Moran's I（隣接重み=1）。values: {node: 値}, pairs: 隣接ノードの組。
    返り値: (I, 置換検定の片側p値[正の自己相関])。I>0 なら似た値のセルが隣り合う（塊になる）。"""
    nodes = list(values)
    idx = {n: i for i, n in enumerate(nodes)}
    ij = np.array([(idx[a], idx[b]) for a, b in pairs if a in idx and b in idx], int)
    n = len(nodes)
    if n < 10 or len(ij) == 0:
        return np.nan, np.nan
    x = np.array([values[k] for k in nodes], float)

    def stat(v):
        z = v - v.mean()
        den = (z ** 2).sum()
        if den == 0:
            return np.nan
        # 無向の組を両方向に数える（W = 2 * 組数）
        return (n / (2 * len(ij))) * (2 * (z[ij[:, 0]] * z[ij[:, 1]]).sum()) / den

    I = stat(x)
    rng = np.random.default_rng(seed)
    perm = np.array([stat(rng.permutation(x)) for _ in range(n_perm)])
    p = (1 + np.sum(perm >= I)) / (n_perm + 1)
    return float(I), float(p)


def cell_graph_stats(G, C, lab):
    """セルグラフ由来の指標。セルのノードに n_tips / n_neighbors 属性も付ける（JSON・GNN用）。"""
    H, W = lab.shape
    inner = {n for n, d in C.nodes(data=True) if not d["border"] and not d["tiny"]}
    for n in C.nodes:
        C.nodes[n]["n_tips"] = 0

    # (3) 亀裂の先端を含むセル: 先端画素の8近傍に最も多く現れるセルラベル
    #     （伸長途中の亀裂は区画を分けないので、先端の周りは通常1つのセル）
    for _, d in G.nodes(data=True):
        if d["kind"] != "end":
            continue
        y, x = int(round(d["y"])), int(round(d["x"]))
        win = lab[max(y - 1, 0):min(y + 2, H), max(x - 1, 0):min(x + 2, W)]
        win = win[win > 0]
        if win.size == 0:
            continue
        cell = int(np.bincount(win).argmax())
        if cell in C:
            C.nodes[cell]["n_tips"] += 1
    n_with_tip = sum(1 for n in inner if C.nodes[n]["n_tips"] > 0)

    # 隣接数（内部セルについて、極小セル以外の隣接セルを数える。ROI縁のセルも隣接として数える）
    degs = []
    for n in inner:
        k = sum(1 for m in C.neighbors(n) if not C.nodes[m]["tiny"])
        C.nodes[n]["n_neighbors"] = k
        degs.append(k)

    # (4) log(面積) の Moran's I（内部セルどうしの隣接のみ）
    vals = {n: math.log(C.nodes[n]["area"]) for n in inner}
    pairs = [(a, b) for a, b in C.edges() if a in inner and b in inner]
    I, p = morans_i(vals, pairs)

    return {
        "n_cells_with_tip": n_with_tip,
        "frac_cells_with_tip": n_with_tip / len(inner) if inner else np.nan,
        "cell_degree_mean": float(np.mean(degs)) if degs else np.nan,
        "moran_I_logarea": I,
        "moran_p": p,
    }


def cv(a):
    a = np.asarray(a, float)
    return float(a.std() / a.mean()) if len(a) > 1 and a.mean() > 0 else np.nan


def compute_metrics(G, C, skel01, grid=4):
    H, W = skel01.shape
    nodes = list(G.nodes(data=True))
    junc = [d for _, d in nodes if d["kind"] == "junction" and d.get("jtype") != "pass"]
    ends = [d for _, d in nodes if d["kind"] == "end"]
    bends = [d for _, d in nodes if d["kind"] == "border_end"]
    jt = defaultdict(int)
    for d in junc:
        jt[d["jtype"]] += 1
    nj = max(len(junc), 1)

    # 局所的な均一性: グリッドごとの分岐点数・網目長の変動係数
    gy, gx = np.linspace(0, H, grid + 1), np.linspace(0, W, grid + 1)
    jcount = np.zeros((grid, grid))
    for d in junc:
        jcount[min(int(np.searchsorted(gy, d["y"], "right")) - 1, grid - 1),
               min(int(np.searchsorted(gx, d["x"], "right")) - 1, grid - 1)] += 1
    slen = np.array([[skel01[int(gy[i]):int(gy[i + 1]), int(gx[j]):int(gx[j + 1])].sum()
                      for j in range(grid)] for i in range(grid)])

    # 線分の方向（長さ重み）と方向エントロピー
    edata = [e for _, _, e in G.edges(data=True)]
    v_len = sum(e["length"] for e in edata if e["vertical"])
    h_len = sum(e["length"] for e in edata if not e["vertical"])
    ang = np.array([math.degrees(e["orientation"]) % 180 for e in edata])
    w = np.array([e["length"] for e in edata], float)
    if len(ang):
        hist, _ = np.histogram(ang, bins=12, range=(0, 180), weights=w)
        p = hist / hist.sum() if hist.sum() > 0 else hist
        ent = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(12))
    else:
        ent = np.nan

    # セル（内部の閉じた区画のみ）
    inner = [d for _, d in C.nodes(data=True) if not d["border"] and not d["tiny"]]
    areas = [d["area"] for d in inner]
    jangles = [a for d in junc if "angles" in d for a in d["angles"]]

    # (1) 分岐点の格子変動係数 ÷ ランダム配置での期待値
    #     N 個の点を K 区画に一様ランダムに置くと各区画の個数は多項分布に従い、
    #     母分散(ddof=0)の期待値は N(1/K)(1-1/K)、平均は N/K なので CV の期待値 ≈ sqrt((K-1)/N)。
    K, N = grid * grid, len(junc)
    if N >= 2 * K:                                     # 1区画あたり平均2個未満は不安定なので出さない
        m_cell = N / K
        cv_exp = math.sqrt((K - 1) / N)
        disp = float(((jcount - m_cell) ** 2).sum() / m_cell)   # 分散指数（χ²統計量, 自由度K-1）
        grid_ratio = cv(jcount.ravel()) / cv_exp
        p_regular = float(chi2.cdf(disp, K - 1))      # 小さいほど「ランダムより揃っている」
        p_cluster = float(chi2.sf(disp, K - 1))       # 小さいほど「ランダムより偏っている」
    else:
        cv_exp = grid_ratio = p_regular = p_cluster = np.nan

    return {
        "n_junction": len(junc),
        "n_end_interior": len(ends),
        "n_end_border": len(bends),
        "tip_ratio": len(ends) / nj if junc else np.nan,
        "frac_T": jt["T"] / nj if junc else np.nan,
        "frac_Y": jt["Y"] / nj if junc else np.nan,
        "frac_X": jt["X"] / nj if junc else np.nan,
        "frac_other": jt["other"] / nj if junc else np.nan,
        "junction_max_angle_mean": (float(np.mean([d["max_angle"] for d in junc if "max_angle" in d]))
                                    if any("max_angle" in d for d in junc) else np.nan),
        "n_edges": G.number_of_edges(),
        "skeleton_length": int(skel01.sum()),
        "v_length": int(v_len), "h_length": int(h_len),
        "vh_ratio": v_len / h_len if h_len else np.nan,
        "orientation_entropy": ent,
        "grid_cv_junction": cv(jcount.ravel()),
        "grid_cv_length": cv(slen.ravel()),
        "grid_cv_junction_expected": cv_exp,
        "grid_cv_ratio": grid_ratio,
        "grid_p_regular": p_regular,
        "grid_p_cluster": p_cluster,
        "n_cells_interior": len(inner),
        "cell_area_mean": float(np.mean(areas)) if areas else np.nan,
        "cell_area_cv": cv(areas),
        "cell_aspect_mean": float(np.mean([d["aspect"] for d in inner])) if inner else np.nan,
        "frac_cells_vertical": (float(np.mean([d["vertical"] for d in inner]))
                                if inner else np.nan),
    }


METRIC_LABELS = {  # 列名: 時系列プロットでの日本語表記
    "n_junction": "分岐点数（グラフ化）",
    "legacy_branch_points": "分岐点数（既存手法）",
    "n_end_interior": "亀裂先端数",
    "n_end_border": "ROI境界で切れた端点数",
    "n_cells_interior": "閉じたセル数",
    "n_edges": "線分（エッジ）数",
    "tip_ratio": "亀裂先端数 / 分岐点数",
    "frac_T": "T字分岐の割合",
    "frac_Y": "Y字分岐の割合",
    "frac_X": "X字分岐（次数4以上）の割合",
    "frac_other": "その他の分岐の割合",
    "junction_max_angle_mean": "最大接合角の平均 [°]",
    "skeleton_length": "網目の総長 [px]",
    "v_length": "縦方向の線分長 [px]",
    "h_length": "横方向の線分長 [px]",
    "vh_ratio": "縦/横 線分長比",
    "orientation_entropy": "方向エントロピー",
    "grid_cv_junction": "分岐点数のグリッド間変動係数",
    "grid_cv_length": "網目長のグリッド間変動係数",
    "cell_area_mean": "平均セル面積 [px²]",
    "cell_area_cv": "セル面積の変動係数",
    "cell_aspect_mean": "セルの平均縦横比",
    "frac_cells_vertical": "縦長セルの割合",
    "grid_cv_ratio": "分岐点の格子変動係数 / ランダム配置の期待値",
    "edge_len_mean": "分岐点間エッジの平均長 [px]",
    "edge_len_median": "分岐点間エッジの中央値長 [px]",
    "n_isolated": "孤立した線分の数",
    "n_isolated_short": "短い孤立線分の数（ノイズ候補）",
    "tip_ratio_attached": "網目につながった先端数 / 分岐点数",
    "junctions_per_cell": "セルあたりの分岐点数",
    "cell_shape_factor": "区画の形の指標 A/ℓ²",
    "n_cells_with_tip": "亀裂の先端を含むセル数",
    "frac_cells_with_tip": "亀裂の先端を含むセルの割合",
    "cell_degree_mean": "セルの平均隣接数",
    "moran_I_logarea": "セル面積の空間自己相関（Moran's I）",
}
