"""骨格グラフ（ノード = 分岐点・端点, エッジ = 網目の線分）とセルグラフ（ノード = 網目で閉じた区画,
エッジ = 区画の隣接）。
"""

import math
from collections import defaultdict

import networkx as nx
import numpy as np
from scipy.ndimage import binary_dilation, convolve
from skimage.measure import label, regionprops
from sklearn.cluster import DBSCAN

OFFSETS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# ---------------------------------------------------------------------------

# 骨格グラフ

# ---------------------------------------------------------------------------



def segment_is_vertical(orientation):
    """skimage の orientation は「行方向(縦)軸」と主軸のなす角。|θ|<π/4 なら縦長の線分。
    ※既存の calculate_orientation_metrics は |θ|>π/4 を v_comp としているが、
      これは実際には横方向。保存時に v/h を入れ替えているため最終CSVは正しい。"""
    return abs(orientation) < math.pi / 4


def build_skeleton_graph(skel01, eps=5, min_spur=6, border=4, angle_radius=8, t_angle=150):
    H, W = skel01.shape
    nbr = convolve(skel01, np.ones((3, 3), int), mode="constant", cval=0) - skel01
    nbr = nbr * skel01
    junc_px = (skel01 == 1) & (nbr >= 3)          # 既存の filtered>=13 と同条件
    end_px = (skel01 == 1) & (nbr == 1)

    G = nx.MultiGraph()
    node_map = np.zeros((H, W), np.int32)          # 分岐点クラスタ画素 → node id
    nid = 1

    # 分岐点: 連結画素をまとめ、さらにDBSCAN(eps)で近接クラスタを統合
    jl = label(junc_px, connectivity=2)
    regs = regionprops(jl)
    if regs:
        cents = np.array([r.centroid for r in regs])
        merged = DBSCAN(eps=eps, min_samples=1).fit(cents).labels_
        groups = defaultdict(list)
        for r, m in zip(regs, merged):
            groups[m].append(r)
        for rs in groups.values():
            coords = np.vstack([r.coords for r in rs])
            node_map[coords[:, 0], coords[:, 1]] = nid
            cy, cx = coords.mean(axis=0)
            G.add_node(nid, y=float(cy), x=float(cx), kind="junction")
            nid += 1

    # 線分: 骨格から分岐点画素を除いた連結成分
    seg = (skel01 == 1) & (node_map == 0)
    sl = label(seg, connectivity=2)
    n_loop_free = 0
    for r in regionprops(sl):
        coords = r.coords
        y0, x0, y1, x1 = r.bbox
        ys, xs = slice(max(y0 - 1, 0), min(y1 + 1, H)), slice(max(x0 - 1, 0), min(x1 + 1, W))
        sub = sl[ys, xs] == r.label
        touch = np.unique(node_map[ys, xs][binary_dilation(sub, np.ones((3, 3)))])
        ends = [n for n in touch if n != 0]
        for (py, px) in coords[end_px[coords[:, 0], coords[:, 1]]]:
            is_border = py < border or px < border or py >= H - border or px >= W - border
            G.add_node(nid, y=float(py), x=float(px),
                       kind="border_end" if is_border else "end")
            ends.append(nid)
            nid += 1
        attrs = dict(length=int(len(coords)),
                     vertical=bool(segment_is_vertical(r.orientation)),
                     orientation=float(r.orientation),
                     coords=coords)
        if len(ends) == 2:
            G.add_edge(ends[0], ends[1], **attrs)
        elif len(ends) == 1:
            G.add_edge(ends[0], ends[0], **attrs)   # 1つの分岐点に戻るループ
        elif len(ends) > 2:
            for e in ends[1:]:
                G.add_edge(ends[0], e, **attrs)
        else:
            n_loop_free += 1                        # 分岐のない閉曲線（孤立リング）

    # 短いひげの除去（内部端点につながる短い枝のみ。ROI境界で切れた線は残す）
    spurs = [(u, v, k) for u, v, k, d in G.edges(keys=True, data=True)
             if d["length"] < min_spur and u != v and
             ((G.nodes[u]["kind"] == "end" and G.degree(u) == 1) or
              (G.nodes[v]["kind"] == "end" and G.degree(v) == 1))]
    for u, v, k in spurs:
        tip = u if G.nodes[u]["kind"] == "end" else v
        G.remove_edge(u, v, k)
        G.remove_node(tip)

    # 分岐点の種類（T / Y / X）と接合角
    for n, d in G.nodes(data=True):
        deg = G.degree(n)
        d["degree"] = deg
        if d["kind"] != "junction":
            continue
        if deg <= 2:
            d["jtype"] = "pass"         # ひげ除去で次数2になった点など（分岐ではない）
            continue
        if deg >= 4:
            d["jtype"] = "X"
            continue
        dirs, has_loop = [], False
        for u, v, k, e in G.edges(n, keys=True, data=True):
            if u == v:
                has_loop = True
                break
            c = e["coords"]
            dist = np.hypot(c[:, 0] - d["y"], c[:, 1] - d["x"])
            near = c[dist <= angle_radius]
            if len(near) == 0:
                near = c[np.argsort(dist)[:5]]
            vy, vx = near.mean(axis=0) - (d["y"], d["x"])
            dirs.append(math.degrees(math.atan2(-vy, vx)) % 360)
        if has_loop or len(dirs) != 3:
            d["jtype"] = "other"
            continue
        a = sorted(dirs)
        angles = sorted([a[1] - a[0], a[2] - a[1], 360 - a[2] + a[0]])
        d["angles"] = angles
        d["max_angle"] = angles[2]
        # 最大角が180°に近ければT字（既存亀裂に突き当たって止まった）、そうでなければY字寄り
        d["jtype"] = "T" if angles[2] >= t_angle else "Y"
    G.graph["isolated_rings"] = n_loop_free
    return G

# ---------------------------------------------------------------------------

# セルグラフ

# ---------------------------------------------------------------------------



def build_cell_graph(skel01, min_cell_area=20, min_shared=3):
    """骨格の補集合を4連結でラベリング。亀裂が既存の網目に到達して初めて区画が分かれる
    （伸長途中の亀裂は区画を分けない）＝エッジ→ノードの形成順序と整合。
    隣接は「細線の画素の8近傍に両方のセルが現れる画素数（≒共有する境界の長さ）」が
    min_shared 以上の組だけにする。交差点で点だけ接する対角のセルを隣接に数えないため。"""
    H, W = skel01.shape
    lab = label(skel01 == 0, connectivity=1)
    C = nx.Graph()
    for r in regionprops(lab):
        y0, x0, y1, x1 = r.bbox
        C.add_node(int(r.label), y=float(r.centroid[0]), x=float(r.centroid[1]),
                   area=int(r.area),
                   border=bool(y0 == 0 or x0 == 0 or y1 == H or x1 == W),
                   tiny=bool(r.area < min_cell_area),
                   vertical=bool(segment_is_vertical(r.orientation)),
                   eccentricity=float(r.eccentricity),
                   aspect=float(r.major_axis_length / max(r.minor_axis_length, 1.0)))
    pad = np.pad(lab, 1)
    ys, xs = np.where(skel01 == 1)
    neigh = np.stack([pad[ys + 1 + dy, xs + 1 + dx] for dy, dx in OFFSETS8], axis=1)
    shared = defaultdict(int)
    for row in neigh:
        u = np.unique(row[row > 0])
        for i in range(len(u)):
            for j in range(i + 1, len(u)):
                shared[(int(u[i]), int(u[j]))] += 1
    C.add_edges_from((a, b, {"shared": n}) for (a, b), n in shared.items() if n >= min_shared)
    return C, lab

# ---------------------------------------------------------------------------

# 追加指標用のグラフ処理

# ---------------------------------------------------------------------------



def merge_pass_nodes(G):
    """ひげ除去で次数2になった分岐点(pass)を消し、その両側の2本のエッジを1本につなぐ。
    つながないと、1本の網目が途中で2本に数えられ、エッジ長が短く出る。"""
    H = nx.MultiGraph(G)
    for n in [n for n, d in H.nodes(data=True) if d.get("jtype") == "pass"]:
        es = list(H.edges(n, keys=True, data=True))
        if len(es) != 2 or any(v == n for _, v, _, _ in es):
            continue                                   # 自己ループを含む場合はそのまま
        (_, a, _, e1), (_, b, _, e2) = es
        longer = e1 if e1["length"] >= e2["length"] else e2
        H.remove_node(n)
        H.add_edge(a, b, length=e1["length"] + e2["length"],
                   vertical=longer["vertical"], orientation=longer["orientation"],
                   coords=np.vstack([e1["coords"], e2["coords"]]))
    return H
