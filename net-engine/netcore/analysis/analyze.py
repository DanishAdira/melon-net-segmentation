"""マスク → 二値化 → 細線化 → 骨格グラフ・セルグラフ → 指標、の一連の処理（net_graph_viz.py の main と同じ手順）。
  analyze         : マスク全体を解析する（1枚版・従来の時系列版）
  analyze_visible : 見えている範囲（追跡版で画像の外に出た部分を除いた範囲）だけを解析する
"""

import cv2
import numpy as np

from .binarize import binarize_image, thin_image
from .graph import build_cell_graph, build_skeleton_graph
from .metrics import (cell_graph_stats, compute_metrics, edge_length_stats, isolated_component_stats,
                      legacy_branch_count)

BORDER_PX = 4                # build_skeleton_graph の border と同じ（欠損との境界の端点の判定）


def analyze(mask, p):
    """net_graph_viz.py の main と同じ手順で細線化・グラフ化・指標計算を行う。"""
    binary = binarize_image(mask, p["threshold"], blur=p["blur"], low=p["low_threshold"],
                            min_obj=p["min_obj"], min_hole=p["min_hole"])
    skel = thin_image(binary)
    skel01 = (skel > 0).astype(np.uint8)
    G = build_skeleton_graph(skel01, eps=p["eps"], min_spur=p["min_spur"], t_angle=p["t_angle"])
    C, lab = build_cell_graph(skel01, p["min_cell_area"], p["min_shared_boundary"])
    m = compute_metrics(G, C, skel01, p["grid"])
    m.update(edge_length_stats(G))
    iso = isolated_component_stats(G, p["min_isolated_len"])
    m.update(iso)
    m["tip_ratio_attached"] = iso["n_end_attached"] / m["n_junction"] if m["n_junction"] else np.nan
    m.update(cell_graph_stats(G, C, lab))
    m["junctions_per_cell"] = (m["n_junction"] / m["n_cells_interior"]
                               if m["n_cells_interior"] >= p["min_cells"] else np.nan)
    m["cell_shape_factor"] = (m["cell_area_mean"] / m["edge_len_mean"] ** 2
                              if m["n_cells_interior"] >= p["min_cells"] and m["edge_len_mean"] > 0
                              else np.nan)
    m["legacy_branch_points"] = legacy_branch_count(skel, p["eps"])
    return binary, skel, skel01, G, C, lab, m


def analyze_visible(mask, valid, p):
    """analyze と同じ手順。見えていない領域を除き、欠損との境界で切れた端点は ROI 境界の
    端点、欠損に接するセルは縁のセルとして扱う。"""
    binary = binarize_image(mask, p["threshold"], blur=p["blur"], low=p["low_threshold"],
                            min_obj=p["min_obj"], min_hole=p["min_hole"])
    binary[valid == 0] = 0
    skel = thin_image(binary)
    skel01 = (skel > 0).astype(np.uint8)
    G = build_skeleton_graph(skel01, eps=p["eps"], min_spur=p["min_spur"], t_angle=p["t_angle"])
    C, lab = build_cell_graph(skel01, p["min_cell_area"], p["min_shared_boundary"])
    if valid.min() == 0:
        dist = cv2.distanceTransform(valid, cv2.DIST_L2, 3)
        H, W = valid.shape
        for _, d in G.nodes(data=True):
            if d["kind"] == "end" and dist[min(int(round(d["y"])), H - 1), min(int(round(d["x"])), W - 1)] < BORDER_PX:
                d["kind"] = "border_end"
        for l in np.unique(lab[valid == 0]):
            if l and C.has_node(int(l)):
                C.nodes[int(l)]["border"] = True
    m = compute_metrics(G, C, skel01, p["grid"])
    m.update(edge_length_stats(G))
    iso = isolated_component_stats(G, p["min_isolated_len"])
    m.update(iso)
    m["tip_ratio_attached"] = iso["n_end_attached"] / m["n_junction"] if m["n_junction"] else np.nan
    m.update(cell_graph_stats(G, C, lab))
    m["junctions_per_cell"] = (m["n_junction"] / m["n_cells_interior"]
                               if m["n_cells_interior"] >= p["min_cells"] else np.nan)
    m["cell_shape_factor"] = (m["cell_area_mean"] / m["edge_len_mean"] ** 2
                              if m["n_cells_interior"] >= p["min_cells"] and m["edge_len_mean"] > 0
                              else np.nan)
    m["legacy_branch_points"] = legacy_branch_count(skel, p["eps"])
    return binary, skel, skel01, G, C, lab, m
