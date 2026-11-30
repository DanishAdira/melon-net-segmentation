"""時系列の動画のフレームに並べるパネル（左 = 元画像、中央 = オーバーレイ、右 = 解析結果）の種類と、
右側の解析結果の描画。
"""

import cv2
import numpy as np

from .draw import draw_ambiguity, draw_cell_graph, draw_skeleton_graph, put
from .heatmap import make_heatmap

ORIG_PANELS = ["元画像（全体）", "果実領域", "中央切り抜き"]
RIGHT_PANELS = {"骨格グラフ": "skeleton graph", "セルグラフ": "cell graph",
                "分岐点ヒートマップ": "junction heatmap", "曖昧な分岐点集合": "junction ambiguity",
                "マスク": "mask", "細線化": "skeleton"}


def right_panel(kind, res, binary, skel, skel01, G, C, lab, m, G_lo, cand, summ, s, hp, stem):
    """フレーム右側の解析結果。描画は 1枚版（net_app_gradio.py）の出力画像と同じ関数を使う。"""
    if kind == "骨格グラフ":
        img = draw_skeleton_graph(G, skel01.shape, s)
        if m["n_junction"]:
            put(img, f"T {m['frac_T']:.2f} / Y {m['frac_Y']:.2f} / X {m['frac_X']:.2f}", (8, 20))
        return img
    if kind == "セルグラフ":
        # 色のスケール（面積の上限）はフレームごとの 99 パーセンタイル（1枚版と同じ）
        areas = [d["area"] for _, d in C.nodes(data=True) if not d["border"] and not d["tiny"]]
        img = draw_cell_graph(C, lab, skel01, s, max(np.percentile(areas, 99), 2) if areas else 2)
        put(img, f"cells={m['n_cells_interior']}", (8, 20))
        return img
    if kind == "分岐点ヒートマップ":
        return make_heatmap(res["center_bgr"], binary, skel01, G, hp, s, stem, header=False)[0]
    if kind == "曖昧な分岐点集合":
        return draw_ambiguity(skel01, G_lo, cand, s, summ)
    if kind == "マスク":
        return cv2.cvtColor(res["mask"], cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(skel, cv2.COLOR_GRAY2BGR)   # 細線化
