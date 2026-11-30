"""解析結果の画像: 骨格グラフ・セルグラフ・オーバーレイ・分岐点の曖昧候補。
"""

import cv2
import numpy as np

from .colors import COL, MASK_ALPHA, OV_COL


def put(img, text, org, scale=0.5, color=(255, 255, 255)):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_skeleton_graph(G, shape, s):
    H, W = shape
    img = np.full((H * s, W * s, 3), 25, np.uint8)
    for u, v, e in G.edges(data=True):
        c = COL["edge_v"] if e["vertical"] else COL["edge_h"]
        for y, x in e["coords"]:
            cv2.rectangle(img, (x * s, y * s), (x * s + s - 1, y * s + s - 1), c, -1)
    for n, d in G.nodes(data=True):
        key = d.get("jtype", d["kind"]) if d["kind"] == "junction" else d["kind"]
        cv2.circle(img, (int(d["x"] * s + s / 2), int(d["y"] * s + s / 2)),
                   max(3, s + 1), COL[key], -1, cv2.LINE_AA)
    return img


def draw_cell_graph(C, lab, skel01, s, area_ref):
    H, W = lab.shape
    lut = np.zeros((lab.max() + 1, 3), np.uint8)
    for n, d in C.nodes(data=True):
        if d["border"] or d["tiny"]:
            lut[n] = (55, 55, 55)
        else:
            v = np.clip(np.log(d["area"]) / np.log(area_ref), 0, 1)
            lut[n] = cv2.applyColorMap(np.uint8([[255 * v]]), cv2.COLORMAP_VIRIDIS)[0, 0]
    img = lut[lab]
    img[skel01 == 1] = (15, 15, 15)
    img = cv2.resize(img, (W * s, H * s), interpolation=cv2.INTER_NEAREST)
    skip = lambda d: d["tiny"] or d["border"]
    for u, v in C.edges():
        du, dv = C.nodes[u], C.nodes[v]
        if skip(du) or skip(dv):
            continue
        cv2.line(img, (int(du["x"] * s), int(du["y"] * s)), (int(dv["x"] * s), int(dv["y"] * s)),
                 (255, 255, 255), 1, cv2.LINE_AA)
    for n, d in C.nodes(data=True):
        if not skip(d):
            cv2.circle(img, (int(d["x"] * s), int(d["y"] * s)), max(2, s), (255, 255, 255), -1,
                       cv2.LINE_AA)
    return img


# オーバーレイに重ねられるもの
LAYERS = ["中央切り抜き", "マスク", "細線", "分岐点・端点"]


def make_overlay(center_bgr, mask, skel, G, layers):
    """選んだものを中央切り抜きの解像度で重ねる（中央切り抜きを選ばなければ黒地）。"""
    h, w = center_bgr.shape[:2]
    img = center_bgr.copy() if "中央切り抜き" in layers else np.zeros_like(center_bgr)
    up = lambda im: cv2.resize(im, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    if "マスク" in layers:
        raw = up(mask)
        tint = np.full_like(img, OV_COL["mask"])
        img[raw] = cv2.addWeighted(img, 1 - MASK_ALPHA, tint, MASK_ALPHA, 0)[raw]
    if "細線" in layers:
        img[up(skel)] = OV_COL["on"]
    if "分岐点・端点" in layers:
        sy, sx = h / skel.shape[0], w / skel.shape[1]
        r = max(3, int(round(1.5 * sx)))
        for _, d in G.nodes(data=True):
            key = d.get("jtype", d["kind"]) if d["kind"] == "junction" else d["kind"]
            cv2.circle(img, (int((d["x"] + 0.5) * sx), int((d["y"] + 0.5) * sy)), r, COL[key], -1,
                       cv2.LINE_AA)
    return img


def draw_ambiguity(skel01, G_lo, cand, s, summ):
    H, W = skel01.shape
    img = np.full((H * s, W * s, 3), 20, np.uint8)
    img[cv2.resize(skel01, (W * s, H * s), interpolation=cv2.INTER_NEAREST) > 0] = (90, 90, 90)
    for _, d in G_lo.nodes(data=True):
        if d["kind"] == "junction":
            col = (120, 120, 120) if d.get("jtype") == "pass" else (255, 255, 255)
            cv2.circle(img, (int((d["x"] + .5) * s), int((d["y"] + .5) * s)), max(2, s), col, -1, cv2.LINE_AA)
    for r in cand.itertuples():
        col = (60, 60, 255) if r.likely_artifact else (255, 220, 0)   # BGR 赤 / 水色
        pa = (int((r.x_a + .5) * s), int((r.y_a + .5) * s))
        pb = (int((r.x_b + .5) * s), int((r.y_b + .5) * s))
        cv2.line(img, pa, pb, col, max(2, s), cv2.LINE_AA)
        for q in (pa, pb):
            cv2.circle(img, q, 3 * s, col, 1, cv2.LINE_AA)
    put(img, f"eps {summ['amb_eps_lo']:g}->{summ['amb_eps_hi']:g}: J {summ['amb_n_clusters_lo']} -> "
             f"{summ['amb_n_clusters_hi']}  candidates={summ['amb_n_candidates']}", (8, 20))
    put(img, f"d/w<={summ['amb_dw_thr']:g} (artifact): {summ['amb_n_artifact']}  "
             f"baseline J={summ['amb_n_clusters_baseline']}", (8, 40))
    return img
