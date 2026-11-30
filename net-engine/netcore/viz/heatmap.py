"""分岐点ヒートマップ（net_heatmap.py と同じ描画。グリッドごとの分岐点数、数値付き）。
"""

import cv2
import numpy as np
import pandas as pd

from ..analysis.heatmap import grid_stats


def green_lut():
    """ヒートマップ用のグリーン系カラーマップ（少ない = 淡い緑 → 多い = 濃い緑）。BGR の 256x1x3。"""
    anchors = [(0.0, (225, 245, 215)), (0.5, (110, 190, 110)), (1.0, (0, 85, 35))]   # (位置, RGB)
    x = np.linspace(0, 1, 256)
    rgb = np.stack([np.interp(x, [a for a, _ in anchors], [c[i] for _, c in anchors]) for i in range(3)], 1)
    return rgb[:, ::-1].round().astype(np.uint8).reshape(256, 1, 3)


HEAT_CMAP = green_lut()


def make_figure(base_bgr, skel01, J, thick_edges, cnt, ys, xs, scale, vmax, alpha,
                cmap=cv2.COLORMAP_INFERNO):
    """cmap: OpenCV のカラーマップ番号、または 256x1x3 (BGR, uint8) のルックアップテーブル。"""
    H, W = skel01.shape
    s = scale
    size = (W * s, H * s)
    base = cv2.resize(base_bgr, size, interpolation=cv2.INTER_AREA)

    # 中央: 太い線分（黄）・細線（白）・分岐点（赤）
    mid = base.copy()
    thick = np.zeros((H, W), np.uint8)
    for c in thick_edges:
        thick[c[:, 0], c[:, 1]] = 1
    thick = cv2.dilate(thick, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    tint = mid.copy()
    tint[cv2.resize(thick, size, interpolation=cv2.INTER_NEAREST) > 0] = (0, 220, 255)
    mid = cv2.addWeighted(mid, 0.6, tint, 0.4, 0)
    mid[cv2.resize(skel01, size, interpolation=cv2.INTER_NEAREST) > 0] = (255, 255, 255)
    for y, x in J:
        cv2.circle(mid, (int((x + 0.5) * s), int((y + 0.5) * s)), max(2, s + 1), (0, 0, 255), -1,
                   cv2.LINE_AA)

    # 右: ヒートマップ（vmax で色の上限を決める。None ならこの画像の最大値）
    top = vmax if vmax else max(int(cnt.max()), 1)
    level = np.zeros((H, W), np.uint8)
    g = cnt.shape[0]
    for i in range(g):
        for j in range(g):
            level[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = int(min(cnt[i, j] / top, 1) * 255)
    heat = cv2.applyColorMap(cv2.resize(level, size, interpolation=cv2.INTER_NEAREST),
                             cmap)
    heat = cv2.addWeighted(base, 1 - alpha, heat, alpha, 0)
    fs = 0.4 + 0.1 * s
    for i in range(g):
        for j in range(g):
            txt = str(cnt[i, j])
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
            cx = (xs[j] + xs[j + 1]) * s // 2 - tw // 2
            cy = (ys[i] + ys[i + 1]) * s // 2 + th // 2
            cv2.putText(heat, txt, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(heat, txt, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2,
                        cv2.LINE_AA)
    for k in range(1, g):   # グリッド線
        cv2.line(heat, (xs[k] * s, 0), (xs[k] * s, H * s), (255, 255, 255), 1)
        cv2.line(heat, (0, ys[k] * s), (W * s, ys[k] * s), (255, 255, 255), 1)

    sep = np.full((H * s, 8, 3), 255, np.uint8)
    return np.hstack([base, sep, mid, sep, heat]), top


def make_heatmap(center_bgr, binary, skel01, G, hp, scale, stem, header=True):
    """net_heatmap.py と同じ手順で、グリッドごとの分岐点数のヒートマップ（数値付き）を作る。
    分岐点 = 骨格グラフの分岐点のうち、ひげ除去後も分岐のもの（jtype が pass でないもの）。
    header=False なら上の見出し（ファイル名・分岐点数）を付けない（時系列版のフレーム用）。
    返り値: (ヒートマップ画像, グリッドごとの分岐点数・網目密度・線幅の中央値の表)"""
    J = np.array([(d["y"], d["x"]) for _, d in G.nodes(data=True)
                  if d["kind"] == "junction" and d.get("jtype") != "pass"], float).reshape(-1, 2)
    width = cv2.distanceTransform((binary > 0).astype(np.uint8), cv2.DIST_L2, 5) * 2
    cnt, dens, wid, ys, xs = grid_stats(binary, skel01, J, width, hp["grid"])
    fig, top = make_figure(center_bgr, skel01, J, [], cnt, ys, xs, scale,
                                   hp["vmax"] or None, hp["alpha"], HEAT_CMAP)
    heat = fig[:, -skel01.shape[1] * scale:]   # net_heatmap の3枚組の右端（ヒートマップ）だけ使う
    g = hp["grid"]
    grid_df = pd.DataFrame([{"row": i, "col": j, "junctions": int(cnt[i, j]),
                             "net_density": dens[i, j], "median_width": wid[i, j]}
                            for i in range(g) for j in range(g)])
    if not header:
        return heat, grid_df
    head = np.full((44, heat.shape[1], 3), 255, np.uint8)
    for k, txt in enumerate([stem, f"junctions={len(J)}  grid={g}x{g}  color max={top}"]):
        cv2.putText(head, txt, (6, 17 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1,
                    cv2.LINE_AA)
    return np.vstack([head, heat]), grid_df
