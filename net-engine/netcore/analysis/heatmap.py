"""グリッドごとの分岐点数・網目密度・線幅の中央値（描画は netcore.viz.heatmap）。
"""

import numpy as np


def grid_stats(b, skel01, J, width, grid):
    """グリッドごとの分岐点数・網目密度・線幅の中央値。"""
    H, W = b.shape
    ys = np.linspace(0, H, grid + 1).astype(int)
    xs = np.linspace(0, W, grid + 1).astype(int)
    cnt = np.zeros((grid, grid), int)
    dens = np.zeros((grid, grid))
    wid = np.full((grid, grid), np.nan)
    for i in range(grid):
        for j in range(grid):
            y0, y1, x0, x1 = ys[i], ys[i + 1], xs[j], xs[j + 1]
            cnt[i, j] = int(((J[:, 0] >= y0) & (J[:, 0] < y1) & (J[:, 1] >= x0) & (J[:, 1] < x1)).sum())
            dens[i, j] = float((b[y0:y1, x0:x1] > 0).mean())
            sk = skel01[y0:y1, x0:x1] > 0
            if sk.any():
                wid[i, j] = float(np.median(width[y0:y1, x0:x1][sk]))
    return cnt, dens, wid, ys, xs
