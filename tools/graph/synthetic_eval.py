"""正解分岐点が既知の合成網目（右下だけ密な「密度ムラ」あり）で、旧/新の分岐点算出を比較する。

合成網目: ボロノイ図の辺を太さ t で描画（右下 1/4 だけ母点を増やして密にする）。
正解分岐点: 画像内のボロノイ頂点（3本の辺が集まる点）。
U-Net出力らしさを出すため、描画後に軽くぼかして再二値化し、交点を丸める。
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi
from scipy.optimize import linear_sum_assignment

# 二値化・細線化・グラフ化は netcore（gradio アプリと共通）
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "net-engine"))
from netcore.analysis.binarize import binarize_image, thin_image  # noqa: E402
from netcore.analysis.graph import build_skeleton_graph  # noqa: E402

S = 256


def make_mesh(n_sparse, n_dense, thick, seed):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-40, S + 40, (n_sparse, 2))
    dense = rng.uniform(S * 0.5, S, (n_dense, 2))            # 右下 1/4 を密に
    pts = np.vstack([pts, dense])
    vor = Voronoi(pts)
    img = np.zeros((S, S), np.uint8)
    deg = np.zeros(len(vor.vertices), int)
    for (a, b) in vor.ridge_vertices:
        if a < 0 or b < 0:
            continue
        p, q = vor.vertices[a], vor.vertices[b]
        cv2.line(img, tuple(np.round(p * 16).astype(int)), tuple(np.round(q * 16).astype(int)),
                 255, thick, cv2.LINE_8, shift=4)
        deg[a] += 1
        deg[b] += 1
    img = (cv2.GaussianBlur(img, (0, 0), 1.0) > 100).astype(np.uint8) * 255
    v = vor.vertices
    inside = (v[:, 0] >= 4) & (v[:, 0] < S - 4) & (v[:, 1] >= 4) & (v[:, 1] < S - 4) & (deg >= 3)
    gt = v[inside][:, ::-1]                                   # (y, x)
    return img, gt


def match(pred, gt, r):
    if len(pred) == 0 or len(gt) == 0:
        return 0
    d = np.hypot(pred[:, None, 0] - gt[None, :, 0], pred[:, None, 1] - gt[None, :, 1])
    i, j = linear_sum_assignment(d)
    return int((d[i, j] <= r).sum())


METHODS = {
    "legacy (blur9, eps5)": dict(blur=9, eps=5),
    "blur0, eps5": dict(blur=0, eps=5, min_obj=10, min_hole=4),
    "blur0, eps3 (推奨)": dict(blur=0, eps=3, min_obj=10, min_hole=4),
}


def run(img, blur, eps, min_obj=0, min_hole=0):
    b = binarize_image(img, 100, blur=blur, min_obj=min_obj, min_hole=min_hole)
    skel01 = (thin_image(b) > 0).astype(np.uint8)
    G = build_skeleton_graph(skel01, eps=eps)
    pts = np.array([(d["y"], d["x"]) for _, d in G.nodes(data=True)
                    if d["kind"] == "junction" and d.get("jtype") != "pass"]).reshape(-1, 2)
    return pts, b, skel01


def grid_cv_of(pts, grid=4):
    g = np.zeros((grid, grid))
    for y, x in pts:
        g[min(int(y / S * grid), grid - 1), min(int(x / S * grid), grid - 1)] += 1
    return g.std() / g.mean()


def main():
    rows = []
    configs = [("一様", 70, 0), ("右下 3倍密", 70, 55), ("右下 6倍密", 70, 120)]
    dense = lambda p: (p[:, 0] >= S / 2) & (p[:, 1] >= S / 2)
    for name, ns, nd in configs:
        for thick in (2, 3, 4):
            for seed in range(5):
                img, gt = make_mesh(ns, nd, thick, seed)
                for mode, kw in METHODS.items():
                    pts, b, skel = run(img, **kw)
                    tp = match(pts, gt, r=4)
                    tpd = match(pts[dense(pts)], gt[dense(gt)], r=4)
                    rows.append(dict(config=name, thick=thick, seed=seed, method=mode,
                                     gt=len(gt), pred=len(pts),
                                     precision=tp / max(len(pts), 1), recall=tp / len(gt),
                                     recall_dense=tpd / max(dense(gt).sum(), 1),
                                     gridcv_gt=grid_cv_of(gt),
                                     gridcv_pred=grid_cv_of(pts) if len(pts) else np.nan))
                    if seed == 0 and thick == 3 and name == "右下 6倍密":
                        vis = cv2.cvtColor((b // 3).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                        vis[skel > 0] = (255, 255, 255)
                        vis = cv2.resize(vis, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                        for y, x in gt:
                            cv2.circle(vis, (int(x * 3 + 1), int(y * 3 + 1)), 6, (0, 200, 0), 1)
                        for y, x in pts:
                            cv2.circle(vis, (int(x * 3 + 1), int(y * 3 + 1)), 3, (0, 0, 255), -1)
                        tag = mode.split(" (")[0]
                        cv2.putText(vis, f"{tag}: detected {len(pts)} / true {len(gt)}", (8, 26),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                        cv2.imwrite(f"synth_{tag.replace(', ', '_')}.png", vis)
    df = pd.DataFrame(rows)
    df.to_csv("synthetic_eval.csv", index=False)
    pd.set_option("display.width", 220)
    agg = (df.groupby(["config", "method"], sort=False)
           [["gt", "pred", "precision", "recall", "recall_dense", "gridcv_gt", "gridcv_pred"]]
           .mean().round(2))
    print(agg.to_string())


if __name__ == "__main__":
    main()
