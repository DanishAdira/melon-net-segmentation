"""指標の推移と、果実の追跡（中心・半径・見えている割合）のグラフ（matplotlib）。
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
try:
    import japanize_matplotlib  # noqa: F401,E402  グラフの日本語表示用
except ImportError:
    pass
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..analysis.ambiguity import AMB_LABELS  # noqa: E402
from ..analysis.metrics import METRIC_LABELS  # noqa: E402

# グラフ・表で選べる指標の既定の表記（追跡版は labels= で追加の表記を渡す）
LABELS = {**METRIC_LABELS, **AMB_LABELS}   # グラフ・表で選べる指標


def draw_timeseries(df, cols, use_dap, group, figsize, dpi=100, compact=False, labels=None):
    """指標ごとに縦に並べた推移グラフを描く。返り値: (fig, axes, 横軸の数値, 描いた指標) または None。
    compact: 小さく描く用（凡例は先頭の軸だけ、日付ラベルを回転しない）。
    labels : 指標の表記（既定は LABELS）"""
    labels = labels or LABELS
    cols = [c for c in cols if c in df and df[c].notna().any()]
    if not cols:
        return None
    if use_dap:
        x = df["days_after_pollination"].to_numpy(float)
    else:
        x = mdates.date2num(pd.to_datetime(df["time"], format="%Y%m%d-%H%M%S").dt.to_pydatetime())
    fig, axes = plt.subplots(len(cols), 1, figsize=figsize, dpi=dpi, sharex=True, squeeze=False)
    axes = list(axes[:, 0])
    groups = sorted(df["target_clock"].unique()) if group else [None]
    for k, (ax, c) in enumerate(zip(axes, cols)):
        for g in groups:
            sel = slice(None) if g is None else (df["target_clock"] == g).to_numpy()
            ax.plot(x[sel], df[c].to_numpy(float)[sel], marker="o", ms=3,
                    label=None if g is None else g)
        ax.set_ylabel(labels.get(c, c), fontsize=8 if compact else 9)
        ax.grid(alpha=.3)
        if compact:
            ax.tick_params(labelsize=8)
        if group and (k == 0 or not compact):
            ax.legend(fontsize=8, title="目標時刻", title_fontsize=8,
                      loc="upper left" if compact else "best")
    if not use_dap:
        axes[-1].xaxis_date()
        if compact:
            axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        else:
            fig.autofmt_xdate()
    axes[-1].set_xlabel("交配後日数" if use_dap else "撮影日時", fontsize=8 if compact else 10)
    fig.tight_layout()
    return fig, axes, x, cols


def plot_timeseries(df, cols, use_dap, group, path, labels=None):
    drawn = draw_timeseries(df, cols, use_dap, group, figsize=(9, 2.6 * len(cols or [1])), labels=labels)
    if drawn is None:
        return None
    fig = drawn[0]
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


def plot_tracking(tdf, changes, path):
    """中心・半径（共通の座標系）の観測と平滑化、見えている割合の推移。"""
    x = pd.to_datetime(tdf["time"], format="%Y%m%d-%H%M%S")
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True, layout="constrained")
    for ax, k, lab in zip(axes, ("cx", "cy", "r"), ("中心 x [px]", "中心 y [px]", "半径 [px]")):
        sc = ax.scatter(x, tdf[f"obs_common_{k}"], c=tdf["fit_arc_frac"], cmap="viridis", vmin=0, vmax=1,
                        s=14, label="観測（色 = 見えている弧の割合）")
        ax.plot(x, tdf[f"track_{k}"], color="tab:red", lw=1.5, label="平滑化")
        if k == "r":
            ax.plot(x, tdf["track_r_before_monotone"], color="tab:orange", lw=1, ls="--",
                    label="単調回帰の前")
        ax.set_ylabel(lab)
        ax.grid(alpha=.3)
    out = tdf["outlier"].fillna(False).astype(bool)
    if out.any():   # 外れ値はフレームの座標系の値しかないので、印だけ付ける
        for ax in axes[:3]:
            ax.scatter(x[out], ax.get_ylim()[0] * np.ones(out.sum()), marker="x", color="k", s=20,
                       label="外れ値（除外）")
    axes[0].legend(fontsize=8, loc="best")
    axes[2].legend(fontsize=8, loc="best")
    fig.colorbar(sc, ax=list(axes[:3]), shrink=0.6, label="見えている弧の割合")
    axes[3].plot(x, tdf["visible_frac"], marker="o", ms=3, label="中央の切り抜きの見えている割合")
    axes[3].plot(x, tdf["fit_arc_frac"], marker=".", ms=3, alpha=.6, label="見えている弧の割合")
    axes[3].set_ylim(0, 1.05)
    axes[3].legend(fontsize=8)
    axes[3].grid(alpha=.3)
    for _, c in changes.iterrows():
        for ax in axes:
            ax.axvline(pd.to_datetime(c["time"], format="%Y%m%d-%H%M%S"), color="gray", ls=":")
    for lab in axes[3].get_xticklabels():
        lab.set(rotation=30, ha="right")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)
