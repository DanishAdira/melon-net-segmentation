"""
net_app_gradio.py の時系列版。ディレクトリ内の画像から指定時刻のものを選んで一括処理し、
指標の推移を CSV に、「元画像・オーバーレイ・解析結果」を並べたフレームを動画にまとめる。

入力: 元画像の入ったディレクトリ（アプリを動かしているマシン上のパス）
      ファイル名の撮影日時（YYYYMMDD-HHMM[SS]。例: 22-27_01_HDR_20260218-1000.jpg）で対象を選ぶ。
対象の選び方:
  指定時刻（毎日）: 「12:00」「9:00, 13:00, 17:00」のように時刻を指定し、毎日その時刻の画像を使う
  一定間隔        : 開始〜終了の時間帯を一定間隔（例: 60 分 = 毎時）で区切った時刻の画像を使う
  どちらも、目標時刻に最も近い画像を「許容幅」（± 分）の中から1枚選ぶ。なければその時刻は欠損。
  ファイル名のパターン（例: *.jpg、22-27_01_*.jpg）と期間（開始日・終了日）でも絞り込める。
  「対象ファイルを確認」で、処理せずに選ばれるファイルの一覧だけを見られる。
出力（保存先/実行名/ 以下。保存先が空なら zip のダウンロードのみ）:
  metrics_timeseries.csv  時点ごとの指標（net_app_gradio.py の _metrics.csv と同じ列 + 時刻の列）
  selection.csv           目標時刻ごとに選んだファイル・ずれ（分）・スキップした理由
  timeseries.png          選んだ指標の推移のグラフ
  frames/*.png            「元画像 | オーバーレイ | 解析結果」を横に並べたフレーム。右側の解析結果は
                          骨格グラフ / セルグラフ / 分岐点ヒートマップ / 曖昧な分岐点集合 / マスク / 細線化
                          から選ぶ（描画は net_app_gradio.py の出力画像と同じ）
  timeseries.mp4          フレームをつないだ動画（ffmpeg があれば H.264、なければ OpenCV の mp4v）
  元画像のパネルは「元画像（全体）」「果実領域」「中央切り抜き」から選べる。全体のときは
  YOLO の BBox（黄）と中央切り抜きの範囲（水色）を描ける。
分岐点の曖昧さ評価（net_app_gradio.py と同じ関数。詳細はそちらの説明を参照）:
  metrics_timeseries.csv               時点ごとの集計（amb_ で始まる列）と個体ID・起点からの日数
  junction_candidates.csv              全時点の曖昧候補（候補ごとの d・d/w・次数・枝の向きなど）
  junction_ambiguity_daily.csv         個体 x 日ごとの集計（候補の割合の時期による推移）
  junction_ambiguity_by_individual.csv 個体ごとの集計（個体差）
  candidate_rate = 曖昧候補の数 / eps_lo での分岐点数（eps_lo → eps_hi で分岐点数が減る割合と同じ）
  保存先を指定すると、1枚版と同じ累積 CSV（保存先の直下の junction_ambiguity_summary.csv /
  junction_ambiguity_candidates.csv）にも追記する。複数の個体・実行をまとめて集計するときに使う。

処理（切り抜き・マスク・細線化・グラフ化）は net_app_gradio.py と同じ関数・既定値を使う。
U-Net の推論結果は切り抜き・マスクの設定が同じ間、画像ごとにキャッシュするので、後処理や
表示の設定だけを変えて再実行すると推論は省略される。

使い方:
  python net-engine/app/net_timeseries_app_gradio.py --model_path net-engine/models/best_model.pth
  # ブラウザで http://localhost:7860 を開く

注意: ディレクトリ入力欄では、アプリを動かしているマシン上の任意の画像を読み込める。
      --host 0.0.0.0 や --share で外部に公開すると、そのマシンの画像を外から読めてしまう。
"""

import argparse
import bisect
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import cv2
import gradio as gr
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
from PIL import Image  # noqa: E402

# 1枚ずつ処理する版（同じディレクトリ）の関数を使う。tools/graph などへのパスもそちらで追加される
sys.path.insert(0, str(Path(__file__).resolve().parent))
import net_app_gradio as single  # noqa: E402
from net_app_gradio import (AMB_CANDIDATES_CSV, AMB_LABELS, AMB_SUMMARY_CSV, LAYERS,  # noqa: E402
                            ambiguity_params, analyze, append_csv, draw_ambiguity, evaluate_ambiguity,
                            make_heatmap, make_overlay, parse_origin)
from make_center_crops import YOLO_PATH, center_crop, crop_bbox, detect_bbox  # noqa: E402
from make_ct_mask_skeleton_prob import predict_mask_prob  # noqa: E402
from net_graph_viz import (METRIC_LABELS, draw_cell_graph, draw_skeleton_graph,  # noqa: E402
                           parse_time, put)
from augmentations import get_augmentation_validation  # noqa: E402

MODES = ["指定時刻（毎日）", "一定間隔"]
ORIG_PANELS = ["元画像（全体）", "果実領域", "中央切り抜き"]
# フレーム右側のパネル: UI の表記 → フレームに書くラベル（OpenCV は日本語を描けないので英語）
RIGHT_PANELS = {"骨格グラフ": "skeleton graph", "セルグラフ": "cell graph",
                "分岐点ヒートマップ": "junction heatmap", "曖昧な分岐点集合": "junction ambiguity",
                "マスク": "mask", "細線化": "skeleton"}
DEFAULT_PLOT = ["n_junction", "skeleton_length", "n_cells_interior"]
BOX_COL = (0, 220, 255)      # BGR 黄: YOLO の BBox
CENTER_COL = (255, 200, 0)   # BGR 水色: 中央切り抜きの範囲
LABELS = {**METRIC_LABELS, **AMB_LABELS}   # グラフ・表で選べる指標
HEADER_H = 52
GAP = 4

_INFER = {"key": None, "items": {}}   # 推論設定 → {パス: 推論結果}


class SkipFrame(Exception):
    """その時点を処理できなかった（理由を selection.csv に残して次へ進む）。"""


# ---------------------------------------------------------------------------
# 対象ファイルの選択
# ---------------------------------------------------------------------------
def parse_clock(s):
    """'12:00' / '9:30' / '1200' / '9' を (時, 分) にする。"""
    s = s.strip()
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", s) or re.fullmatch(r"(\d{1,2})(\d{2})", s)
    h, mi = (int(m.group(1)), int(m.group(2))) if m else (int(s), 0) if s.isdigit() else (-1, -1)
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        raise gr.Error(f"時刻を読めません: '{s}'（例: 12:00）")
    return h, mi


def parse_date(s, label):
    s = str(s or "").strip()
    if not s:
        return None
    try:
        return datetime.strptime(s.replace("-", "").replace("/", ""), "%Y%m%d")
    except ValueError:
        raise gr.Error(f"{label}を読めません: '{s}'（例: 20260218）")


def list_candidates(src_dir, pattern, recursive):
    """ディレクトリ内でパターンに合い、ファイル名から撮影日時を読める画像を [(日時, パス)] で返す。"""
    d = Path(str(src_dir or "").strip()).expanduser()
    if not str(src_dir or "").strip() or not d.is_dir():
        raise gr.Error(f"ディレクトリが見つかりません: {d}")
    pattern = str(pattern or "").strip() or "*"
    files = [p for p in (d.rglob(pattern) if recursive else d.glob(pattern)) if p.is_file()]
    items = sorted((t, p) for p in files if (t := parse_time(p.stem)) is not None)
    return items, len(files) - len(items)


def make_targets(items, mode, times_text, interval, range_start, range_end, start_date, end_date):
    """撮影日がある日ごとに、目標時刻を作る。"""
    if mode == MODES[0]:
        clocks = [parse_clock(c) for c in re.split(r"[,、\s]+", str(times_text or "")) if c]
        if not clocks:
            raise gr.Error("時刻を1つ以上入力してください（例: 12:00 または 9:00, 13:00）")
    else:
        if not interval or interval < 1:
            raise gr.Error("間隔は 1 分以上にしてください")
        (h0, m0), (h1, m1) = parse_clock(range_start), parse_clock(range_end)
        clocks = [divmod(x, 60) for x in range(h0 * 60 + m0, h1 * 60 + m1 + 1, int(interval))]
        if not clocks:
            raise gr.Error("時間帯の終了は開始より後にしてください")
    clocks = sorted(set(clocks))
    days = sorted({t.date() for t, _ in items})
    if start_date:
        days = [d for d in days if d >= start_date.date()]
    if end_date:
        days = [d for d in days if d <= end_date.date()]
    return [datetime.combine(d, dtime(h, m)) for d in days for h, m in clocks]


def select_files(items, targets, window):
    """目標時刻ごとに、± window 分以内で最も近い画像を選ぶ。返り値: 目標時刻ごとの dict のリスト。"""
    times = [t for t, _ in items]
    used, rows = set(), []
    for tg in targets:
        i = bisect.bisect_left(times, tg)
        cands = [j for j in (i - 1, i) if 0 <= j < len(items)]
        row = {"target_time": tg, "time": None, "file": None, "offset_min": np.nan, "status": ""}
        if not cands:
            row["status"] = "画像なし"
            rows.append(row)
            continue
        j = min(cands, key=lambda k: (abs((times[k] - tg).total_seconds()), times[k]))
        diff = (times[j] - tg).total_seconds() / 60
        if abs(diff) > window:
            row["status"] = f"± {window:g} 分以内に画像なし"
        elif j in used:
            row["status"] = "別の目標時刻で選んだ画像と同じ（間隔が撮影間隔より短い）"
        else:
            used.add(j)
            row.update(time=times[j], file=items[j][1], offset_min=round(diff, 1), status="対象")
        rows.append(row)
    return rows


def selection_table(rows):
    return pd.DataFrame([{
        "目標時刻": f"{r['target_time']:%Y-%m-%d %H:%M}",
        "撮影日時": f"{r['time']:%Y-%m-%d %H:%M:%S}" if r["time"] else "",
        "ずれ [分]": r["offset_min"],
        "ファイル": r["file"].name if r["file"] else "",
        "状態": r["status"],
    } for r in rows], columns=["目標時刻", "撮影日時", "ずれ [分]", "ファイル", "状態"])


def gather(src_dir, pattern, recursive, mode, times_text, interval, range_start, range_end, window,
           start_date, end_date):
    items, n_bad = list_candidates(src_dir, pattern, recursive)
    if not items:
        raise gr.Error(f"パターン '{pattern}' に合い、ファイル名から撮影日時を読める画像がありません")
    targets = make_targets(items, mode, times_text, float(interval or 0), range_start, range_end,
                           parse_date(start_date, "開始日"), parse_date(end_date, "終了日"))
    if not targets:
        raise gr.Error("指定した期間に画像がありません")
    rows = select_files(items, targets, float(window or 0))
    n_ok = sum(r["status"] == "対象" for r in rows)
    msg = (f"候補 {len(items)} 枚（撮影日時を読めないファイル {n_bad} 枚は除外）、"
           f"目標時刻 {len(targets)} 点のうち **{n_ok} 点** が対象")
    return rows, msg


def preview_selection(*args):
    rows, msg = gather(*args)
    return msg, selection_table(rows)


# ---------------------------------------------------------------------------
# 1時点の処理
# ---------------------------------------------------------------------------
def infer_one(path, s):
    """推論設定 s で、中央切り抜き（BGR）・マスク・BBox・中央切り抜きの範囲（元画像の画素座標）を返す。
    推論設定が変わるまで、画像ごとの結果をキャッシュする（元画像そのものは保持しない）。"""
    key = tuple(sorted(s.items()))
    if _INFER["key"] != key:
        _INFER.update(key=key, items={})
    if path in _INFER["items"]:
        return _INFER["items"][path]
    m = single.get_models()
    image = np.array(Image.open(path).convert("RGB"))
    h, w = image.shape[:2]
    if s["use_yolo"]:
        xyxyn = detect_bbox(m["yolo"], path, s["conf"])
        if xyxyn is None:
            raise SkipFrame("果実を検出できない")
        fruit = crop_bbox(image, xyxyn)
        if fruit.size == 0:
            raise SkipFrame("検出した BBox が空")
        box = (int(xyxyn[0] * w), int(xyxyn[1] * h), int(xyxyn[2] * w), int(xyxyn[3] * h))
    else:
        fruit, box = image, (0, 0, w, h)
    fh, fw = fruit.shape[:2]
    r = s["crop_ratio"]
    mg = (1 - r) / 2 if r < 1 else 0
    crect = (box[0] + int(fw * mg), box[1] + int(fh * mg),
             box[0] + int(fw * (1 - mg)), box[1] + int(fh * (1 - mg)))

    center = center_crop(fruit, r)
    if s["size"] > 0:
        center = cv2.resize(center, (s["size"], s["size"]), interpolation=cv2.INTER_AREA)
    center_bgr = cv2.cvtColor(center, cv2.COLOR_RGB2BGR)
    transform = get_augmentation_validation(match_train_scale=not s["legacy_scale"])
    mask = predict_mask_prob(m["unet"], transform, m["device"], fruit, s["out_size"], s["save_prob"])
    res = dict(center_bgr=center_bgr, mask=mask, box=box, crect=crect)
    _INFER["items"][path] = res
    return res


def original_panel(path, res, kind, draw_boxes):
    if kind == "中央切り抜き":
        return res["center_bgr"]
    img = cv2.imread(str(path))
    if img is None:   # 途中で切れた jpg など
        img = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    if kind == "果実領域":
        x1, y1, x2, y2 = res["box"]
        return img[y1:y2, x1:x2]
    if draw_boxes:
        th = max(2, round(max(img.shape[:2]) / 400))
        cv2.rectangle(img, res["box"][:2], res["box"][2:], BOX_COL, th)
        cv2.rectangle(img, res["crect"][:2], res["crect"][2:], CENTER_COL, th)
    return img


def right_panel(kind, res, binary, skel, skel01, G, C, lab, m, G_lo, cand, summ, s, hp, stem):
    """フレーム右側の解析結果。描画は net_app_gradio.py の出力画像と同じ関数を使う。"""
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


def fit(img, h, w):
    """縦横比を保って h x w に収め、余白は黒で埋める。"""
    ih, iw = img.shape[:2]
    s = min(h / ih, w / iw)
    nw, nh = max(1, round(iw * s)), max(1, round(ih * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - nh) // 2, (w - nw) // 2
    out[y:y + nh, x:x + nw] = r
    return out


def make_frame(panels, widths, ph, lines):
    """panels: [(ラベル, BGR 画像)] を高さ ph で横に並べ、上に2行の見出しを付ける。"""
    cols = []
    for (label, img), w in zip(panels, widths):
        p = fit(img, ph, w)
        put(p, label, (8, ph - 10), 0.55)
        cols += [p, np.full((ph, GAP, 3), 60, np.uint8)]
    body = np.hstack(cols[:-1])
    header = np.full((HEADER_H, body.shape[1], 3), 30, np.uint8)
    for k, txt in enumerate(lines):
        cv2.putText(header, txt, (8, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1,
                    cv2.LINE_AA)
    return np.vstack([header, body])


def write_video(frames_dir, out_path, fps):
    """frames_dir/*.png を動画にする。ffmpeg があればブラウザで再生できる H.264 で書き出す。"""
    ff = shutil.which("ffmpeg")
    if ff:
        cmd = [ff, "-y", "-loglevel", "error", "-framerate", f"{fps:g}", "-pattern_type", "glob",
               "-i", str(frames_dir / "*.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return "H.264"
    paths = sorted(frames_dir.glob("*.png"))
    first = cv2.imread(str(paths[0]))
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        return None
    for p in paths:
        writer.write(cv2.imread(str(p)))
    writer.release()
    return "mp4v（ブラウザでは再生できない場合あり）"


def draw_timeseries(df, cols, use_dap, group, figsize, dpi=100, compact=False):
    """指標ごとに縦に並べた推移グラフを描く。返り値: (fig, axes, 横軸の数値, 描いた指標) または None。
    compact: 小さく描く用（凡例は先頭の軸だけ、日付ラベルを回転しない）。"""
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
        ax.set_ylabel(LABELS.get(c, c), fontsize=8 if compact else 9)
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


def plot_timeseries(df, cols, use_dap, group, path):
    drawn = draw_timeseries(df, cols, use_dap, group, figsize=(9, 2.6 * len(cols or [1])))
    if drawn is None:
        return None
    fig = drawn[0]
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return str(path)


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


# ---------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------
def run(src_dir, pattern, recursive, mode, times_text, interval, range_start, range_end, window,
        start_date, end_date, pollination_date, orig_kind, draw_boxes, right_kind, layers, panel_h, fps,
        plot_cols, save_dir, run_name, zip_frames,
        use_yolo, conf, crop_ratio, size, out_size, legacy_scale, save_prob,
        threshold, blur, low_threshold, min_obj, min_hole,
        eps, min_spur, t_angle, min_cell_area, min_shared_boundary, grid, min_cells, min_isolated_len,
        amb_eps_lo, amb_eps_hi, amb_dw_thr, amb_id, amb_origin, heat_grid, heat_vmax, heat_alpha,
        progress=gr.Progress()):
    rows, msg = gather(src_dir, pattern, recursive, mode, times_text, interval, range_start,
                       range_end, window, start_date, end_date)
    todo = [r for r in rows if r["status"] == "対象"]
    if not todo:
        raise gr.Error("対象の画像がありません（時刻・許容幅・パターンを確認してください）")
    poll = parse_date(pollination_date, "交配日")
    ap = ambiguity_params(amb_eps_lo, amb_eps_hi, amb_dw_thr)
    origin = parse_origin(amb_origin)
    s_inf = dict(use_yolo=bool(use_yolo), conf=float(conf), crop_ratio=float(crop_ratio),
                 size=int(size), out_size=int(out_size), legacy_scale=bool(legacy_scale),
                 save_prob=bool(save_prob))
    p = dict(threshold=int(threshold), blur=int(blur), low_threshold=int(low_threshold),
             min_obj=int(min_obj), min_hole=int(min_hole), eps=float(eps), min_spur=int(min_spur),
             t_angle=float(t_angle), min_cell_area=int(min_cell_area),
             min_shared_boundary=int(min_shared_boundary), grid=int(grid), min_cells=int(min_cells),
             min_isolated_len=int(min_isolated_len))
    hp = dict(grid=max(1, int(heat_grid)), vmax=int(heat_vmax), alpha=float(heat_alpha))
    if right_kind not in RIGHT_PANELS:
        right_kind = "骨格グラフ"
    ph = max(64, int(panel_h))
    fps = max(0.1, float(fps))

    out = Path(tempfile.mkdtemp(prefix="net_ts_"))
    frames_dir = out / "frames"
    frames_dir.mkdir()
    metrics, widths, frame_paths = [], None, []   # frame_paths[i] は metrics[i] の時点のフレーム
    cands = []   # 時点ごとの曖昧候補の表
    for i, r in enumerate(todo):
        progress(i / len(todo), desc=f"{i + 1}/{len(todo)} {r['file'].name}")
        try:
            res = infer_one(str(r["file"]), s_inf)
            binary, skel, skel01, G, C, lab, m = analyze(res["mask"], p)
            # 分岐点の曖昧さ評価（net_app_gradio.py と同じ。果実の径は YOLO の BBox から）
            x1, y1, x2, y2 = res["box"]
            summ, cand, G_lo, meta = evaluate_ambiguity(skel01, binary, res["mask"].shape, p, ap,
                                                     (x2 - x1, y2 - y1), s_inf["crop_ratio"],
                                                     r["file"], amb_id, origin)
            m.update(summ)
            orig = original_panel(r["file"], res, orig_kind, draw_boxes)
        except SkipFrame as e:
            r["status"] = f"スキップ: {e}"
            continue
        except Exception as e:   # 壊れた画像など。1枚の失敗で全体を止めない
            r["status"] = f"スキップ: {type(e).__name__}: {e}"
            continue

        t, tg = r["time"], r["target_time"]
        dap = (t - poll).total_seconds() / 86400 if poll else np.nan
        metrics.append({"file": r["file"].name, "time": f"{t:%Y%m%d-%H%M%S}",
                        "target_time": f"{tg:%Y%m%d-%H%M}", "target_clock": f"{tg:%H:%M}",
                        "offset_min": r["offset_min"], "days_after_pollination": dap,
                        "individual_id": meta["individual_id"],
                        "days_from_origin": meta["days_from_origin"], **m})
        if len(cand):
            cands.append(cand)

        overlay = make_overlay(res["center_bgr"], res["mask"], skel, G, layers)
        right = right_panel(right_kind, res, binary, skel, skel01, G, C, lab, m, G_lo, cand, summ,
                            max(1, round(ph / skel01.shape[0])), hp, r["file"].stem)
        if widths is None:   # 動画のフレームサイズを揃えるため、パネル幅は最初の時点で決める
            oh, ow = orig.shape[:2]
            widths = [max(1, round(ph * ow / oh)), ph, ph]
        dap_txt = f"  DAP {dap:.1f}" if poll else ""
        lines = [f"{t:%Y-%m-%d %H:%M}  (target {tg:%H:%M}, {r['offset_min']:+g} min){dap_txt}"
                 f"  {r['file'].name}",
                 f"junctions={m['n_junction']}  tips={m['n_end_interior']}  "
                 f"cells={m['n_cells_interior']}  length={m['skeleton_length']:.0f}px"]
        frame = make_frame([("original", orig), ("overlay", overlay), (RIGHT_PANELS[right_kind], right)],
                           widths, ph, lines)
        fp = frames_dir / f"{len(metrics) - 1:05d}_{t:%Y%m%d-%H%M}.png"
        cv2.imwrite(str(fp), frame)
        frame_paths.append(fp)

    sel_df = selection_table(rows)
    sel_df.to_csv(out / "selection.csv", index=False, encoding="utf-8-sig")
    if not metrics:
        raise gr.Error("すべての時点で処理に失敗しました（selection.csv の状態を確認してください）")
    df = pd.DataFrame(metrics)
    df.to_csv(out / "metrics_timeseries.csv", index=False)
    cand_all = pd.concat(cands, ignore_index=True) if cands else pd.DataFrame()
    cand_all.to_csv(out / "junction_candidates.csv", index=False)
    daily, by_ind = ambiguity_summaries(df, cand_all)
    daily.to_csv(out / "junction_ambiguity_daily.csv", index=False)
    by_ind.to_csv(out / "junction_ambiguity_by_individual.csv", index=False)
    group =mode == MODES[0] and df["target_clock"].nunique() > 1
    cols = plot_cols or DEFAULT_PLOT
    plot = plot_timeseries(df, cols, poll is not None, group, out / "timeseries.png")
    progress(1, desc="動画を書き出し中")
    codec = write_video(frames_dir, out / "timeseries.mp4", fps)
    video = str(out / "timeseries.mp4") if codec else None

    results = [out / f for f in ("metrics_timeseries.csv", "selection.csv", "junction_candidates.csv",
                                 "junction_ambiguity_daily.csv", "junction_ambiguity_by_individual.csv")]
    results += [Path(x) for x in (plot, video) if x]
    zip_path = out / "net_timeseries.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for f in results:
            z.write(f, f.name)
        if zip_frames:
            for f in sorted(frames_dir.glob("*.png")):
                z.write(f, f"frames/{f.name}")

    n_skip = len(todo) - len(metrics)
    status = [msg, f"処理 **{len(metrics)} 点**" + (f"（スキップ {n_skip} 点）" if n_skip else ""),
              f"動画: {codec}" if codec else "動画を書き出せませんでした"]
    n_lo, n_c = df["amb_n_clusters_lo"].sum(), df["amb_n_candidates"].sum()
    if n_lo:
        status.append(f"曖昧な分岐点集合（eps {ap['eps_lo']:g} → {ap['eps_hi']:g}）: 全体で {n_c} / {n_lo} "
                      f"= {n_c / n_lo:.1%}（うち d/w ≤ {ap['dw_thr']:g} は {df['amb_n_artifact'].sum()}）")
    # 保存先（アプリを動かしているマシン上）が指定されていれば、一式をコピーする
    save_dir = str(save_dir or "").strip()
    if save_dir:
        name = str(run_name or "").strip() or \
            f"timeseries_{Path(str(src_dir).strip()).name}_{datetime.now():%Y%m%d-%H%M%S}"
        dst = Path(save_dir).expanduser() / name
        try:
            shutil.copytree(out, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.zip"))
            # 1枚版と同じ累積 CSV（保存先の直下）にも追記する（同じ画像・同じ eps の行は置き換え）
            root = Path(save_dir).expanduser()
            summ_cols = ["file", "individual_id", "shot_time", "days_from_origin"] + \
                [c for c in df.columns if c.startswith("amb_")]
            summ_df = df.assign(shot_time=df["time"])[summ_cols]
            append_csv(root / AMB_SUMMARY_CSV, summ_df, df["file"], ap["eps_lo"], ap["eps_hi"])
            append_csv(root / AMB_CANDIDATES_CSV, cand_all, df["file"], ap["eps_lo"], ap["eps_hi"])
        except OSError as e:
            raise gr.Error(f"保存先に書き込めませんでした: {dst} ({e})")
        status.append(f"保存先: `{dst}`")
        gr.Info(f"保存しました: {dst}")

    table = df[["time", "target_clock", "offset_min"] +
               [c for c in (plot_cols or DEFAULT_PLOT) if c in df]]
    daily_view = daily.round(4)
    return "  \n".join(status), sel_df, video, plot, table, str(zip_path), daily_view


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def build_ui():
    with gr.Blocks(title="網目の時系列解析") as demo:
        gr.Markdown("## 網目の時系列解析（ディレクトリ一括）\n"
                    "元画像のディレクトリと時刻を指定し、「対象ファイルを確認」で選ばれる画像を確かめてから"
                    "「実行」を押してください。")
        with gr.Row():
            with gr.Column(scale=1):
                src_dir = gr.Textbox(label="入力ディレクトリ（アプリを動かしているマシン上）")
                with gr.Row():
                    pattern = gr.Textbox("*.jpg", label="ファイル名のパターン（例: *.jpg, 22-27_01_*.jpg）")
                    recursive = gr.Checkbox(False, label="サブディレクトリも探す")
                mode = gr.Radio(MODES, value=MODES[0], label="対象の選び方")
                times_text = gr.Textbox("12:00", label="時刻（毎日。カンマ区切りで複数可。例: 9:00, 13:00, 17:00）")
                with gr.Row(visible=False) as interval_row:
                    interval = gr.Number(60, precision=0, label="間隔 [分]（60 = 毎時）")
                    range_start = gr.Textbox("06:00", label="時間帯の開始")
                    range_end = gr.Textbox("18:00", label="時間帯の終了")
                window = gr.Number(30, label="許容幅 [± 分]（目標時刻に最も近い画像をこの範囲から選ぶ）")
                with gr.Row():
                    start_date = gr.Textbox("", label="開始日（YYYYMMDD、空なら最初から）")
                    end_date = gr.Textbox("", label="終了日（YYYYMMDD、この日まで含む）")
                pollination_date = gr.Textbox("", label="交配日（YYYYMMDD。指定すると交配後日数を出す）")
                btn_list = gr.Button("対象ファイルを確認")
                btn_run = gr.Button("実行", variant="primary")
                with gr.Accordion("フレーム・動画・保存", open=True):
                    orig_kind = gr.Radio(ORIG_PANELS, value=ORIG_PANELS[0], label="元画像のパネル")
                    draw_boxes = gr.Checkbox(True, label="元画像（全体）に BBox（黄）と中央切り抜きの範囲（水色）を描く")
                    right_kind = gr.Radio(list(RIGHT_PANELS), value="骨格グラフ",
                                          label="右側のパネル（左 = 元画像、中央 = オーバーレイ）")
                    layers = gr.CheckboxGroup(LAYERS, value=["中央切り抜き", "細線"],
                                              label="オーバーレイに重ねるもの")
                    panel_h = gr.Number(512, precision=0, label="パネルの高さ [px]")
                    fps = gr.Number(4, label="動画のフレームレート [fps]")
                    plot_cols = gr.Dropdown([(v, k) for k, v in LABELS.items()], value=DEFAULT_PLOT,
                                            multiselect=True,
                                            label="グラフ・表に出す指標（CSV には全指標を出す）")
                    save_dir = gr.Textbox("", label="保存先ディレクトリ（アプリを動かしているマシン上。"
                                                    "空なら zip のダウンロードのみ）")
                    run_name = gr.Textbox("", label="実行名（保存先の下のフォルダ名。空なら自動）")
                    zip_frames = gr.Checkbox(False, label="zip にフレーム画像も入れる")
                with gr.Accordion("切り抜き・マスクの設定", open=False):
                    use_yolo = gr.Checkbox(True, label="YOLO で果実を検出して切り抜く"
                                                         "（オフなら入力全体を果実として扱う）")
                    conf = gr.Slider(0, 1, 0, step=0.01, label="YOLO の信頼度の下限")
                    crop_ratio = gr.Slider(0.1, 1, 0.5, step=0.05, label="中央切り抜きの割合（0.5 = マスクと同じ領域）")
                    size = gr.Number(512, precision=0, label="中央切り抜きの出力サイズ [px]（0 で元の画素数）")
                    out_size = gr.Number(256, precision=0, label="マスクの出力サイズ [px]（0 でモデル出力のまま）")
                    legacy_scale = gr.Checkbox(False, label="従来の 256px 入力（学習時と倍率が違う）")
                    save_prob = gr.Checkbox(False, label="マスクを確率マップのまま使う（二値化しない）")
                with gr.Accordion("後処理（二値化・細線化）", open=False):
                    threshold = gr.Slider(0, 255, 100, step=1, label="二値化の閾値")
                    blur = gr.Slider(0, 15, 0, step=1, label="平均ぼかしのカーネルサイズ（0 で無効）")
                    low_threshold = gr.Slider(0, 255, 0, step=1,
                                              label="ヒステリシスの下側閾値（0 で無効。確率マップのときのみ有効）")
                    min_obj = gr.Number(10, precision=0, label="この面積 [px] 未満の孤立網目片を除去")
                    min_hole = gr.Number(4, precision=0, label="この面積 [px] 未満の穴を埋める")
                with gr.Accordion("グラフ化", open=False):
                    eps = gr.Number(3, label="分岐点をまとめる距離 eps [px]")
                    min_spur = gr.Number(6, precision=0, label="この長さ [px] 未満のひげを除去")
                    t_angle = gr.Number(150, label="T字とみなす最大接合角 [°]")
                    min_cell_area = gr.Number(20, precision=0, label="極小セルとみなす面積 [px]")
                    min_shared = gr.Number(3, precision=0, label="セルの隣接とみなす共有境界 [px]")
                    grid = gr.Number(4, precision=0, label="均一性を調べるグリッド数")
                    min_cells = gr.Number(5, precision=0, label="セルあたりの指標を出す最小セル数")
                    min_isolated_len = gr.Number(15, precision=0, label="ノイズ候補とする孤立線分の長さ [px]")
                with gr.Accordion("分岐点の曖昧さ評価", open=False):
                    amb_eps_lo = gr.Number(3, label="eps_lo [px]（これより大きい距離での統合を曖昧候補とする）")
                    amb_eps_hi = gr.Number(5, label="eps_hi [px]（この距離以下で統合されるものまで）")
                    amb_dw_thr = gr.Number(1.0, label="d/w の閾値（これ以下を細線化による偽の分岐とみなす）")
                    amb_id = gr.Textbox("", label="個体ID（空ならファイル名から撮影日時を除いたもの）")
                    amb_origin = gr.Textbox("", label="起点日（網目の発生日・ECT など。YYYYMMDD。"
                                                      "指定すると起点からの日数を記録）")
                with gr.Accordion("分岐点ヒートマップ（右側のパネルに選んだとき）", open=False):
                    heat_grid = gr.Number(8, precision=0, label="グリッドの分割数（N x N）")
                    heat_vmax = gr.Number(0, precision=0,
                                          label="色の上限（分岐点数。0 ならフレームごとの最大値。"
                                                "時系列で色を比べるなら固定する）")
                    heat_alpha = gr.Slider(0, 1, 0.55, step=0.05, label="ヒートマップの不透明度")
            with gr.Column(scale=2):
                status = gr.Markdown()
                video = gr.Video(label="動画（元画像 | オーバーレイ | 右側のパネルで選んだ解析結果）")
                plot = gr.Image(type="filepath", label="指標の推移", interactive=False)
                files = gr.File(label="ダウンロード（CSV・グラフ・動画の zip）")
                table = gr.Dataframe(label="指標の推移（全指標は metrics_timeseries.csv）", wrap=True)
                amb_daily = gr.Dataframe(label="曖昧な分岐点集合（個体 x 日ごと。junction_ambiguity_daily.csv）",
                                         wrap=True)
                selection = gr.Dataframe(label="対象ファイル（目標時刻ごと）", wrap=True)

        mode.change(lambda m: (gr.update(visible=m == MODES[0]), gr.update(visible=m == MODES[1])),
                    inputs=mode, outputs=[times_text, interval_row])
        sel_inputs = [src_dir, pattern, recursive, mode, times_text, interval, range_start, range_end,
                      window, start_date, end_date]
        btn_list.click(preview_selection, inputs=sel_inputs, outputs=[status, selection])
        btn_run.click(run,
                      inputs=sel_inputs + [pollination_date, orig_kind, draw_boxes, right_kind, layers,
                                           panel_h, fps, plot_cols, save_dir, run_name, zip_frames,
                                           use_yolo, conf, crop_ratio, size, out_size, legacy_scale,
                                           save_prob, threshold, blur, low_threshold, min_obj, min_hole,
                                           eps, min_spur, t_angle, min_cell_area, min_shared, grid,
                                           min_cells, min_isolated_len,
                                           amb_eps_lo, amb_eps_hi, amb_dw_thr, amb_id, amb_origin,
                                           heat_grid, heat_vmax, heat_alpha],
                      outputs=[status, selection, video, plot, table, files, amb_daily])
    return demo


def main():
    ap = argparse.ArgumentParser(description="ディレクトリ内の画像を時系列で一括処理し、指標の推移と動画を出力")
    ap.add_argument("--model_path", default=str(single.ROOT / "net-engine" / "models" / "best_model.pth"),
                    help="U-Net の学習済みモデル")
    ap.add_argument("--yolo_path", default=YOLO_PATH)
    ap.add_argument("--host", default="127.0.0.1",
                    help="別PCから使う場合は 0.0.0.0（入力欄からこのマシンの画像を読めるので注意）")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true",
                    help="gradio の公開リンクを発行する（このマシンの画像を読めるので非推奨）")
    args = ap.parse_args()
    single.ARGS = args   # モデルの読み込み（single.get_models）が使う
    build_ui().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
