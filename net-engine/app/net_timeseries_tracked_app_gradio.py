"""
net_timeseries_app_gradio.py の追跡版。果実の位置・大きさを時系列で追跡し、果実がずれて画像の端で
見切れても、ずっと同じ果面（果実の中央領域）を切り抜いて網目を解析する。

従来版との違い（対象ファイルの選び方・出力・右側のパネルなどは従来版と同じ）:
  従来版: フレームごとに YOLO の BBox を切り抜き、その中央 50% を使う。見切れると BBox が縮み、
          切り抜きの中心と大きさが果実からずれる。
  追跡版: 次の 5 段で果実の円（中心 c・半径 r）を推定し、中心 c・一辺 2r の正方形を「仮想の BBox」と
          して切り抜く（U-Net の前処理がその中央 50% = 一辺 r を使うので、見え方の大きさは従来とほぼ同じ）。
    1. 検出と見切れの判定: YOLO（セグメンテーション版）の果実マスクの輪郭点。BBox が画像の端から
       δ px 以内なら、その向きに見切れ
    2. 円の当てはめ: 画像の端の輪郭点を除いて RANSAC（前回の半径の 0.8〜1.2 倍の外の円は除外）
       → インライアで Taubin 法。見えている弧の割合・残差も出す
    3. 画角調整: 前向きカルマンフィルタの予測から 4σ 以上外れ、次の観測も新しい位置に乗っていれば
       画角調整（次で戻れば外れ値として除外）。調整日時を指定すればそこで必ず切る。調整前後の果実領域で
       SIFT の対応点から相似変換を推定し、それより前の推定値を最後の画角の座標系に写す
    4. 平滑化: (cx, cy, r, vx, vy, vr) の等速モデルのカルマンフィルタ + RTS スムーザ。観測誤差は
       1 / 見えている弧の割合² に比例。半径には単調回帰（減らないように）をかける
    5. 切り抜き: 推定した円で各フレームの座標系に戻して切り抜く。画像の外に出た部分はずらさずに
       欠損（黒）とし、網目の指標は見えている領域だけで計算する（欠損との境界で切れた端点は
       「ROI 境界の端点」、欠損に接するセルは「縁のセル」として扱う）。数を数える指標は
       「〜_per_visible」（見えている割合で割った値 = 切り抜き全体に換算した値）も出す。
       中央の切り抜きの見えている割合が「見えている割合の下限」未満のフレームは除外する
追加の出力:
  tracking.csv      フレームごとの検出・円の当てはめ（フレームの座標系）・平滑化後の円（共通の座標系 =
                    最後の画角の座標系、とフレームの座標系）・区間・外れ値・見えている割合
  view_changes.csv  検出した画角調整（フレーム・方法・相似変換の拡大率・回転・平行移動）
  tracking.png      中心・半径の観測と平滑化の推移、見えている割合
元画像のパネル（全体）には、YOLO の BBox（黄）と解析する中央の切り抜き（水色。画角調整で回転したときは
傾く）を描ける。動画のフレームは「元画像 | オーバーレイ | 解析結果」の3枚だけ（推移グラフは付けない）。

使い方:
  python net-engine/app/net_timeseries_tracked_app_gradio.py --model_path net-engine/models/best_model.pth
  # ブラウザで http://localhost:7860 を開く

注意: ディレクトリ入力欄では、アプリを動かしているマシン上の任意の画像を読み込める。
      --host 0.0.0.0 や --share で外部に公開すると、そのマシンの画像を外から読めてしまう。
"""

import argparse
import re
import shutil
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

# 処理の本体は net-engine/netcore を使う（net-engine/models・augmentations も同じ場所から読む）
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from netcore import tracking as ft  # noqa: E402
from netcore.analysis.ambiguity import (AMB_CANDIDATES_CSV, AMB_SUMMARY_CSV, ambiguity_params,  # noqa: E402
                                        ambiguity_summaries, evaluate_ambiguity, parse_origin)
from netcore.analysis.analyze import analyze_visible  # noqa: E402
from netcore.analysis.metrics import METRIC_LABELS  # noqa: E402
from netcore.config import DEFAULT_MODEL_PATH, YOLO_PATH  # noqa: E402
from netcore.errors import SkipFrame  # noqa: E402
from netcore.inference.models import ModelStore  # noqa: E402
from netcore.inference.segment import get_augmentation_validation, predict_mask_prob  # noqa: E402
from netcore.io.files import append_csv, read_bgr  # noqa: E402
from netcore.io.selection import MODES, gather, parse_date, preview_selection, selection_table  # noqa: E402
from netcore.ui import gradio_errors  # noqa: E402
from netcore.viz.colors import BOX_COL, CENTER_COL  # noqa: E402
from netcore.viz.draw import LAYERS, make_overlay  # noqa: E402
from netcore.viz.panels import ORIG_PANELS, RIGHT_PANELS, right_panel  # noqa: E402
from netcore.viz.plots import LABELS as BASE_LABELS, plot_timeseries, plot_tracking  # noqa: E402
from netcore.viz.video import make_frame, write_video  # noqa: E402

CROP_RATIO = 0.5             # U-Net の前処理（Resize 512 → CenterCrop 256）が使う中央の割合
EXTENSIVE = ["n_junction", "legacy_branch_points", "n_end_interior", "n_end_border", "n_cells_interior",
             "n_edges", "skeleton_length", "v_length", "h_length", "n_isolated", "n_isolated_short",
             "n_cells_with_tip"]
TRACK_LABELS = {
    "visible_frac": "見えている割合",
    "arc_frac": "見えている弧の割合",
    "track_r": "果実の半径 [px]",
    **{f"{k}_per_visible": f"{METRIC_LABELS[k]}（面積換算）" for k in EXTENSIVE},
}
# グラフ・表で選べる指標の表記（netcore.viz.plots の既定の表記に追跡版の指標を足したもの）
LABELS = {**BASE_LABELS, **TRACK_LABELS}
DEFAULT_PLOT = ["n_junction_per_visible", "skeleton_length_per_visible", "visible_frac"]
_DET = {}                                  # (パス, conf) → 検出結果（YOLO は重いので実行をまたいで保持）
_INFER = {"key": None, "items": {}}        # 推論設定 → {(パス, 切り抜き): 推論結果}
_STORE = None        # モデル（main で ModelStore を作る。最初に使うときに読み込む）
# ---------------------------------------------------------------------------
# 1〜4. 追跡
# ---------------------------------------------------------------------------


def get_models():
    return _STORE.get()


def detect_cached(path, conf):
    key = (str(path), float(conf))
    if key not in _DET:
        _DET[key] = ft.detect_fruit(get_models()["yolo"], path, conf)
    return _DET[key]


def parse_adjust_times(text):
    """'20260301-1200, 20260310' のような画角調整の日時の一覧。"""
    out = []
    for s in re.split(r"[,、\s]+", str(text or "").strip()):
        if not s:
            continue
        d = s.replace("/", "").replace(":", "")
        for fmt in ("%Y%m%d-%H%M", "%Y%m%d%H%M", "%Y%m%d"):
            try:
                out.append(datetime.strptime(d, fmt))
                break
            except ValueError:
                pass
        else:
            raise gr.Error(f"画角調整の日時を読めません: '{s}'（例: 20260301-1200）")
    return out


def track(todo, tp, progress):
    """todo（対象の時点）ごとに検出・円の当てはめを行い、画角調整を検出して平滑化する。
    各行に det / circ / seg / T / outlier / maha / state（共通の座標系の (cx, cy, r)）/ state_frame
    （フレームの座標系）/ gap_days を書き込む。返り値: (変換の一覧の DataFrame, 平滑化の情報)"""
    rng = np.random.default_rng(0)
    prior = None   # (時刻, 半径)
    for i, r in enumerate(todo):
        progress(i / len(todo), desc=f"果実の検出 {i + 1}/{len(todo)} {r['file'].name}")
        r["det"] = r["circ"] = None
        try:
            det = detect_cached(r["file"], tp["conf"])
        except Exception as e:   # 壊れた画像など
            r["track_note"] = f"検出に失敗: {type(e).__name__}"
            continue
        r["det"] = det
        if det is None:
            r["track_note"] = "果実を検出できない"
            continue
        use_prior = prior and (r["time"] - prior[0]).total_seconds() / 86400 <= tp["prior_days"]
        circ = ft.fit_circle_ransac(det["contour"], det["shape"], tp["delta"], tp["tau_frac"], tp["n_iter"],
                                    prior[1] if use_prior else None, tp["r_lo"], tp["r_hi"],
                                    tp["min_arc"], rng)
        r["circ"] = circ
        if circ is None:
            r["track_note"] = "円を当てはめられない"
            continue
        r["track_note"] = "前回の半径の範囲外" if circ["prior_violated"] else ""
        prior = (r["time"], circ["r"])

    t0 = todo[0]["time"]
    t = np.array([(r["time"] - t0).total_seconds() / 86400 for r in todo])
    Z = np.array([[r["circ"][k] for k in ("cx", "cy", "r")] if r["circ"] else [np.nan] * 3 for r in todo])
    arc = np.array([r["circ"]["arc_frac"] if r["circ"] else 1.0 for r in todo])
    if np.isnan(Z).all():
        raise gr.Error("どの時点でも果実の円を推定できませんでした（YOLO の信頼度の下限などを確認してください）")
    r_med = float(np.nanmedian(Z[:, 2]))
    model = ft.CVModel(tp["sig_pos"] * r_med, tp["sig_r"] * r_med, tp["q_pos"] * r_med, tp["q_r"] * r_med,
                       min_arc=0.05)
    vel_sd = [tp["q_pos"] * r_med * 3] * 2 + [tp["q_r"] * r_med * 3]
    forced = [next((i for i, r in enumerate(todo) if r["time"] >= a), None) for a in tp["adjust_times"]]
    forced = [i for i in forced if i]   # 最初のフレームより前・最後より後の指定は無視

    def get_transform(ia, ib):
        if not tp["use_sift"]:
            return None, ""
        progress(ib / len(todo), desc="画角調整: SIFT で対応点を探索中")
        A, B = todo[ia], todo[ib]
        try:
            ma = ft.fruit_mask(A["det"]["shape"], A["det"]["poly"], int(0.02 * A["circ"]["r"]))
            mb = ft.fruit_mask(B["det"]["shape"], B["det"]["poly"], int(0.02 * B["circ"]["r"]))
            M, n = ft.estimate_similarity(read_bgr(A["file"]), read_bgr(B["file"]), ma, mb)
        except Exception as e:
            return None, f"SIFT 失敗（{type(e).__name__}）"
        if M is None:
            return None, f"SIFT 失敗（インライア {n}）"
        if not 0.5 <= ft.sim_scale(M) <= 2:
            return None, f"SIFT 失敗（拡大率 {ft.sim_scale(M):.2f}）"
        return M, f"SIFT（インライア {n}）"

    det = ft.detect_view_changes(t, Z, arc, model, vel_sd, tp["jump_thr"], forced, get_transform)
    Zc = Z.copy()
    for i in range(len(todo)):
        if not np.isnan(Zc[i, 0]):
            Zc[i] = ft.apply_T(det["T"][det["segment"][i]], *Zc[i])
    Zc[det["outlier"]] = np.nan
    xs, Ps = ft.kalman_rts(t, Zc, arc, model, vel_sd)
    r_smooth = xs[:, 2].copy()
    if tp["monotone"]:
        w = 1 / np.clip(Ps[:, 2, 2], 1e-6, None)
        xs[:, 2] = ft.isotonic_increasing(xs[:, 2], np.where(np.isnan(w), 1, w))
    t_obs = t[~np.isnan(Zc).any(1)]
    for i, r in enumerate(todo):
        k = det["segment"][i]
        r.update(seg=int(k), T=det["T"][k], outlier=bool(det["outlier"][i]), maha=det["maha"][i],
                 obs_common=Zc[i] if not det["outlier"][i] else None,
                 r_smooth=r_smooth[i],
                 gap_days=float(np.min(np.abs(t_obs - t[i]))) if len(t_obs) else np.inf)
        if np.isnan(xs[i, 0]):
            r["state"] = r["state_frame"] = None
            continue
        r["state"] = tuple(float(v) for v in xs[i, :3])
        r["state_frame"] = ft.apply_T(np.linalg.inv(r["T"]), *r["state"])
    changes = pd.DataFrame([{
        "time": f"{todo[c['index']]['time']:%Y%m%d-%H%M%S}", "file": todo[c["index"]]["file"].name,
        "prev_file": todo[c["prev_index"]]["file"].name, "forced": c["forced"], "maha": c["maha"],
        "method": c["method"], "scale": c["scale"], "angle_deg": c["angle"], "tx": c["tx"], "ty": c["ty"],
        "restart": c.get("restart", False)} for c in det["changes"]])
    return changes, dict(r_med=r_med, n_changes=len(det["changes"]), n_outlier=int(det["outlier"].sum()))


def tracking_table(todo, delta):
    rows = []
    for r in todo:
        d, c, sf, s = r.get("det"), r.get("circ"), r.get("state_frame"), r.get("state")
        oc = r.get("obs_common")
        flags = ft.edge_flags(d["box"], d["shape"], delta) if d else {}
        row = {"file": r["file"].name, "time": f"{r['time']:%Y%m%d-%H%M%S}",
               "target_time": f"{r['target_time']:%Y%m%d-%H%M}", "segment": r.get("seg"),
               "yolo_conf": d["conf"] if d else np.nan,
               **{k: flags.get(k, np.nan) for k in ("cut_top", "cut_bottom", "cut_left", "cut_right")},
               "bbox": ",".join(f"{v:.0f}" for v in d["box"]) if d else "",
               **{f"fit_{k}": c[k] if c else np.nan for k in ("cx", "cy", "r", "arc_frac", "resid", "n_inlier")},
               "fit_prior_violated": c["prior_violated"] if c else np.nan,
               "outlier": r.get("outlier"), "maha": r.get("maha"),
               **{f"obs_common_{k}": oc[j] if oc is not None else np.nan for j, k in enumerate("cx cy r".split())},
               **{f"track_{k}": s[j] if s else np.nan for j, k in enumerate("cx cy r".split())},
               "track_r_before_monotone": r.get("r_smooth"),
               **{f"frame_{k}": sf[j] if sf else np.nan for j, k in enumerate("cx cy r".split())},
               "gap_days": r.get("gap_days"), "visible_frac": r.get("visible_frac", np.nan),
               "note": r.get("track_note", ""), "status": r["status"]}
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. 切り抜きと解析
# ---------------------------------------------------------------------------


def infer_tracked(path, image, state, T, s):
    """推定した円で切り抜いて U-Net で推論する。返り値: dict(fruit_bgr, center_bgr, mask, valid=マスクと同じ
    大きさの見えている範囲 0/1, visible_frac, Minv, S, box, crect=中央の切り抜きの4隅（フレームの座標系））"""
    r_frame = state[2] / ft.sim_scale(T)
    S = int(np.clip(round(2 * r_frame), 64, 4096))   # 元の解像度で切り抜く（縮小は U-Net の前処理に任せる）
    Minv = ft.crop_matrix(state[:2], state[2], T, S)
    key = tuple(sorted(s.items()))
    if _INFER["key"] != key:
        _INFER.update(key=key, items={})
    ckey = (str(path), S, tuple(np.round(Minv[:2].ravel(), 3)))
    if ckey in _INFER["items"]:
        return _INFER["items"][ckey]
    fruit, valid_full = ft.warp_crop(image, Minv, S)
    a, b = int(S * (1 - CROP_RATIO) / 2), int(S * (1 + CROP_RATIO) / 2)
    vis = float((valid_full[a:b, a:b] > 0).mean())
    center = fruit[a:b, a:b]
    if s["size"] > 0:
        center = cv2.resize(center, (s["size"], s["size"]), interpolation=cv2.INTER_AREA)
    res = dict(fruit_bgr=cv2.cvtColor(fruit, cv2.COLOR_RGB2BGR), center_bgr=cv2.cvtColor(center, cv2.COLOR_RGB2BGR),
               visible_frac=vis, Minv=Minv, S=S, valid_center=valid_full[a:b, a:b],
               crect=ft.square_corners(Minv, S, CROP_RATIO), box=(0, 0, S, S))
    if vis >= s["min_visible"]:
        m = get_models()
        transform = get_augmentation_validation(match_train_scale=not s["legacy_scale"])
        mask = predict_mask_prob(m["unet"], transform, m["device"], fruit, s["out_size"], s["save_prob"])
        v = cv2.resize(res["valid_center"], (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
        v = (v > 0).astype(np.uint8)
        if s["erode"] > 0 and v.min() == 0:   # 黒い欠損との境界で U-Net が出す偽の網目を除く
            v = cv2.erode(v, np.ones((2 * s["erode"] + 1,) * 2, np.uint8), borderType=cv2.BORDER_REPLICATE)
        res.update(mask=mask * v, valid=v)
    _INFER["items"][ckey] = res
    return res


def original_panel(image_bgr, r, res, kind, draw_boxes):
    if kind == "中央切り抜き":
        return res["center_bgr"]
    if kind == "果実領域":
        return res["fruit_bgr"]
    img = image_bgr.copy()
    if draw_boxes:
        th = max(2, round(max(img.shape[:2]) / 400))
        d = r.get("det")
        if d:
            x1, y1, x2, y2 = (int(round(v)) for v in d["box"])
            cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COL, th)
        cv2.polylines(img, [np.round(res["crect"]).astype(np.int32)], True, CENTER_COL, th, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------


@gradio_errors
def run(src_dir, pattern, recursive, mode, times_text, interval, range_start, range_end, window,
        start_date, end_date, pollination_date, orig_kind, draw_boxes, right_kind, layers, panel_h, fps,
        plot_cols, save_dir, run_name, zip_frames,
        conf, size, out_size, legacy_scale, save_prob,
        delta, tau_frac, n_iter, r_lo, r_hi, prior_days, min_arc,
        sig_pos, sig_r, q_pos, q_r, jump_thr, adjust_times, use_sift, monotone, max_gap_days,
        min_visible, erode,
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
    tp = dict(conf=float(conf), delta=float(delta), tau_frac=float(tau_frac), n_iter=max(10, int(n_iter)),
              r_lo=float(r_lo), r_hi=float(r_hi), prior_days=float(prior_days), min_arc=float(min_arc),
              sig_pos=float(sig_pos), sig_r=float(sig_r), q_pos=float(q_pos), q_r=float(q_r),
              jump_thr=float(jump_thr), adjust_times=parse_adjust_times(adjust_times),
              use_sift=bool(use_sift), monotone=bool(monotone))
    s_inf = dict(size=int(size), out_size=int(out_size), legacy_scale=bool(legacy_scale),
                 save_prob=bool(save_prob), min_visible=float(min_visible), erode=max(0, int(erode)))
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

    # 1〜4. 追跡
    changes, info = track(todo, tp, progress)

    out = Path(tempfile.mkdtemp(prefix="net_ts_tracked_"))
    frames_dir = out / "frames"
    frames_dir.mkdir()
    metrics, widths, frame_paths, cands = [], None, [], []
    for i, r in enumerate(todo):
        progress(i / len(todo), desc=f"解析 {i + 1}/{len(todo)} {r['file'].name}")
        try:
            if r["state"] is None:
                raise SkipFrame("果実の位置を推定できない（最初の検出より前）")
            if r["gap_days"] > float(max_gap_days):
                raise SkipFrame(f"最も近い観測から {r['gap_days']:.1f} 日離れている")
            image_bgr = read_bgr(r["file"])
            image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            res = infer_tracked(r["file"], image, r["state"], r["T"], s_inf)
            r["visible_frac"] = res["visible_frac"]
            if "mask" not in res:
                raise SkipFrame(f"見えている割合 {res['visible_frac']:.0%} < {s_inf['min_visible']:.0%}")
            binary, skel, skel01, G, C, lab, m = analyze_visible(res["mask"], res["valid"], p)
            vis = res["visible_frac"]
            m.update({f"{k}_per_visible": m[k] / vis if vis > 0 else np.nan for k in EXTENSIVE})
            fr = r["state_frame"][2]   # 果実の径 = 2r（フレームの元画像の px）
            summ, cand, G_lo, meta = evaluate_ambiguity(skel01, binary, res["mask"].shape, p, ap,
                                                     (2 * fr, 2 * fr), CROP_RATIO, r["file"], amb_id, origin)
            m.update(summ)
            orig = original_panel(image_bgr, r, res, orig_kind, draw_boxes)
        except SkipFrame as e:
            r["status"] = f"スキップ: {e}"
            continue
        except Exception as e:   # 1枚の失敗で全体を止めない
            r["status"] = f"スキップ: {type(e).__name__}: {e}"
            continue
        if r["outlier"]:
            r["status"] = "対象（円の観測は外れ値として平滑化から除外）"
        elif r["circ"] is None:
            r["status"] = f"対象（{r.get('track_note')}。推定位置で切り抜き）"

        t, tg = r["time"], r["target_time"]
        dap = (t - poll).total_seconds() / 86400 if poll else np.nan
        metrics.append({"file": r["file"].name, "time": f"{t:%Y%m%d-%H%M%S}",
                        "target_time": f"{tg:%Y%m%d-%H%M}", "target_clock": f"{tg:%H:%M}",
                        "offset_min": r["offset_min"], "days_after_pollination": dap,
                        "individual_id": meta["individual_id"], "days_from_origin": meta["days_from_origin"],
                        "segment": r["seg"], "visible_frac": vis,
                        "arc_frac": r["circ"]["arc_frac"] if r["circ"] else np.nan,
                        "track_cx": r["state"][0], "track_cy": r["state"][1], "track_r": r["state"][2],
                        **m})
        if len(cand):
            cands.append(cand)

        overlay = make_overlay(res["center_bgr"], res["mask"], skel, G, layers)
        right = right_panel(right_kind, res, binary, skel, skel01, G, C, lab, m, G_lo, cand, summ,
                            max(1, round(ph / skel01.shape[0])), hp, r["file"].stem)
        if widths is None:
            oh, ow = orig.shape[:2]
            widths = [max(1, round(ph * ow / oh)), ph, ph]
        dap_txt = f"  DAP {dap:.1f}" if poll else ""
        arc_txt = f"{r['circ']['arc_frac']:.0%}" if r["circ"] else "-"
        lines = [f"{t:%Y-%m-%d %H:%M}  (target {tg:%H:%M}, {r['offset_min']:+g} min){dap_txt}"
                 f"  {r['file'].name}",
                 f"junctions={m['n_junction']}  tips={m['n_end_interior']}  cells={m['n_cells_interior']}  "
                 f"length={m['skeleton_length']:.0f}px  visible={vis:.0%}  arc={arc_txt}  view#{r['seg']}"]
        frame = make_frame([("original", orig), ("overlay", overlay), (RIGHT_PANELS[right_kind], right)],
                           widths, ph, lines)
        fp = frames_dir / f"{len(metrics) - 1:05d}_{t:%Y%m%d-%H%M}.png"
        cv2.imwrite(str(fp), frame)
        frame_paths.append(fp)

    sel_df = selection_table(rows)
    sel_df.to_csv(out / "selection.csv", index=False, encoding="utf-8-sig")
    tdf = tracking_table(todo, tp["delta"])
    tdf.to_csv(out / "tracking.csv", index=False)
    changes.to_csv(out / "view_changes.csv", index=False)
    track_plot = plot_tracking(tdf, changes, out / "tracking.png")
    if not metrics:
        raise gr.Error("すべての時点で処理に失敗しました（selection.csv・tracking.csv を確認してください）")
    df = pd.DataFrame(metrics)
    df.to_csv(out / "metrics_timeseries.csv", index=False)
    cand_all = pd.concat(cands, ignore_index=True) if cands else pd.DataFrame()
    cand_all.to_csv(out / "junction_candidates.csv", index=False)
    daily, by_ind = ambiguity_summaries(df, cand_all)
    daily.to_csv(out / "junction_ambiguity_daily.csv", index=False)
    by_ind.to_csv(out / "junction_ambiguity_by_individual.csv", index=False)
    group = mode == MODES[0] and df["target_clock"].nunique() > 1
    cols = plot_cols or DEFAULT_PLOT
    plot = plot_timeseries(df, cols, poll is not None, group, out / "timeseries.png", labels=LABELS)
    progress(1, desc="動画を書き出し中")
    codec = write_video(frames_dir, out / "timeseries.mp4", fps)
    video = str(out / "timeseries.mp4") if codec else None

    results = [out / f for f in ("metrics_timeseries.csv", "selection.csv", "tracking.csv", "view_changes.csv",
                                 "junction_candidates.csv", "junction_ambiguity_daily.csv",
                                 "junction_ambiguity_by_individual.csv")]
    results += [Path(x) for x in (plot, track_plot, video) if x]
    zip_path = out / "net_timeseries_tracked.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for f in results:
            z.write(f, f.name)
        if zip_frames:
            for f in sorted(frames_dir.glob("*.png")):
                z.write(f, f"frames/{f.name}")

    n_skip = len(todo) - len(metrics)
    status = [msg, f"処理 **{len(metrics)} 点**" + (f"（スキップ {n_skip} 点）" if n_skip else ""),
              f"追跡: 画角調整 {info['n_changes']} 回、外れ値 {info['n_outlier']} 点、"
              f"半径の中央値 {info['r_med']:.0f} px",
              f"動画: {codec}" if codec else "動画を書き出せませんでした"]
    n_lo, n_c = df["amb_n_clusters_lo"].sum(), df["amb_n_candidates"].sum()
    if n_lo:
        status.append(f"曖昧な分岐点集合（eps {ap['eps_lo']:g} → {ap['eps_hi']:g}）: 全体で {n_c} / {n_lo} "
                      f"= {n_c / n_lo:.1%}（うち d/w ≤ {ap['dw_thr']:g} は {df['amb_n_artifact'].sum()}）")
    save_dir = str(save_dir or "").strip()
    if save_dir:
        name = str(run_name or "").strip() or \
            f"timeseries_tracked_{Path(str(src_dir).strip()).name}_{datetime.now():%Y%m%d-%H%M%S}"
        dst = Path(save_dir).expanduser() / name
        try:
            shutil.copytree(out, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.zip"))
            root = Path(save_dir).expanduser()
            summ_cols = ["file", "individual_id", "shot_time", "days_from_origin"] + \
                [c for c in df.columns if c.startswith("amb_")]
            append_csv(root / AMB_SUMMARY_CSV, df.assign(shot_time=df["time"])[summ_cols], df["file"],
                       ap["eps_lo"], ap["eps_hi"])
            append_csv(root / AMB_CANDIDATES_CSV, cand_all, df["file"], ap["eps_lo"], ap["eps_hi"])
        except OSError as e:
            raise gr.Error(f"保存先に書き込めませんでした: {dst} ({e})")
        status.append(f"保存先: `{dst}`")
        gr.Info(f"保存しました: {dst}")

    table = df[["time", "target_clock", "offset_min", "segment", "visible_frac"] +
               [c for c in cols if c in df and c not in ("visible_frac",)]]
    return ("  \n".join(status), sel_df, video, plot, track_plot, table, str(zip_path), daily.round(4),
            changes)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


def build_ui():
    with gr.Blocks(title="網目の時系列解析（追跡版）") as demo:
        gr.Markdown("## 網目の時系列解析（果実の追跡版）\n"
                    "果実の円を時系列で追跡し、見切れても同じ果面（中央領域）を切り抜いて解析します。"
                    "「対象ファイルを確認」で選ばれる画像を確かめてから「実行」を押してください。")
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
                with gr.Accordion("果実の追跡", open=True):
                    adjust_times = gr.Textbox("", label="画角を調整した日時（記録があれば。カンマ区切り。"
                                                        "例: 20260301-1200, 20260310）")
                    min_visible = gr.Slider(0, 1, 0.7, step=0.05,
                                            label="見えている割合の下限（中央の切り抜きのうち画像内にある割合。"
                                                  "これ未満のフレームは除外）")
                    erode = gr.Number(3, precision=0, label="欠損との境界から除く幅 [マスクの px]")
                    max_gap_days = gr.Number(2, label="観測（円の当てはめ）のない時点を推定位置で処理する"
                                                      "最大の間隔 [日]")
                    monotone = gr.Checkbox(True, label="半径に単調回帰をかける（成長途中で縮まないように）")
                    use_sift = gr.Checkbox(True, label="画角調整の前後を SIFT の対応点で合わせる"
                                                       "（オフなら円の対応で代用）")
                    with gr.Accordion("円の当てはめ（RANSAC）", open=False):
                        delta = gr.Number(2, label="見切れの判定・除外する画像の端からの幅 δ [px]")
                        tau_frac = gr.Number(0.02, label="インライアの許容幅 τ（半径に対する割合）")
                        n_iter = gr.Number(300, precision=0, label="RANSAC の反復回数")
                        with gr.Row():
                            r_lo = gr.Number(0.8, label="半径の下限（前回の何倍）")
                            r_hi = gr.Number(1.2, label="半径の上限（前回の何倍）")
                        prior_days = gr.Number(3, label="前回の半径を制約に使う最大の間隔 [日]")
                        min_arc = gr.Number(0.15, label="見えている弧の割合の下限（これ未満は当てはめ失敗）")
                    with gr.Accordion("平滑化（カルマンフィルタ + RTS）・画角調整の検出", open=False):
                        gr.Markdown("値はすべて半径の中央値に対する割合（解像度によらない）")
                        sig_pos = gr.Number(0.01, label="中心の観測誤差 σ（弧がすべて見えているとき）")
                        sig_r = gr.Number(0.01, label="半径の観測誤差 σ（弧がすべて見えているとき）")
                        q_pos = gr.Number(0.03, label="中心の変化のしやすさ q [/ 日^1.5]（揺れ・下垂）")
                        q_r = gr.Number(0.005, label="半径の変化のしやすさ q [/ 日^1.5]（成長の速さの変化）")
                        jump_thr = gr.Number(4, label="画角調整・外れ値とみなす予測からのずれ [σ]")
                with gr.Accordion("フレーム・動画・保存", open=True):
                    orig_kind = gr.Radio(ORIG_PANELS, value=ORIG_PANELS[0], label="元画像のパネル"
                                         "（果実領域 = 推定した円の外接正方形）")
                    draw_boxes = gr.Checkbox(True, label="元画像（全体）に BBox（黄）と中央の切り抜き（水色）を描く")
                    right_kind = gr.Radio(list(RIGHT_PANELS), value="骨格グラフ",
                                          label="右側のパネル（左 = 元画像、中央 = オーバーレイ）")
                    layers = gr.CheckboxGroup(LAYERS, value=["中央切り抜き", "細線"], label="オーバーレイに重ねるもの")
                    panel_h = gr.Number(512, precision=0, label="パネルの高さ [px]")
                    fps = gr.Number(4, label="動画のフレームレート [fps]")
                    plot_cols = gr.Dropdown([(v, k) for k, v in LABELS.items()], value=DEFAULT_PLOT,
                                            multiselect=True,
                                            label="グラフ・表に出す指標（CSV には全指標を出す）")
                    save_dir = gr.Textbox("", label="保存先ディレクトリ（アプリを動かしているマシン上。"
                                                    "空なら zip のダウンロードのみ）")
                    run_name = gr.Textbox("", label="実行名（保存先の下のフォルダ名。空なら自動）")
                    zip_frames = gr.Checkbox(False, label="zip にフレーム画像も入れる")
                with gr.Accordion("検出・マスクの設定", open=False):
                    conf = gr.Slider(0, 1, 0, step=0.01, label="YOLO の信頼度の下限")
                    size = gr.Number(512, precision=0, label="中央切り抜き（表示用）の出力サイズ [px]（0 で元の画素数）")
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
                with gr.Accordion("曖昧な分岐点集合", open=False):
                    amb_eps_lo = gr.Number(3, label="eps_lo [px]（これより大きい距離での統合を曖昧候補とする）")
                    amb_eps_hi = gr.Number(5, label="eps_hi [px]（この距離以下で統合されるものまで）")
                    amb_dw_thr = gr.Number(1.0, label="d/w の閾値（これ以下を細線化による偽の分岐とみなす）")
                    amb_id = gr.Textbox("", label="個体ID（空ならファイル名から撮影日時を除いたもの）")
                    amb_origin = gr.Textbox("", label="起点日（網目の発生日・ECT など。YYYYMMDD。"
                                                      "指定すると起点からの日数を記録）")
                with gr.Accordion("分岐点ヒートマップ（右側のパネルに選んだとき）", open=False):
                    heat_grid = gr.Number(8, precision=0, label="グリッドの分割数（N x N）")
                    heat_vmax = gr.Number(0, precision=0, label="色の上限（分岐点数。0 ならフレームごとの最大値）")
                    heat_alpha = gr.Slider(0, 1, 0.55, step=0.05, label="ヒートマップの不透明度")
            with gr.Column(scale=2):
                status = gr.Markdown()
                video = gr.Video(label="動画（元画像 | オーバーレイ | 右側のパネルで選んだ解析結果）")
                plot = gr.Image(type="filepath", label="指標の推移", interactive=False)
                track_plot = gr.Image(type="filepath", label="果実の追跡（中心・半径・見えている割合）",
                                      interactive=False)
                files = gr.File(label="ダウンロード（CSV・グラフ・動画の zip）")
                table = gr.Dataframe(label="指標の推移（全指標は metrics_timeseries.csv）", wrap=True)
                changes = gr.Dataframe(label="検出した画角調整（view_changes.csv）", wrap=True)
                amb_daily = gr.Dataframe(label="曖昧な分岐点集合（個体 x 日ごと）", wrap=True)
                selection = gr.Dataframe(label="対象ファイル（目標時刻ごと）", wrap=True)

        mode.change(lambda m: (gr.update(visible=m == MODES[0]), gr.update(visible=m == MODES[1])),
                    inputs=mode, outputs=[times_text, interval_row])
        sel_inputs = [src_dir, pattern, recursive, mode, times_text, interval, range_start, range_end,
                      window, start_date, end_date]
        btn_list.click(gradio_errors(preview_selection), inputs=sel_inputs, outputs=[status, selection])
        btn_run.click(run,
                      inputs=sel_inputs + [pollination_date, orig_kind, draw_boxes, right_kind, layers,
                                           panel_h, fps, plot_cols, save_dir,
                                           run_name, zip_frames,
                                           conf, size, out_size, legacy_scale, save_prob,
                                           delta, tau_frac, n_iter, r_lo, r_hi, prior_days, min_arc,
                                           sig_pos, sig_r, q_pos, q_r, jump_thr, adjust_times, use_sift,
                                           monotone, max_gap_days, min_visible, erode,
                                           threshold, blur, low_threshold, min_obj, min_hole,
                                           eps, min_spur, t_angle, min_cell_area, min_shared, grid,
                                           min_cells, min_isolated_len,
                                           amb_eps_lo, amb_eps_hi, amb_dw_thr, amb_id, amb_origin,
                                           heat_grid, heat_vmax, heat_alpha],
                      outputs=[status, selection, video, plot, track_plot, table, files, amb_daily, changes])
    return demo


def main():
    global _STORE
    ap = argparse.ArgumentParser(description="果実を追跡して中央領域を切り抜き、網目の指標の推移と動画を出力")
    ap.add_argument("--model_path", default=str(DEFAULT_MODEL_PATH),
                    help="U-Net の学習済みモデル")
    ap.add_argument("--yolo_path", default=YOLO_PATH, help="YOLO（セグメンテーション版）のモデル")
    ap.add_argument("--host", default="127.0.0.1",
                    help="別PCから使う場合は 0.0.0.0（入力欄からこのマシンの画像を読めるので注意）")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true",
                    help="gradio の公開リンクを発行する（このマシンの画像を読めるので非推奨）")
    args = ap.parse_args()
    _STORE = ModelStore(args.model_path, args.yolo_path)
    build_ui().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
