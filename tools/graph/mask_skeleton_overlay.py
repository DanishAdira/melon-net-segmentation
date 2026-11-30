"""
中央切り抜き画像・網目マスク・細線化画像を重ねて動画にし、検出結果と細線が実際の網目に
重なっているかを確かめるスクリプト。
細線化は net_graph_viz.py と同じ処理（9x9 平均ぼかし → 二値化 → skeletonize）を使う。

各フレーム（--crop_dir / --selection 指定時は3列、なければ右の2列）:
  左   : 中央切り抜き画像そのまま
  中央 : 切り抜き画像にマスク（緑の半透明）と細線を重ねた画像  … 検出が実際の網目に乗っているか
  右   : マスクに細線を重ねた画像                              … 細線化でずれ・取りこぼしがないか
  細線の色  赤 : マスク上にある細線 / 黄 : マスクの外にはみ出した細線
  右列のみ  青 : 細線から --miss_dist px より離れたマスク領域（ぼかしで消えた細い網目など）

マスクと切り抜き画像は撮影日時で対応付ける。切り抜き画像が見つからないマスクはスキップする。

出力:
  out_dir/overlay.gif         アニメーション（--gif_max_frames 枚まで均等に間引く）
  out_dir/overlay.mp4         全フレームの動画
  out_dir/overlay_stats.csv   各フレームの一致度
  out_dir/frames/*.png        （--save_frames 指定時）各フレーム

使い方の例:
  # crop_selection.json に載っている画像（グラフ化の対象）を、切り抜き画像と重ねて確認
  python mask_skeleton_overlay.py --mask_dir ./masks/melonA --out_dir ./overlay/melonA \
      --selection ./center/melonA/crop_selection.json

  # 切り抜きディレクトリを直接指定（撮影日時が一致するものだけ）
  python mask_skeleton_overlay.py --mask_dir ./masks/melonA --out_dir ./overlay/melonA \
      --crop_dir ./center/melonA --start_date 20260206 --harvest_date 20260330

  # マスクと細線だけ（切り抜き画像なし）
  python mask_skeleton_overlay.py --mask_dir ./masks/melonA --out_dir ./overlay/melonA --step 10
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# net_graph_viz.py と同じ前処理・ファイル選択・描画補助を使う
sys.path.append(str(Path(__file__).resolve().parent))
from net_graph_viz import center_crop_original, list_images, select_frames  # noqa: E402
# 二値化・細線化・描画は netcore（gradio アプリと共通。net_graph_viz がパスを追加済み）
from netcore.analysis.binarize import binarize_image, thin_image  # noqa: E402
from netcore.io.naming import parse_time  # noqa: E402
from netcore.viz.colors import MASK_ALPHA, OV_COL as COL  # noqa: E402
from netcore.viz.draw import put  # noqa: E402


def analyze(mask, threshold, miss_dist):
    """マスクを細線化し、マスクとの重なりを調べる。返り値: (画素の分類 dict, 一致度 dict)"""
    raw = mask > 127                                   # 保存されたマスクそのもの（JPEGの劣化を除く）
    skel = thin_image(binarize_image(mask, threshold)) > 0
    # 各画素から最も近い細線までの距離（細線上で 0）
    dist = cv2.distanceTransform((~skel).astype(np.uint8), cv2.DIST_L2, 3)
    px = {"raw": raw, "on": skel & raw, "off": skel & ~raw, "miss": raw & (dist > miss_dist)}

    n_skel, n_raw = int(skel.sum()), int(raw.sum())
    stats = {
        "mask_px": n_raw,
        "skeleton_px": n_skel,
        "skeleton_off_mask_px": int(px["off"].sum()),
        "frac_skeleton_off_mask": px["off"].sum() / n_skel if n_skel else np.nan,
        "frac_mask_missed": px["miss"].sum() / n_raw if n_raw else np.nan,
        "mask_dist_mean": float(dist[raw].mean()) if n_raw else np.nan,
    }
    return px, stats


def draw_mask_view(mask, px):
    """マスク（灰色）に細線と取りこぼしを重ねる。"""
    img = cv2.cvtColor((mask * 0.55).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img[px["miss"]] = COL["miss"]
    img[px["on"]] = COL["on"]
    img[px["off"]] = COL["off"]
    return img


def draw_crop_view(crop, px):
    """切り抜き画像にマスク（半透明）と細線を重ねる。"""
    img = crop.copy()
    tint = np.full_like(img, COL["mask"])
    img[px["raw"]] = cv2.addWeighted(img, 1 - MASK_ALPHA, tint, MASK_ALPHA, 0)[px["raw"]]
    img[px["on"]] = COL["on"]
    img[px["off"]] = COL["off"]
    return img


def make_panel(mask, px, stats, header, s, crop=None):
    h, w = mask.shape
    up = lambda im: cv2.resize(im, (w * s, h * s), interpolation=cv2.INTER_NEAREST)
    cols = []
    if crop is not None:
        c0, c1 = up(crop), up(draw_crop_view(crop, px))
        put(c0, "center crop", (8, 20))
        put(c1, "crop + mask + skeleton", (8, 20))
        cols += [c0, c1]
    else:
        c0 = up(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
        put(c0, "mask", (8, 20))
        cols.append(c0)
    c2 = up(draw_mask_view(mask, px))
    put(c2, "mask + skeleton", (8, 20))
    put(c2, f"skeleton off mask {stats['frac_skeleton_off_mask']:.1%}  /  "
            f"mask missed {stats['frac_mask_missed']:.1%}"
        if stats["skeleton_px"] and stats["mask_px"] else "no net", (8, 40))
    cols.append(c2)

    sep = np.full((h * s, 6, 3), 255, np.uint8)
    body = np.hstack([x for c in cols for x in (c, sep)][:-1])
    top = np.full((30, body.shape[1], 3), 255, np.uint8)
    cv2.putText(top, header, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    leg = np.full((26, body.shape[1], 3), 255, np.uint8)
    x = 8
    items = ([("mask (tint)", "mask")] if crop is not None else []) + [
        ("skeleton on mask", "on"), ("skeleton off mask", "off"),
        ("mask far from skeleton", "miss")]
    for name, key in items:
        cv2.circle(leg, (x + 6, 13), 6, COL[key], -1, cv2.LINE_AA)
        cv2.putText(leg, name, (x + 16, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1,
                    cv2.LINE_AA)
        x += 22 + 8 * len(name)
    return np.vstack([top, body, leg])


def main():
    ap = argparse.ArgumentParser(description="中央切り抜き画像・網目マスク・細線化画像を重ねて動画にする")
    ap.add_argument("--mask_dir", required=True, help="U-Net の網目マスク画像ディレクトリ")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--crop_dir", default=None,
                    help="中央切り抜き画像のディレクトリ。--selection 指定時は省略可（JSON と同じ場所を使う）")
    ap.add_argument("--selection", default=None,
                    help="（任意）make_center_crops.py の crop_selection.json。載っている画像だけを使う")
    ap.add_argument("--crop_ratio", type=float, default=1.0,
                    help="切り抜き画像から取り出す中央の割合。make_center_crops.py の出力なら1.0、"
                         "BBox切り抜き画像なら0.5")
    ap.add_argument("--day_start", default="06:00")
    ap.add_argument("--day_end", default="18:00")
    ap.add_argument("--start_date", default=None, help="YYYYMMDD")
    ap.add_argument("--harvest_date", default=None, help="YYYYMMDD（この日以降を除外）")
    ap.add_argument("--step", type=int, default=1, help="N枚に1枚だけ使う（毎分のデータの間引き用）")
    ap.add_argument("--max_frames", type=int, default=0, help="0なら全フレーム（多いときは均等に間引く）")
    ap.add_argument("--threshold", type=int, default=100, help="二値化の閾値（net_graph_viz と同じ値に）")
    ap.add_argument("--miss_dist", type=float, default=6,
                    help="細線からこの距離(px)より離れたマスク画素を取りこぼしとして色付けする")
    ap.add_argument("--scale", type=int, default=1, help="描画の拡大率")
    ap.add_argument("--gif_ms", type=int, default=200, help="1フレームの表示時間(ms)。mp4のfpsにも使う")
    ap.add_argument("--gif_max_frames", type=int, default=300,
                    help="gif に入れる最大フレーム数（多いと容量・メモリが大きくなるため）")
    ap.add_argument("--video_formats", default="gif,mp4", help="出力形式（カンマ区切り: gif, mp4）")
    ap.add_argument("--save_frames", action="store_true", help="各フレームを PNG でも保存")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.save_frames:
        (out / "frames").mkdir(exist_ok=True)

    # 撮影日時 → 切り抜き画像
    items = list_images(args.mask_dir)
    crop_index = {}
    if args.selection:
        with open(args.selection) as f:
            sel = json.load(f)
        crop_dir = Path(args.crop_dir) if args.crop_dir else Path(args.selection).parent
        crop_index = {datetime.fromisoformat(im["time"]): crop_dir / im["crop"]
                      for fr in sel["frames"] for im in fr["images"]}
    elif args.crop_dir:
        crop_index = {t: p for t, p in list_images(args.crop_dir)}
    use_crop = bool(crop_index)
    if use_crop:
        n_all = len(items)
        items = [(t, p) for t, p in items if t in crop_index]
        print(f"{len(items)} / {n_all} masks have a center crop")

    paths = [ps[0] for _, ps in select_frames(items, False, [], 1, args.day_start, args.day_end,
                                              args.start_date, args.harvest_date)]
    paths = paths[::max(1, args.step)]
    if args.max_frames and len(paths) > args.max_frames:
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, args.max_frames).round().astype(int)]
    if not paths:
        raise SystemExit("対象画像がありません（ファイル名の日時・時間帯フィルタ、切り抜き画像の有無を確認）")
    print(f"{len(paths)} masks selected")

    formats = {f.strip().lower() for f in args.video_formats.split(",") if f.strip()}
    gif_idx = (set(np.linspace(0, len(paths) - 1, min(len(paths), args.gif_max_frames))
                   .round().astype(int)) if "gif" in formats else set())

    # 枚数が多くてもメモリに載せないよう、mp4 は1枚ずつ書き出す
    writer, size, gif_frames, rows, skipped = None, None, [], [], []
    for i, p in enumerate(tqdm(paths, desc="overlay")):
        mask = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            skipped.append((p.name, "マスクを読み込めない"))
            continue
        t = parse_time(p.stem)
        crop = None
        if use_crop:
            crop = center_crop_original(crop_index[t], mask.shape, args.crop_ratio)
            if crop is None:
                skipped.append((p.name, "切り抜き画像を読み込めない"))
                continue
        px, stats = analyze(mask, args.threshold, args.miss_dist)
        stats = {"time": t.strftime("%Y%m%d-%H%M%S"), "file": p.name,
                 "crop": crop_index[t].name if use_crop else "", **stats}
        rows.append(stats)
        panel = make_panel(mask, px, stats, f"{t:%Y-%m-%d %H:%M:%S}   {p.name}", args.scale, crop)
        if size is None:
            size = (panel.shape[1], panel.shape[0])
        elif (panel.shape[1], panel.shape[0]) != size:
            panel = cv2.resize(panel, size)

        if args.save_frames:
            cv2.imwrite(str(out / "frames" / f"{p.stem}.png"), panel)
        if "mp4" in formats:
            if writer is None:
                writer = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         1000 / args.gif_ms, size)
                if not writer.isOpened():
                    print(f"警告: mp4 を書き出せませんでした ({out / 'overlay.mp4'})")
                    formats.discard("mp4")
                    writer = None
            if writer is not None:
                writer.write(panel)
        if i in gif_idx:
            gif_frames.append(Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)).quantize(256))

    if writer is not None:
        writer.release()
    if gif_frames:
        gif_frames[0].save(out / "overlay.gif", save_all=True, append_images=gif_frames[1:],
                           duration=args.gif_ms, loop=0, optimize=True)
    if skipped:
        print(f"{len(skipped)} masks skipped: " + ", ".join(f"{n} ({r})" for n, r in skipped[:5]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "overlay_stats.csv", index=False)
    if len(df):
        print(f"skeleton off mask: median {df['frac_skeleton_off_mask'].median():.1%}, "
              f"mask missed: median {df['frac_mask_missed'].median():.1%}")
    print(f"done: {len(df)} frames -> {out}")


if __name__ == "__main__":
    main()
