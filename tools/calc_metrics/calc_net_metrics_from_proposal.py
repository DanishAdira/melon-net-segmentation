"""
影除去パイプラインの出力マスク画像から各種指標を計算する。

入力ディレクトリ構造(例):
  /path/to/_result_raw/20260815/pr_I_0060.png
  /path/to/_result_raw/20260815/pr_I_0061.png
  ...
  /path/to/_result_raw/20260816/pr_I_0060.png
  ...

ファイル名の数値 i (例: 0060) と撮影パラメータから時刻を算出する:
  時刻 = base_time + (i - 1) * frame_interval_min [分]

例: base_time=07:00, frame_interval_min=5 なら
  pr_I_0060.png -> 07:00 + 59 * 5分 = 11:55
  pr_I_0061.png -> 07:00 + 60 * 5分 = 12:00
"""

import argparse
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import cv2


from tqdm import tqdm

# 既存プログラムから流用する指標計算モジュール
from calc_net_metrics import (
    binarize_image,
    thin_image,
    calculate_branch_points,
    calculate_orientation_metrics,
    calculate_overall_density,
)


# ---------- パス解析 ----------

DATE_DIR_RE = re.compile(r"^(\d{8})$")
FRAME_FILE_RE = re.compile(r"^pr_[A-Z]_(\d+)\.png$")


def list_date_dirs(src_dir: Path):
    """src_dir 直下の 8桁日付サブディレクトリを並べて返す"""
    date_dirs = []
    for p in sorted(src_dir.iterdir()):
        if not p.is_dir():
            continue
        m = DATE_DIR_RE.match(p.name)
        if m:
            date_dirs.append(p)
    return date_dirs


def list_mask_files(date_dir: Path, prefix: str):
    """date_dir 内の pr_<prefix>_*.png を index 昇順で返す"""
    pattern = f"pr_{prefix}_*.png"
    files = []
    for p in sorted(date_dir.glob(pattern)):
        m = FRAME_FILE_RE.match(p.name)
        if m:
            idx = int(m.group(1))
            files.append((idx, p))
    files.sort(key=lambda x: x[0])
    return files


# ---------- 時刻計算 ----------

def index_to_time(idx: int, base_time: datetime, frame_interval_min: int) -> datetime:
    """ファイル名の index から中身の撮影時刻を算出"""
    return base_time + timedelta(minutes=(idx - 1) * frame_interval_min)


def parse_hhmm(s: str) -> tuple[int, int]:
    """'07:00' -> (7, 0)"""
    h, m = s.split(":")
    return int(h), int(m)


# ---------- 指標算出 ----------

def process_one_image(image_path: Path):
    """1枚のマスク画像から指標を算出"""
    mask = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None

    binary = binarize_image(mask)
    skelton = thin_image(binary)

    density = calculate_overall_density(binary)
    branch_points = calculate_branch_points(skelton)
    v_comp, h_comp, _ = calculate_orientation_metrics(skelton)

    # 元プログラムに合わせて V/H の割付と比を揃える
    # (元プログラムは v_component と h_component の名前と中身を入れ替えて保存している
    #  ように見える: row_data["v_component"] = h_comp, row_data["h_component"] = v_comp)
    # ここでは元プログラムの挙動をそのまま踏襲する
    return {
        "overall_density": density,
        "branch_points": branch_points,
        "v_component": h_comp,
        "h_component": v_comp,
        "vh_ratio": h_comp / v_comp if v_comp != 0 else np.nan,
    }


# ---------- メイン処理 ----------

def collect_rows(
    src_dir: Path,
    prefix: str,
    melon_id: str,
    base_time_str: str,
    frame_interval_min: int,
    pollination_dt: datetime | None,
) -> list[dict]:
    """src_dir 配下の全日×全フレームを処理して行データを返す"""
    base_h, base_m = parse_hhmm(base_time_str)

    date_dirs = list_date_dirs(src_dir)
    if not date_dirs:
        print(f"[WARN] no date subdirectories under {src_dir}")
        return []

    rows = []
    for date_dir in date_dirs:
        date_str = date_dir.name  # "20260815"
        date_dt = datetime.strptime(date_str, "%Y%m%d")
        base_time = date_dt.replace(hour=base_h, minute=base_m)

        files = list_mask_files(date_dir, prefix)
        if not files:
            print(f"[WARN] no pr_{prefix}_*.png in {date_dir}")
            continue

        print(f"[{date_str}] {len(files)} frames")
        for idx, path in tqdm(files, desc=date_str, leave=False):
            metrics = process_one_image(path)
            if metrics is None:
                print(f"[WARN] cv2.imread failed: {path}")
                continue

            t = index_to_time(idx, base_time, frame_interval_min)
            days_after = (date_dt - pollination_dt).days if pollination_dt else np.nan

            source_file = f"{date_str}/{path.stem}"

            row = {
                "melon": melon_id,
                "source": prefix,
                "date": date_str,
                "time": t.strftime("%Y%m%d-%H%M"),
                "frame_index": idx,
                "days_after_pollination": days_after,
                "source_file": source_file,
                **metrics,
            }
            rows.append(row)

    return rows


def main():
    ap = argparse.ArgumentParser(
        description="影除去パイプラインの出力マスク画像から指標を算出してCSVに保存"
    )
    ap.add_argument("--src_dir", type=str, required=True,
                    help="日付サブディレクトリの親(例: .../_pinode45_HDR1/_result_raw)")
    ap.add_argument("--output_path", type=str, required=True,
                    help="出力CSVのパス")
    ap.add_argument("--melon_id", type=str, required=True,
                    help="個体ID")
    ap.add_argument("--prefix", type=str, default="I", choices=["I", "R", "S"],
                    help="対象ファイルの種類 (pr_<prefix>_*.png)。既定: I")
    ap.add_argument("--base_time", type=str, default="07:00",
                    help="入力フレームの先頭時刻 HH:MM (既定: 07:00)")
    ap.add_argument("--frame_interval_min", type=int, default=5,
                    help="撮影間隔(分) (既定: 5)")
    ap.add_argument("--pollination_date", type=str, default=None,
                    help="交配日 YYYYMMDD (指定で days_after_pollination を計算)")
    args = ap.parse_args()

    src_dir = Path(args.src_dir).resolve()
    if not src_dir.is_dir():
        raise SystemExit(f"src_dir not found: {src_dir}")

    pollination_dt = None
    if args.pollination_date:
        pollination_dt = datetime.strptime(args.pollination_date, "%Y%m%d")

    print(f"src_dir:           {src_dir}")
    print(f"output_path:       {args.output_path}")
    print(f"melon_id:          {args.melon_id}")
    print(f"prefix:            pr_{args.prefix}_*.png")
    print(f"base_time:         {args.base_time}")
    print(f"frame_interval:    {args.frame_interval_min} min")
    print(f"pollination_date:  {args.pollination_date}")

    rows = collect_rows(
        src_dir=src_dir,
        prefix=args.prefix,
        melon_id=args.melon_id,
        base_time_str=args.base_time,
        frame_interval_min=args.frame_interval_min,
        pollination_dt=pollination_dt,
    )

    if not rows:
        print("No rows to save.")
        return

    columns = [
        "melon", "source", "date", "time", "frame_index",
        "source_file",
        "days_after_pollination",
        "overall_density", "branch_points",
        "v_component", "h_component", "vh_ratio",
    ]
    df = pd.DataFrame(rows, columns=columns)
    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()