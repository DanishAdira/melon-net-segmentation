"""時系列の対象ファイルの選択。ディレクトリ内の画像から、ファイル名の撮影日時で目標時刻ごとに1枚選ぶ。
  指定時刻（毎日）: 「12:00」「9:00, 13:00, 17:00」のように時刻を指定し、毎日その時刻の画像を使う
  一定間隔        : 開始〜終了の時間帯を一定間隔（例: 60 分 = 毎時）で区切った時刻の画像を使う
どちらも、目標時刻に最も近い画像を「許容幅」（± 分）の中から1枚選ぶ。なければその時刻は欠損。
"""

import bisect
import re
from datetime import datetime, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import InputError
from .naming import parse_time

MODES = ["指定時刻（毎日）", "一定間隔"]


def parse_clock(s):
    """'12:00' / '9:30' / '1200' / '9' を (時, 分) にする。"""
    s = s.strip()
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", s) or re.fullmatch(r"(\d{1,2})(\d{2})", s)
    h, mi = (int(m.group(1)), int(m.group(2))) if m else (int(s), 0) if s.isdigit() else (-1, -1)
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        raise InputError(f"時刻を読めません: '{s}'（例: 12:00）")
    return h, mi


def parse_date(s, label):
    s = str(s or "").strip()
    if not s:
        return None
    try:
        return datetime.strptime(s.replace("-", "").replace("/", ""), "%Y%m%d")
    except ValueError:
        raise InputError(f"{label}を読めません: '{s}'（例: 20260218）")


def list_candidates(src_dir, pattern, recursive):
    """ディレクトリ内でパターンに合い、ファイル名から撮影日時を読める画像を [(日時, パス)] で返す。"""
    d = Path(str(src_dir or "").strip()).expanduser()
    if not str(src_dir or "").strip() or not d.is_dir():
        raise InputError(f"ディレクトリが見つかりません: {d}")
    pattern = str(pattern or "").strip() or "*"
    files = [p for p in (d.rglob(pattern) if recursive else d.glob(pattern)) if p.is_file()]
    items = sorted((t, p) for p in files if (t := parse_time(p.stem)) is not None)
    return items, len(files) - len(items)


def make_targets(items, mode, times_text, interval, range_start, range_end, start_date, end_date):
    """撮影日がある日ごとに、目標時刻を作る。"""
    if mode == MODES[0]:
        clocks = [parse_clock(c) for c in re.split(r"[,、\s]+", str(times_text or "")) if c]
        if not clocks:
            raise InputError("時刻を1つ以上入力してください（例: 12:00 または 9:00, 13:00）")
    else:
        if not interval or interval < 1:
            raise InputError("間隔は 1 分以上にしてください")
        (h0, m0), (h1, m1) = parse_clock(range_start), parse_clock(range_end)
        clocks = [divmod(x, 60) for x in range(h0 * 60 + m0, h1 * 60 + m1 + 1, int(interval))]
        if not clocks:
            raise InputError("時間帯の終了は開始より後にしてください")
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
        raise InputError(f"パターン '{pattern}' に合い、ファイル名から撮影日時を読める画像がありません")
    targets = make_targets(items, mode, times_text, float(interval or 0), range_start, range_end,
                           parse_date(start_date, "開始日"), parse_date(end_date, "終了日"))
    if not targets:
        raise InputError("指定した期間に画像がありません")
    rows = select_files(items, targets, float(window or 0))
    n_ok = sum(r["status"] == "対象" for r in rows)
    msg = (f"候補 {len(items)} 枚（撮影日時を読めないファイル {n_bad} 枚は除外）、"
           f"目標時刻 {len(targets)} 点のうち **{n_ok} 点** が対象")
    return rows, msg


def preview_selection(*args):
    rows, msg = gather(*args)
    return msg, selection_table(rows)
