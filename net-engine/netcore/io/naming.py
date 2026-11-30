"""ファイル名の規約: 撮影日時の読み取り・個体ID・保存ファイル名。
"""

from datetime import datetime


def parse_time(stem: str):
    """ファイル名から YYYYMMDD-HHMMSS / YYYYMMDD-HHMM を読む。
    桁数で書式を決める。'%H%M%S' を先に試すと、strptime が '1150' を 11:05:00 と
    桁を区切り直して誤って解釈するため（秒なしのファイル名で分がずれる）。"""
    fmts = {15: "%Y%m%d-%H%M%S", 13: "%Y%m%d-%H%M"}
    for part in reversed(stem.split("_")):
        fmt = fmts.get(len(part))
        if fmt is None:
            continue
        try:
            return datetime.strptime(part, fmt)
        except ValueError:
            continue
    return None


def individual_id(src):
    """ファイル名から撮影日時の部分を除いたものを個体IDとする
    （例: 22-27_01_HDR_20260218-1000 → 22-27_01_HDR）。"""
    parts = src.stem.split("_")
    keep = [s for s in parts if parse_time(s) is None]
    return "_".join(keep) or src.stem


def out_name(img_path, prefix, ext):
    """マスク側の命名規則（make_mask.mask_name）に合わせる。
    rt_ で始まるファイルは rt_ を '{prefix}_' に置換し、
    それ以外は元のファイル名を削らずに先頭へ '{prefix}_' を付与する。
    """
    stem = img_path.stem
    if stem.startswith("rt_"):
        stem = stem[len("rt_"):]
    return f"{prefix}_{stem}{ext}"
