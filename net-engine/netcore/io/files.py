"""画像の読み込みと、結果の保存（撮影日時での振り分け・累積 CSV への追記）。
"""

import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from .naming import out_name, parse_time

# 保存先の構成（撮影日時はファイル名の YYYYMMDD-HHMM から読む）
SAVE_LAYOUTS = ["年/月", "年/月/種類別", "年/月/画像ごと"]
UNKNOWN_DATE_DIR = "unknown_date"


def read_bgr(path):
    img = cv2.imread(str(path))
    if img is None:   # 途中で切れた jpg など
        img = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def save_dated(files, src, prefix, save_dir, layout):
    """files: [(種類, パス)] を、入力ファイル名の撮影日時で save_dir/YYYY/MM 以下に振り分けてコピーする。
      年/月          : save_dir/YYYY/MM/ファイル
      年/月/種類別    : save_dir/YYYY/MM/{crop,mask,skeleton,...}/ファイル（バッチ処理の出力と同じ分け方）
      年/月/画像ごと  : save_dir/YYYY/MM/{prefix}_{元のファイル名}/ファイル
    撮影日時を読めないファイル名は save_dir/unknown_date 以下に保存する。返り値: (保存先, 日時を読めたか)"""
    t = parse_time(src.stem)
    base = Path(save_dir).expanduser() / (Path(f"{t:%Y}", f"{t:%m}") if t else Path(UNKNOWN_DATE_DIR))
    for tag, f in files:
        if layout == "年/月/種類別":
            d = base / tag
        elif layout == "年/月/画像ごと":
            d = base / out_name(src, prefix, "")
        else:
            d = base
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, d / f.name)
    return base, t is not None


def append_csv(path, new, src_names, lo, hi):
    """累積 CSV に追記する。同じ画像・同じ eps_lo / eps_hi の古い行は置き換える。
    src_names: 画像のファイル名（1つなら文字列、複数ならリスト）"""
    names = [src_names] if isinstance(src_names, str) else list(src_names)
    if path.exists():
        try:
            old = pd.read_csv(path)
        except pd.errors.EmptyDataError:   # 候補が1つもなかったときの空のファイル
            old = pd.DataFrame()
        if len(old):
            same = old["file"].isin(names) & np.isclose(old["amb_eps_lo"], lo) & \
                   np.isclose(old["amb_eps_hi"], hi)
            new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(path, index=False)
