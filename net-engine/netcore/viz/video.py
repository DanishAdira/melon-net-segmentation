"""動画のフレーム（パネルを横に並べて見出しを付ける）と動画の書き出し。
"""

import shutil
import subprocess

import cv2
import numpy as np

from .draw import put

HEADER_H = 52
GAP = 4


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
