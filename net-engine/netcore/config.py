"""パスと既定値。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # リポジトリの直下
ENGINE_DIR = ROOT / "net-engine"
DEFAULT_MODEL_PATH = ENGINE_DIR / "models" / "best_model.pth"   # U-Net の学習済みモデル
YOLO_PATH = str(ENGINE_DIR / "yolo-seg.pt")                      # YOLO（セグメンテーション版）
