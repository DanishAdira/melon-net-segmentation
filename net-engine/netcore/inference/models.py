"""モデルの読み込み。ModelStore は最初に使うときに YOLO と U-Net を読み込み、以降は使い回す。
ultralytics は import 時に cv2.setNumThreads(0) などプロセス全体の設定を変えるので、元のスクリプト
（make_mask.py 経由で起動時に import していた）と同じく、モジュールの読み込み時（= アプリの起動時、
メインスレッド）に import する。gradio のワーカースレッドで初めて import しないようにするため。
"""

import torch
from ultralytics import YOLO

from models import create_model   # net-engine/models（学習と共有）


def load_unet(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_model = create_model({"name": "UNet", "encoder_name": "resnet34", "encoder_weights": "imagenet"})
    net_model.load_state_dict(torch.load(model_path, map_location=device)["model_state_dict"])
    return net_model.to(device).eval(), device


class ModelStore:
    """YOLO と U-Net を最初に使うときに読み込んで保持する。get() は {"yolo", "unet", "device"} を返す。"""

    def __init__(self, model_path, yolo_path):
        self.model_path, self.yolo_path = str(model_path), str(yolo_path)
        self._models = {}

    def get(self):
        if not self._models:
            self._models["yolo"] = YOLO(self.yolo_path)
            self._models["unet"], self._models["device"] = load_unet(self.model_path)
        return self._models
