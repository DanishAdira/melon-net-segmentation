"""YOLO の BBox による果実の切り抜き（固定の BBox。追跡版の切り抜きは netcore.tracking.warp）。
"""




def crop_bbox(image, xyxyn):
    """make_mask と同じ: 正規化BBoxを画素座標に直し、int で切り捨てて切り抜く。"""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = xyxyn[0] * w, xyxyn[1] * h, xyxyn[2] * w, xyxyn[3] * h
    return image[int(y1):int(y2), int(x1):int(x2)]


def center_crop(image, ratio=0.5):
    """切り抜き画像の中央 ratio を取り出す（ratio=0.5 なら 25%〜75%）。ratio>=1 ならそのまま。"""
    if ratio >= 1:
        return image
    oh, ow = image.shape[:2]
    m = (1 - ratio) / 2
    return image[int(oh * m):int(oh * (1 - m)), int(ow * m):int(ow * (1 - m))]


def detect_bbox(melon_model, img_path, conf):
    result = melon_model(str(img_path), verbose=False)[0]
    if result.boxes is None or len(result.boxes) == 0:
        return None
    if conf > 0 and float(result.boxes.conf[0]) < conf:
        return None
    return result.boxes.xyxyn[0].cpu().numpy()
