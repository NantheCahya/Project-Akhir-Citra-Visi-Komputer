from pathlib import Path
import cv2, numpy as np


def predict_image(data, weights, conf=0.25):
    p = Path(weights)
    if not p.exists():
        raise FileNotFoundError(f"Weights tidak ditemukan: {p.resolve()}")
    from ultralytics import YOLO

    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("Gambar tidak dapat dibaca")
    r = YOLO(str(p)).predict(source=im, conf=conf, verbose=False)[0]
    counts = {}
    if r.boxes is not None:
        for i in r.boxes.cls.tolist():
            n = r.names[int(i)]
            counts[n] = counts.get(n, 0) + 1
    return cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB), counts
