from pathlib import Path
import cv2

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(root, split):
    p = Path(root) / "images" / split
    return (
        sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in EXT)
        if p.exists()
        else []
    )


def dataset_summary(root):
    counts = {s: len(list_images(root, s)) for s in ["train", "val", "test"]}
    counts["total"] = sum(counts.values())
    return counts


def load_image_with_labels(path, root, split):
    import cv2

    p = Path(path)
    im = cv2.imread(str(p))
    if im is None:
        raise ValueError(f"Tidak dapat membaca {p}")
    h, w = im.shape[:2]
    label = Path(root) / "labels" / split / (p.stem + ".txt")
    if label.exists():
        for line in label.read_text(encoding="utf-8").splitlines():
            a = line.split()
            if len(a) != 5:
                continue
            try:
                cls, xc, yc, bw, bh = map(float, a)
                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)
                cv2.rectangle(im, (x1, y1), (x2, y2), (40, 220, 40), 2)
                cv2.putText(
                    im,
                    str(int(cls)),
                    (max(0, x1), max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (40, 220, 40),
                    2,
                )
            except ValueError:
                pass
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
