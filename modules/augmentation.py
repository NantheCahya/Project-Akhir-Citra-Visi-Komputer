import cv2


def make_augmentation_preview(rgb, method):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    out = [("Original", rgb)]
    if method in ("Horizontal Flip", "Combined"):
        out.append(
            ("Horizontal Flip", cv2.cvtColor(cv2.flip(bgr, 1), cv2.COLOR_BGR2RGB))
        )
    if method in ("Brightness & Contrast", "Combined"):
        adj = cv2.convertScaleAbs(bgr, alpha=1.25, beta=25)
        out.append(("Brightness & Contrast", cv2.cvtColor(adj, cv2.COLOR_BGR2RGB)))
    if method == "Combined":
        out.append(
            (
                "Combined",
                cv2.cvtColor(
                    cv2.convertScaleAbs(cv2.flip(bgr, 1), alpha=1.25, beta=25),
                    cv2.COLOR_BGR2RGB,
                ),
            )
        )
    return out
