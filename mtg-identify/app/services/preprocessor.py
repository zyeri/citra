import cv2
import numpy as np


TARGET_W, TARGET_H = 336, 469
_CARD_ASPECT = TARGET_W / TARGET_H  # ~0.716


def _sort_corners(pts: np.ndarray) -> np.ndarray:
    """Sort 4 corner points into TL, TR, BR, BL order."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]   # TL: smallest sum
    rect[2] = pts[np.argmax(s)]   # BR: largest sum
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # TR: smallest diff
    rect[3] = pts[np.argmax(diff)]  # BL: largest diff
    return rect


def preprocess(image_bytes: bytes) -> tuple[np.ndarray, bool]:
    """
    Decode raw image bytes, detect card boundaries, perspective-correct to
    336×469 BGR. Returns (card_image, card_boundary_found).
    """
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")

    # Resize long edge to 1024 for consistent processing
    h, w = img.shape[:2]
    scale = 1024 / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)
    edges = cv2.Canny(blurred, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    min_area = 0.15 * h * w
    for cnt in contours[:5]:
        area = cv2.contourArea(cnt)
        if area < min_area:
            break
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4:
            continue
        pts = approx.reshape(4, 2).astype("float32")
        rect = _sort_corners(pts)
        # Verify aspect ratio is card-like
        w_top = np.linalg.norm(rect[1] - rect[0])
        w_bot = np.linalg.norm(rect[2] - rect[3])
        h_left = np.linalg.norm(rect[3] - rect[0])
        h_right = np.linalg.norm(rect[2] - rect[1])
        avg_w = (w_top + w_bot) / 2
        avg_h = (h_left + h_right) / 2
        if avg_h < 1:
            continue
        ratio = avg_w / avg_h
        if not (0.55 <= ratio <= 0.85):
            continue
        dst = np.array(
            [[0, 0], [TARGET_W - 1, 0], [TARGET_W - 1, TARGET_H - 1], [0, TARGET_H - 1]],
            dtype="float32",
        )
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(img, M, (TARGET_W, TARGET_H))
        return warped, True

    # Fallback: center crop at 90% scale, resize
    pad_h = int(h * 0.05)
    pad_w = int(w * 0.05)
    cropped = img[pad_h : h - pad_h, pad_w : w - pad_w]
    resized = cv2.resize(cropped, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
    return resized, False
