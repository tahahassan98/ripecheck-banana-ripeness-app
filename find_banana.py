from pathlib import Path
import cv2
import numpy as np
import os

DATA = Path(r"C:\RipeCheck\data\banana")


def find_banana(img):
    """Returns a black-and-white mask: white = banana, black = background."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = cv2.inRange(hsv[:, :, 2], 0, 90)
    mask = cv2.bitwise_or(mask, dark)
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [biggest], -1, 255, -1)
    return clean


if __name__ == "__main__":
    rows = []
    for folder in sorted(DATA.iterdir()):
        if not folder.is_dir():
            continue
        files = sorted(folder.glob("*.jpg"))[:2]
        cells = []
        for f in files:
            img = cv2.resize(cv2.imread(str(f)), (192, 128))
            mask = find_banana(img)
            if mask is None:
                mask = np.zeros((128, 192), np.uint8)
            cutout = cv2.bitwise_and(img, img, mask=mask)
            cells += [img, cutout]
        row = np.hstack(cells)
        cv2.putText(row, folder.name, (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 0, 255), 2)
        rows.append(row)

    out = r"C:\RipeCheck\preview.png"
    cv2.imwrite(out, np.vstack(rows))
    print("Saved:", out)
    os.startfile(out)