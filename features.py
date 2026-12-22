from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from find_banana import find_banana

DATA = Path(r"C:\RipeCheck\data\banana")
OUT = Path(r"C:\RipeCheck\features.csv")


def extract_features(img):
    img = cv2.resize(img, (192, 128))
    mask = find_banana(img)
    if mask is None or cv2.countNonZero(mask) < 200:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    pix = hsv[mask > 0].astype(np.float32)
    h, s, v = pix[:, 0], pix[:, 1], pix[:, 2]
    feats = [h.mean(), s.mean(), v.mean(), h.std(), s.std(), v.std(), (v < 90).mean()]
    hist, _ = np.histogram(h, bins=12, range=(0, 180))
    feats += list(hist / hist.sum())
    return feats


if __name__ == "__main__":
    names = ["mean_h", "mean_s", "mean_v", "std_h", "std_s", "std_v", "dark_frac"]
    names += [f"hue_{i}" for i in range(12)]
    rows = []
    skipped = 0
    for folder in sorted(DATA.iterdir()):
        if not folder.is_dir():
            continue
        files = sorted(folder.glob("*.jpg"))
        print(folder.name, len(files), "photos...")
        for f in files:
            img = cv2.imread(str(f))
            feats = extract_features(img) if img is not None else None
            if feats is None:
                skipped += 1
                continue
            rows.append([folder.name, f.name] + feats)
    df = pd.DataFrame(rows, columns=["label", "file"] + names)
    df.to_csv(OUT, index=False)
    print("Saved", len(df), "rows to", OUT, "| skipped:", skipped)
    print(df.groupby("label")[["mean_h", "mean_v", "dark_frac"]].mean().round(2))