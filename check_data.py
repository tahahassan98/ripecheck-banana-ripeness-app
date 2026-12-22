from pathlib import Path
import cv2

DATA = Path(r"C:\RipeCheck\data\banana")

total = 0
for folder in sorted(DATA.iterdir()):
    if not folder.is_dir():
        continue
    files = [f for f in folder.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
    unreadable = 0
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            unreadable += 1
    total += len(files)
    print(f"{folder.name}: {len(files)} photos, {unreadable} unreadable")

print("Total photos:", total)