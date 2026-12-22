from pathlib import Path
import numpy as np
import tensorflow as tf

DATA = Path(r"C:\RipeCheck\data\banana")
BLACK = Path(r"C:\RipeCheck\blackbanana")
BANANA = 954


def dark_share(path):
    img = tf.io.decode_image(tf.io.read_file(str(path)), channels=3,
                             expand_animations=False)
    img = tf.image.resize(img, (224, 224)).numpy()
    v = img.max(axis=2)
    mn = img.min(axis=2)
    s = np.where(v > 0, (v - mn) * 255 / np.maximum(v, 1), 0)
    foreground = (s > 60) | (v < 90)      # not the light background
    dark = v < 60                          # nearly black
    return dark.sum() / max(foreground.sum(), 1)


print("Share of banana pixels that are nearly black")
print("(percentiles over each group; higher = blacker)")
print("group        photos   median   90th    99th     max")
for name in ["Unripe", "Half_Ripe", "Ripe", "Overripe"]:
    files = sorted((DATA / name).glob("*.jpg"))
    vals = np.array([dark_share(f) for f in files])
    p = np.percentile(vals, [50, 90, 99, 100])
    print(f"{name:<12} {len(files):<8} " + "  ".join(f"{x:5.2f} " for x in p))

black_files = [f for f in BLACK.glob("*")
               if f.suffix.lower() in (".jpg", ".jpeg", ".png")] if BLACK.exists() else []
if black_files:
    base = tf.keras.applications.MobileNetV2(weights="imagenet")
    print()
    print("BLACK BANANA PHOTOS   dark share   gate banana score")
    for f in black_files:
        img = tf.io.decode_image(tf.io.read_file(str(f)), channels=3,
                                 expand_animations=False)
        img = tf.image.resize(img, (224, 224))
        x = tf.keras.applications.mobilenet_v2.preprocess_input(img[None])
        gate = base.predict(x, verbose=0)[0][BANANA]
        print(f"{f.name[:22]:<22} {dark_share(f):8.2f} {gate:14.3f}")
else:
    print("No photos found in C:\\RipeCheck\\blackbanana")