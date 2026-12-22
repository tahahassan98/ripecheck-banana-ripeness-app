from pathlib import Path
import numpy as np
import tensorflow as tf

DATA = Path(r"C:\RipeCheck\data\banana")
OTHER = Path(r"C:\RipeCheck\nonbanana")
BANANA = 954  # position of "banana" in the 1000 ImageNet classes

# Gate model: takes raw 0-255 pixels, like the ripeness model does
base = tf.keras.applications.MobileNetV2(weights="imagenet")
inp = tf.keras.Input(shape=(224, 224, 3))
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)
model = tf.keras.Model(inp, base(x))

# Save it for Android
converter = tf.lite.TFLiteConverter.from_keras_model(model)
Path(r"C:\RipeCheck\gate.tflite").write_bytes(converter.convert())
print("Saved gate.tflite")


def banana_scores(files):
    scores = []
    for i in range(0, len(files), 32):
        batch = []
        for f in files[i:i + 32]:
            img = tf.io.decode_image(tf.io.read_file(str(f)), channels=3,
                                     expand_animations=False)
            batch.append(tf.image.resize(img, (224, 224)))
        probs = model.predict(tf.stack(batch), verbose=0)
        scores += list(probs[:, BANANA])
    return np.array(scores)


groups = {}
for name in ["Unripe", "Half_Ripe", "Ripe", "Overripe"]:
    files = sorted((DATA / name).glob("*.jpg"))[::5]
    groups[name] = banana_scores(files)

other_files = []
if OTHER.exists():
    other_files = [f for f in OTHER.glob("*")
                   if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
if other_files:
    groups["NOT banana"] = banana_scores(other_files)

cuts = [0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
print()
print("Share of photos the gate would ACCEPT as a banana")
print("threshold:   " + "".join(f"{c:<8}" for c in cuts))
for name, s in groups.items():
    print(name.ljust(13) + "".join(f"{(s >= c).mean() * 100:4.0f}%   " for c in cuts))
print("Non-banana photos tested:", len(other_files))