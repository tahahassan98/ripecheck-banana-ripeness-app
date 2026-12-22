from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

DATA = Path(r"C:\RipeCheck\data\banana")
ORDER = ["Unripe", "Half_Ripe", "Ripe", "Overripe"]
OUT = Path(r"C:\RipeCheck\ripecheck.tflite")

# 1. Convert
model = tf.keras.models.load_model(r"C:\RipeCheck\phone_model.keras")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
OUT.write_bytes(converter.convert())
Path(r"C:\RipeCheck\labels.txt").write_text("\n".join(ORDER))
print("Saved ripecheck.tflite:", round(OUT.stat().st_size / 1e6, 1), "MB")

# 2. Re-test the converted model on the same 294 test photos
paths, labels = [], []
for i, name in enumerate(ORDER):
    for f in sorted((DATA / name).glob("*.jpg")):
        paths.append(str(f))
        labels.append(i)
paths, labels = np.array(paths), np.array(labels)
_, p_rest, _, y_rest = train_test_split(
    paths, labels, test_size=0.30, stratify=labels, random_state=42)
_, p_test, _, y_test = train_test_split(
    p_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=42)

interp = tf.lite.Interpreter(model_path=str(OUT))
interp.allocate_tensors()
inp = interp.get_input_details()[0]
out = interp.get_output_details()[0]
print("Input shape:", inp["shape"], "| type:", inp["dtype"].__name__)

correct = 0
for p, y in zip(p_test, y_test):
    img = tf.io.decode_jpeg(tf.io.read_file(p), channels=3)
    img = tf.image.resize(img, (224, 224)).numpy().astype(np.float32)[None]
    interp.set_tensor(inp["index"], img)
    interp.invoke()
    correct += int(np.argmax(interp.get_tensor(out["index"])) == y)
print("TFLITE TEST ACCURACY:", round(correct / len(y_test), 3), "(was 0.724)")