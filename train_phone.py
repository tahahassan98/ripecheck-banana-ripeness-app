from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

DATA = Path(r"C:\RipeCheck\data\banana")
ORDER = ["Unripe", "Half_Ripe", "Ripe", "Overripe"]
SIZE = 224

paths, labels = [], []
for i, name in enumerate(ORDER):
    for f in sorted((DATA / name).glob("*.jpg")):
        paths.append(str(f))
        labels.append(i)
paths = np.array(paths)
labels = np.array(labels)

p_train, p_rest, y_train, y_rest = train_test_split(
    paths, labels, test_size=0.30, stratify=labels, random_state=42)
p_val, p_test, y_val, y_test = train_test_split(
    p_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=42)
print("Train:", len(p_train), "| Validation:", len(p_val), "| Test:", len(p_test))


def load(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (SIZE, SIZE))
    return img, label


def make_ds(p, y, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((p, y))
    if shuffle:
        ds = ds.shuffle(len(p), seed=42)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    return ds


augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomBrightness(0.15),
])

train_ds = make_ds(p_train, y_train, shuffle=True)
train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y))
train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = make_ds(p_val, y_val).prefetch(tf.data.AUTOTUNE)
test_ds = make_ds(p_test, y_test).prefetch(tf.data.AUTOTUNE)

base = tf.keras.applications.MobileNetV2(
    input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet")
base.trainable = False

inputs = tf.keras.Input(shape=(SIZE, SIZE, 3))
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(4, activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

# STAGE 1: train only the new output layer
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
stop1 = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy", patience=3, restore_best_weights=True)
print("STAGE 1: training the output layer")
model.fit(train_ds, validation_data=val_ds, epochs=12, callbacks=[stop1], verbose=2)

# STAGE 2: fine-tune the top part of MobileNetV2 with a tiny learning rate
base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
stop2 = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy", patience=4, restore_best_weights=True)
print("STAGE 2: fine-tuning")
model.fit(train_ds, validation_data=val_ds, epochs=15, callbacks=[stop2], verbose=2)

test_loss, test_acc = model.evaluate(test_ds, verbose=0)
pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
cm = confusion_matrix(y_test, pred, labels=[0, 1, 2, 3])

print()
print("PHONE MODEL TEST ACCURACY:", round(test_acc, 3))
print("(SVM was 0.769, first phone model was 0.718)")
print("Confusion matrix (rows = real stage, columns = predicted):")
print(pd.DataFrame(cm, index=ORDER, columns=ORDER))

model.save(r"C:\RipeCheck\phone_model.keras")
print("Saved phone_model.keras")