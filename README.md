# ripecheck-banana-ripeness-app
Android app that checks whether a banana is ready to eat. It classifies Unripe, Half-ripe, Ripe or Overripe from a photo, using on-device TensorFlow Lite, and rejects non-banana and rotten photos.
# RipeCheck: Is my banana ready to eat?

An Android app that looks at a photo of a banana and says whether it is
**Unripe, Half-ripe, Ripe or Overripe**, with a short eating tip. It also
rejects photos that are not bananas and warns when a banana is too black to eat.

Computer Vision lab project (Python + OpenCV + TensorFlow Lite + Kotlin).

## How it works

1. **Gate check:** a MobileNetV2 (ImageNet) model checks "is this a banana?".
   Non-banana photos show "Not a banana".
2. **Rotten check:** if almost all of the banana is nearly black, the app shows
   "Not eatable" and tells the user to check the banana themselves.
3. **Ripeness model:** a fine-tuned MobileNetV2 classifies the 4 stages on the phone,
   with no internet needed.

## Results (294 unseen test photos, 70/15/15 split)

| Method | Test accuracy |
|---|---|
| Baseline 1: always guess "Ripe" | 31.3% |
| Baseline 2: average-hue rule | 56.1% |
| **SVM on colour features (OpenCV cut-out + HSV features)** | **76.9%** |
| Phone model (MobileNetV2, fine-tuned) | 72.4% |
| Phone model after TensorFlow Lite conversion | 72.8% |

Most mistakes are between neighbouring stages (for example Half-ripe vs Ripe).
The confusion matrix is in `confusion_matrix.png`.

## Dataset

BananaID, 1,960 labelled photos (Unripe 408, Half-ripe 488, Ripe 616, Overripe 448):
https://data.mendeley.com/datasets/h6n5srjjyw

The photos are **not included** in this repository. Please check the dataset's
licence on that page before reusing it.

## Project structure

| Path | What it is |
|---|---|
| `find_banana.py` | Cuts the banana out of the photo using HSV colour |
| `features.py` | Turns each cut-out into 19 colour numbers |
| `train.py` | Splits the data, runs both baselines, trains the SVM |
| `train_phone.py` | Trains the phone model (MobileNetV2 fine-tuning) |
| `convert_tflite.py` | Converts the phone model to `ripecheck.tflite` |
| `gate_test.py`, `dark_test.py` | Tests for the "not a banana" and "not eatable" rules |
| `app/` | The Android app (Kotlin, Jetpack Compose) |
| `app/src/main/assets/` | `ripecheck.tflite`, `gate.tflite`, `labels.txt` |

## Run the Python part

```
python -m venv venv
venv\Scripts\activate
pip install opencv-python numpy scikit-learn pandas matplotlib joblib pillow tensorflow
```

Download the BananaID photos into `data/banana/<stage>/`, then run
`features.py`, `train.py` and `train_phone.py`.

## Run the Android app

Open the project in Android Studio, connect an Android phone with USB debugging
turned on, and press Run.

## Limitations

- Works best with one banana on a plain, light background.
- The "Not eatable" rule is a simple colour check. It cannot see mould and is
  **not a food-safety test**.
- The rules for "not a banana" and "not eatable" were tuned on a small number of
  test photos, so some lookalikes or unusual bananas may be wrong.

## Author

Taha Hassan, Computer Vision lab.
