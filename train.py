import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

ORDER = ["Unripe", "Half_Ripe", "Ripe", "Overripe"]

df = pd.read_csv(r"C:\RipeCheck\features.csv")
FEATURES = [c for c in df.columns if c not in ("label", "file")]

# 70 / 15 / 15 split, same class mix in each part
train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=42)
print("Train:", len(train), "| Validation:", len(val), "| Test:", len(test))

# Baseline 1: always guess "Ripe"
base1 = accuracy_score(test["label"], ["Ripe"] * len(test))

# Baseline 2: simple rule using only the average hue (closest class average)
hue_means = train.groupby("label")["mean_h"].mean()
rule_pred = test["mean_h"].apply(lambda x: (hue_means - x).abs().idxmin())
base2 = accuracy_score(test["label"], rule_pred)

# SVM: try three settings on the validation set, keep the best
best_model, best_val, best_c = None, -1, None
for c in [1, 10, 100]:
    model = make_pipeline(StandardScaler(),
                          SVC(kernel="rbf", C=c, gamma="scale", probability=True, random_state=42))
    model.fit(train[FEATURES], train["label"])
    val_acc = accuracy_score(val["label"], model.predict(val[FEATURES]))
    print(f"SVM C={c}: validation accuracy {val_acc:.3f}")
    if val_acc > best_val:
        best_model, best_val, best_c = model, val_acc, c

# Final check on the test photos (never used for choosing anything)
test_pred = best_model.predict(test[FEATURES])
svm_acc = accuracy_score(test["label"], test_pred)

print()
print("TEST RESULTS")
print(f"Baseline 1 (always Ripe):   {base1:.3f}")
print(f"Baseline 2 (hue rule):      {base2:.3f}")
print(f"SVM (C={best_c}):             {svm_acc:.3f}")

cm = confusion_matrix(test["label"], test_pred, labels=ORDER)
print()
print("Confusion matrix (rows = real stage, columns = predicted):")
print(pd.DataFrame(cm, index=ORDER, columns=ORDER))

# Save the confusion matrix picture
fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm, cmap="YlOrBr")
ax.set_xticks(range(4)); ax.set_xticklabels(ORDER, rotation=30)
ax.set_yticks(range(4)); ax.set_yticklabels(ORDER)
for i in range(4):
    for j in range(4):
        ax.text(j, i, cm[i, j], ha="center", va="center")
ax.set_xlabel("Predicted"); ax.set_ylabel("Real")
ax.set_title(f"RipeCheck test accuracy {svm_acc:.1%}")
plt.tight_layout()
plt.savefig(r"C:\RipeCheck\confusion_matrix.png", dpi=150)

# Save the trained model
joblib.dump({"model": best_model, "features": FEATURES, "classes": ORDER},
            r"C:\RipeCheck\model.joblib")
print()
print("Saved model.joblib and confusion_matrix.png")