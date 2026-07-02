"""
Standalone evaluation script -- not part of the Streamlit app.

Trains the classifier on the training split only (never on the split
being measured), then reports accuracy, per-class precision/recall/F1,
macro-F1, and a confusion matrix against a genuinely held-out set.

Usage:
    python evaluate.py

If data/healthver_test.csv exists, it is used as the held-out set and
the model is trained on train + dev combined (matching what the app
does, since dev was never used for evaluation in that case).

If no test.csv is present, the dev set is used as a stand-in held-out
set instead, and the model is trained on the train split only -- so
dev genuinely stays unseen during training for this evaluation run.
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from preprocessing import load_dataset
from classification import ClaimClassifier

TRAIN_PATH = "data/healthver_train.csv"
DEV_PATH = "data/healthver_dev.csv"
TEST_PATH = "data/healthver_test.csv"


def main():
    train_df = load_dataset(TRAIN_PATH)
    dev_df = load_dataset(DEV_PATH)

    if os.path.exists(TEST_PATH):
        eval_df = load_dataset(TEST_PATH)
        eval_name = "test"
        fit_df = pd.concat([train_df, dev_df], ignore_index=True)
        print(f"Found {TEST_PATH} -- training on train+dev, evaluating on test ({len(eval_df)} rows).")
    else:
        eval_df = dev_df
        eval_name = "dev"
        fit_df = train_df
        print(f"No {TEST_PATH} found -- training on train only, evaluating on dev ({len(eval_df)} rows) instead.")

    print(f"Training on {len(fit_df)} rows...")
    start = time.time()

    classifier = ClaimClassifier()
    classifier.fit(fit_df)

    print(f"Training complete in {round(time.time() - start, 1)}s.")

    if hasattr(classifier.model, "named_steps"):
        pass  # model itself doesn't retain the CV score object; fine to skip

    print(f"\nEvaluating on {eval_name} set ({len(eval_df)} rows)...")
    start = time.time()

    y_true = eval_df["label"].tolist()
    y_pred = classifier.predict_batch_on_pairs(
        eval_df["claim"].tolist(),
        eval_df["evidence"].tolist()
    )

    print(f"Evaluation complete in {round(time.time() - start, 1)}s.\n")

    labels = sorted(set(y_true) | set(y_pred))

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=labels, digits=4)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print("=" * 60)
    print(f"RESULTS ON {eval_name.upper()} SET")
    print("=" * 60)
    print(f"\nAccuracy: {round(accuracy * 100, 2)}%\n")
    print("Per-class precision / recall / F1:")
    print(report)

    print("Confusion matrix (rows = actual, columns = predicted):")
    header = "        " + "".join(f"{l:>12}" for l in labels)
    print(header)
    for label, row in zip(labels, cm):
        print(f"{label:>8}" + "".join(f"{v:>12}" for v in row))


if __name__ == "__main__":
    main()