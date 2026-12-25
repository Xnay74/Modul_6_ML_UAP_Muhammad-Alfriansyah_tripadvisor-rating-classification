from pathlib import Path
import json
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import OrdinalEncoder
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parents[1]
PROC_DIR = BASE_DIR / "data" / "processed"
ART_DIR = BASE_DIR / "artifacts"

TARGET_NAMES = ["Low", "Medium", "High"]


def main() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(PROC_DIR / "train_100k.parquet")
    test_df = pd.read_parquet(PROC_DIR / "test_100k.parquet")

    target_col = "target"
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].astype(int)
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].astype(int)

    cat_cols = X_train.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-2,
                ),
                cat_cols,
            ),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
    )

    X_train_enc = preprocessor.fit_transform(X_train)
    X_test_enc = preprocessor.transform(X_test)

    params = dict(
        n_estimators=400,
        learning_rate=0.06,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
    )

    t0 = time.perf_counter()
    try:
        model = xgb.XGBClassifier(**params, device="cuda")
        model.fit(X_train_enc, y_train, verbose=False)
        device_used = "cuda"
    except Exception as exc:
        print(f"Fallback ke CPU karena: {exc}")
        model = xgb.XGBClassifier(**params, device="cpu", n_jobs=-1)
        model.fit(X_train_enc, y_train, verbose=False)
        device_used = "cpu"
    train_sec = round(time.perf_counter() - t0, 2)

    y_pred = model.predict(X_test_enc)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    report = classification_report(y_test, y_pred, target_names=TARGET_NAMES, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    joblib.dump(preprocessor, ART_DIR / "xgb_preprocessor.joblib")
    model.save_model(str(ART_DIR / "xgb_model.json"))

    metrics = {
        "model": "XGBoost",
        "device_used": device_used,
        "train_seconds": train_sec,
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "num_features_after_encoding": int(X_train_enc.shape[1]),
        "classification_report": report,
    }
    (ART_DIR / "xgb_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(TARGET_NAMES)))
    ax.set_yticks(range(len(TARGET_NAMES)))
    ax.set_xticklabels(TARGET_NAMES)
    ax.set_yticklabels(TARGET_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"XGBoost Confusion Matrix ({device_used})")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(ART_DIR / "xgb_confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"Selesai XGBoost ({device_used}) dalam {train_sec}s")
    print(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")


if __name__ == "__main__":
    main()