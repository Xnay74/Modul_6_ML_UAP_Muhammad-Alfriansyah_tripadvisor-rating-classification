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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parents[1]
PROC_DIR = BASE_DIR / "data" / "processed"
ART_DIR = BASE_DIR / "artifacts"

TARGET_NAMES = ["Low", "Medium", "High"]


def main() -> None:
    tf.keras.utils.set_random_seed(42)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(PROC_DIR / "train_100k.parquet")
    test_df = pd.read_parquet(PROC_DIR / "test_100k.parquet")

    target_col = "target"
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].astype(int).to_numpy()
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].astype(int).to_numpy()

    cat_cols = X_train.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    # Batasi cardinality ekstrem agar one-hot tidak meledak di RAM CPU
    high_card = [c for c in cat_cols if X_train[c].nunique(dropna=True) > 50]
    low_card = [c for c in cat_cols if c not in high_card]

    # Drop kolom ber-cardinality sangat tinggi untuk FNN tabular sederhana, atau pertahankan low_card + num
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, low_card),
        ],
        remainder="drop",
    )

    X_train_proc = preprocessor.fit_transform(X_train).astype(np.float32)
    X_test_proc = preprocessor.transform(X_test).astype(np.float32)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(X_train_proc.shape[1],)),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(3, activation="softmax"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
    ]

    t0 = time.perf_counter()
    history = model.fit(
        X_train_proc,
        y_train,
        validation_split=0.15,
        epochs=20,
        batch_size=512,
        callbacks=callbacks,
        verbose=1,
    )
    train_sec = round(time.perf_counter() - t0, 2)

    probs = model.predict(X_test_proc, batch_size=1024, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    report = classification_report(y_test, y_pred, target_names=TARGET_NAMES, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    joblib.dump(preprocessor, ART_DIR / "fnn_preprocessor.joblib")
    model.save(ART_DIR / "fnn_model.keras")

    metrics = {
        "model": "Feedforward Neural Network (CPU)",
        "dropped_high_card_cols": high_card,
        "train_seconds": train_sec,
        "epochs_ran": len(history.history["loss"]),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "input_dim": int(X_train_proc.shape[1]),
        "classification_report": report,
    }
    (ART_DIR / "fnn_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Oranges")
    ax.set_xticks(range(len(TARGET_NAMES)))
    ax.set_yticks(range(len(TARGET_NAMES)))
    ax.set_xticklabels(TARGET_NAMES)
    ax.set_yticklabels(TARGET_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("FNN Confusion Matrix (CPU)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(ART_DIR / "fnn_confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"Selesai FNN (CPU) dalam {train_sec}s")
    print(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")


if __name__ == "__main__":
    main()