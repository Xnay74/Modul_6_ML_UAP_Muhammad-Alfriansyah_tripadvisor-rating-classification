from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = BASE_DIR / "data" / "raw" / "tripadvisor_european_restaurants.csv"
OUT_DIR = BASE_DIR / "data" / "processed"

TARGET_RAW = "avg_rating"
SUBSET_SIZE = 100_000
RANDOM_STATE = 42

DROP_COLS = [
    "restaurant_link",
    "address",
    "keywords",
    "special_diets",
    "awards",
    "atmosphere",
    "price_range",
    "features",
    "original_open_hours",
]


def rating_to_class(val: float) -> str:
    if val <= 3.0:
        return "Low"
    if val <= 4.0:
        return "Medium"
    return "High"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_PATH, low_memory=False)
    raw_rows, raw_cols = df.shape

    # Bersihkan target
    df[TARGET_RAW] = pd.to_numeric(df[TARGET_RAW], errors="coerce")
    df = df.dropna(subset=[TARGET_RAW]).copy()
    df["target_class"] = df[TARGET_RAW].apply(rating_to_class)

    # Buang kolom non-fitur / teks panjang yang ada di dataset
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop).copy()

    # Antisipasi kebocoran langsung dari rating lain jika ada
    leakage_cols = [c for c in df.columns if "rating" in c.lower() and c != TARGET_RAW]
    if leakage_cols:
        df = df.drop(columns=leakage_cols).copy()

    # Buang duplikat penuh
    df = df.drop_duplicates().copy()
    labeled_rows = len(df)

    # Stratified subset untuk training lokal yang stabil
    if labeled_rows > SUBSET_SIZE:
        df_sub, _ = train_test_split(
            df,
            train_size=SUBSET_SIZE,
            stratify=df["target_class"],
            random_state=RANDOM_STATE,
        )
    else:
        df_sub = df.copy()

    # Split train/test terstratifikasi
    train_df, test_df = train_test_split(
        df_sub,
        test_size=0.2,
        stratify=df_sub["target_class"],
        random_state=RANDOM_STATE,
    )

    # Mapping label numerik agar seragam untuk XGBoost & FNN
    label_map = {"Low": 0, "Medium": 1, "High": 2}
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["target"] = train_df["target_class"].map(label_map)
    test_df["target"] = test_df["target_class"].map(label_map)

    # Hapus kolom rating mentah dari fitur agar tidak bocor saat train
    feature_drop = [c for c in [TARGET_RAW, "target_class"] if c in train_df.columns]
    train_save = train_df.drop(columns=feature_drop)
    test_save = test_df.drop(columns=feature_drop)

    try:
        import pyarrow  # noqa: F401
        train_file = OUT_DIR / "train_100k.parquet"
        test_file = OUT_DIR / "test_100k.parquet"
        train_save.to_parquet(train_file, index=False)
        test_save.to_parquet(test_file, index=False)
        fmt = "parquet"
    except ImportError:
        train_file = OUT_DIR / "train_100k.csv"
        test_file = OUT_DIR / "test_100k.csv"
        train_save.to_csv(train_file, index=False)
        test_save.to_csv(test_file, index=False)
        fmt = "csv"

    meta = {
        "raw_shape": [raw_rows, raw_cols],
        "labeled_after_clean": labeled_rows,
        "subset_size": len(df_sub),
        "train_rows": len(train_save),
        "test_rows": len(test_save),
        "dropped_cols": cols_to_drop + leakage_cols,
        "label_map": label_map,
        "format": fmt,
        "train_class_counts": train_df["target_class"].value_counts().to_dict(),
        "test_class_counts": test_df["target_class"].value_counts().to_dict(),
    }
    (OUT_DIR / "preprocess_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("Selesai preprocessing.")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()