from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
path = BASE_DIR / "data" / "raw" / "tripadvisor_european_restaurants.csv"

print("Path file:", path)
print("Ukuran file (MB):", round(path.stat().st_size / (1024 * 1024), 2))

df_c = pd.read_csv(path, low_memory=False)
df_py = pd.read_csv(path, engine="python", on_bad_lines="warn")

print("C engine :", df_c.shape)
print("Py engine:", df_py.shape)

if "avg_rating" in df_py.columns:
    print("\nCek nilai unik/aneh di avg_rating (df_py):")
    print(df_py["avg_rating"].value_counts(dropna=False).head(15))

    print("\nContoh 3 baris terbawah df_py (kolom pertama & avg_rating):")
    print(df_py.iloc[-3:, [0, df_py.columns.get_loc("avg_rating")]])
else:
    print("\nKolom avg_rating tidak ditemukan. Kolom tersedia:", list(df_py.columns[:10]))