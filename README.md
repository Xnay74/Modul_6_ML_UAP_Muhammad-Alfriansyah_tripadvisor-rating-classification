# Modul_6_ML_UAP_Muhammad-Alfriansyah_tripadvisor-rating-classification

# Klasifikasi Rating Restoran Eropa (TripAdvisor) — UAP Machine Learning

Aplikasi klasifikasi rating restoran Eropa berbasis dataset TripAdvisor menggunakan **XGBoost (CUDA)** dan **Feedforward Neural Network (CPU)**, dilengkapi dashboard interaktif **Streamlit** untuk uji prediksi, perbandingan model, dan inspeksi *feature importance*.

## 1. Project Description
Proyek ini memprediksi kategori rating restoran (`Low`, `Medium`, `High`) berdasarkan fitur tabular restoran tanpa menyertakan nilai rating mentah/target saat inferensi:
- **Low (`0`)**: `avg_rating <= 3.0`
- **Medium (`1`)**: `3.5 <= avg_rating <= 4.0`
- **High (`2`)**: `avg_rating >= 4.5`

Dataset asal adalah TripAdvisor European Restaurants (1.083.397 baris mentah). Untuk efisiensi eksperimen dan *stratified split* yang stabil, digunakan subset **100.000 baris** (`train_100k.parquet` dan `test_100k.parquet`). File dataset mentah dan `.parquet` penuh dikecualikan lewat `.gitignore`, sedangkan *fallback* sampel kecil disimpan di `artifacts/sample_test.parquet` untuk kebutuhan *deployment*.

## 2. Installation Steps
Prasyarat: Python 3.11+ dan [PDM](https://pdm-project.org/).

```bash
git clone https://github.com/Xnay74/Modul_6_ML_UAP_Muhammad-Alfriansyah_tripadvisor-rating-classification.git
cd Modul_6_ML_UAP_Muhammad-Alfriansyah_tripadvisor-rating-classification
pdm install
```

Menjalankan pipeline (opsional, artefak terlatih sudah tersedia di `artifacts/`):

```bash
pdm run python src/check_csv.py
pdm run python src/preprocess.py
pdm run python src/train_xgb.py
pdm run python src/train_fnn.py
```

Menjalankan dashboard Streamlit secara lokal:

```bash
pdm run streamlit run app/streamlit_app.py
```

## 3. Model Description & Project Structure
- **XGBoost (CUDA)**: *gradient boosted trees* dengan *preprocessor* (`OrdinalEncoder` untuk kategorikal, *passthrough* untuk numerik).
- **Feedforward Neural Network (CPU)**: jaringan saraf tiruan berbasis Keras dengan *preprocessor* (`OneHotEncoder` untuk kategori ber-*cardinality* rendah dan `StandardScaler` untuk numerik).

Struktur utama repositori:

```text
├── app/
│   └── streamlit_app.py          # Dashboard interaktif Streamlit
├── artifacts/
│   ├── fnn_confusion_matrix.png
│   ├── fnn_metrics.json
│   ├── fnn_model.keras
│   ├── fnn_preprocessor.joblib
│   ├── sample_test.parquet       # Sampel fallback untuk deployment
│   ├── xgb_confusion_matrix.png
│   ├── xgb_metrics.json
│   ├── xgb_model.json
│   └── xgb_preprocessor.joblib
├── data/
│   ├── processed/
│   │   └── preprocess_meta.json
│   └── raw/
│       └── .gitkeep
├── src/
│   ├── check_csv.py
│   ├── preprocess.py
│   ├── train_fnn.py
│   └── train_xgb.py
├── pdm.lock
└── pyproject.toml
```

## 4. Results and Analysis
Evaluasi pada *test set* menunjukkan kedua model mencapai performa tinggi dengan *trade-off* kecepatan dan akurasi yang jelas:

| Model | Hardware | Accuracy | Macro F1 | Waktu Evaluasi |
| :--- | :--- | :---: | :---: | :---: |
| **XGBoost** | CUDA (GPU) | **0.8777** | **0.8646** | **4.02s** |
| **Feedforward Neural Network** | CPU | 0.8698 | 0.8506 | 11.15s |

Catatan analisis:
- **Confusion Matrix**: kesalahan paling banyak terjadi pada kelas yang berdekatan (misalnya `Medium` vs `High` atau `Low` vs `Medium`), sedangkan loncatan ekstrem (`Low` ↔ `High`) sangat jarang.
- **Feature Importance**: sub-skor dan distribusi ulasan (seperti *food*, *service*, *value*, serta jumlah/sebaran ulasan) mendominasi pembelahan pohon XGBoost. Nilai *importance* menunjukkan kontribusi pada penurunan *loss* saat *split*, bukan korelasi linear maupun kausalitas mutlak.

## 5. Live Demo Link
- GitHub Repository: [https://github.com/Xnay74/Modul_6_ML_UAP_Muhammad-Alfriansyah_tripadvisor-rating-classification](https://github.com/Xnay74/Modul_6_ML_UAP_Muhammad-Alfriansyah_tripadvisor-rating-classification)
- Streamlit Live Demo: [https://tripadvisor-rating-uap.streamlit.app](https://tripadvisor-rating-uap.streamlit.app)