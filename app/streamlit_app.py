from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parents[1]
PROC_DIR = BASE_DIR / "data" / "processed"
ART_DIR = BASE_DIR / "artifacts"
TARGET_NAMES = ["Low", "Medium", "High"]
TARGET_COL_CANDIDATES = ["target", "label", "rating_class", "rating_label"]

st.set_page_config(
    page_title="TripAdvisor Europe Rating Classifier",
    page_icon="🍽️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .metric-card {
        padding: 14px 18px;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.25);
        background: rgba(255,255,255,0.03);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(str(ART_DIR / "xgb_model.json"))
    xgb_prep = joblib.load(ART_DIR / "xgb_preprocessor.joblib")

    fnn_model = tf.keras.models.load_model(str(ART_DIR / "fnn_model.keras"))
    fnn_prep = joblib.load(ART_DIR / "fnn_preprocessor.joblib")

    xgb_metrics = json.loads((ART_DIR / "xgb_metrics.json").read_text(encoding="utf-8"))
    fnn_metrics = json.loads((ART_DIR / "fnn_metrics.json").read_text(encoding="utf-8"))
    return xgb_model, xgb_prep, fnn_model, fnn_prep, xgb_metrics, fnn_metrics


@st.cache_data
def load_sample_df():
    test_path = PROC_DIR / "test_100k.parquet"
    sample_path = ART_DIR / "sample_test.parquet"

    if test_path.exists():
        df = pd.read_parquet(test_path)
        source = "data/processed/test_100k.parquet"
    elif sample_path.exists():
        df = pd.read_parquet(sample_path)
        source = "artifacts/sample_test.parquet (fallback)"
    else:
        raise FileNotFoundError(
            "File test_100k.parquet maupun artifacts/sample_test.parquet tidak ditemukan."
        )

    target_col = next((c for c in TARGET_COL_CANDIDATES if c in df.columns), None)
    if target_col is not None:
        X_test = df.drop(columns=[target_col]).copy()
        y_test = df[target_col].copy()
    else:
        X_test = df.copy()
        y_test = pd.Series(np.zeros(len(df), dtype=int), index=df.index)

    return X_test, y_test, source


def main():
    st.title("🍽️ Klasifikasi Rating Restoran Eropa (TripAdvisor)")
    st.caption("Perbandingan Feedforward Neural Network (CPU) & XGBoost (GPU) — UAP Machine Learning")

    xgb_model, xgb_prep, fnn_model, fnn_prep, xgb_metrics, fnn_metrics = load_artifacts()
    X_test, y_test, data_source = load_sample_df()

    if "fallback" in data_source:
        st.caption(f"Sumber data: `{data_source}`")

    with st.sidebar:
        st.header("Pengaturan")
        model_choice = st.selectbox("Model Aktif", ["XGBoost", "Feedforward Neural Network"])
        default_idx = int(st.session_state.get("row_idx", 0))
        row_idx = st.number_input(
            "Indeks Sampel Test",
            min_value=0,
            max_value=max(0, len(X_test) - 1),
            value=min(default_idx, max(0, len(X_test) - 1)),
        )
        if st.button("Acak Sampel"):
            row_idx = int(np.random.default_rng().integers(0, len(X_test)))
            st.session_state["row_idx"] = row_idx
            st.rerun()

    tab_pred, tab_cmp, tab_fi = st.tabs(["Prediksi Interaktif", "Perbandingan Model", "Feature Importance"])

    with tab_pred:
        sample_row = X_test.iloc[[int(row_idx)]].copy()
        actual_raw = int(y_test.iloc[int(row_idx)])
        actual_label = TARGET_NAMES[actual_raw] if 0 <= actual_raw < len(TARGET_NAMES) else str(actual_raw)

        col_l, col_r = st.columns([1.2, 1])
        with col_l:
            st.subheader("Input Fitur Restoran (Bisa Diedit)")
            edited = st.data_editor(sample_row, use_container_width=True, num_rows="fixed")
            st.info(f"Label aktual pada data test: **{actual_label}**")

        with col_r:
            st.subheader("Hasil Prediksi")
            if model_choice == "XGBoost":
                X_enc = xgb_prep.transform(edited)
                probs = xgb_model.predict_proba(X_enc)[0]
            else:
                X_enc = fnn_prep.transform(edited).astype(np.float32)
                probs = fnn_model.predict(X_enc, verbose=0)[0]

            pred_idx = int(np.argmax(probs))
            st.metric("Prediksi Kelas", TARGET_NAMES[pred_idx], f"Confidence: {probs[pred_idx]:.2%}")
            prob_df = pd.DataFrame({"Kelas": TARGET_NAMES, "Probabilitas": probs})
            st.bar_chart(prob_df.set_index("Kelas"))

    with tab_cmp:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f"""<div class="metric-card"><b>XGBoost ({xgb_metrics['device_used']})</b><br>
                Acc: {xgb_metrics['accuracy']:.4f} | Macro F1: {xgb_metrics['macro_f1']:.4f} | Time: {xgb_metrics['train_seconds']}s</div>""",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""<div class="metric-card"><b>FNN (CPU)</b><br>
                Acc: {fnn_metrics['accuracy']:.4f} | Macro F1: {fnn_metrics['macro_f1']:.4f} | Time: {fnn_metrics['train_seconds']}s</div>""",
                unsafe_allow_html=True,
            )

        img_l, img_r = st.columns(2)
        with img_l:
            cm_xgb = ART_DIR / "xgb_confusion_matrix.png"
            if cm_xgb.exists():
                st.image(str(cm_xgb), caption="XGBoost Confusion Matrix", use_container_width=True)
        with img_r:
            cm_fnn = ART_DIR / "fnn_confusion_matrix.png"
            if cm_fnn.exists():
                st.image(str(cm_fnn), caption="FNN Confusion Matrix", use_container_width=True)

    with tab_fi:
        st.subheader("Top 15 Fitur Terpenting (XGBoost)")
        feat_names = xgb_prep.get_feature_names_out()
        imp = xgb_model.feature_importances_
        fi_df = (
            pd.DataFrame({"Fitur": feat_names, "Importance": imp})
            .sort_values("Importance", ascending=False)
            .head(15)
        )
        st.bar_chart(fi_df.set_index("Fitur"))


if __name__ == "__main__":
    main()