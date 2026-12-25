from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
ARTIFACT_DIR = ROOT_DIR / "artifacts"

CLASS_LABELS = ["Low", "Medium", "High"]
LABEL_COLUMN_CANDIDATES = ("target", "label", "rating_class", "rating_label")
PRIORITY_NUMERIC_HINTS = ("food", "service", "value", "price", "review", "rating", "rank", "score")

st.set_page_config(
    page_title="TripAdvisor Europe Rating Classifier",
    page_icon="🍽️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .summary-box {
        padding: 14px 18px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.35);
        background: rgba(15, 23, 42, 0.04);
    }
    .delta-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.14);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle():
    xgb_classifier = xgb.XGBClassifier()
    xgb_classifier.load_model(str(ARTIFACT_DIR / "xgb_model.json"))
    xgb_encoder = joblib.load(ARTIFACT_DIR / "xgb_preprocessor.joblib")

    fnn_classifier = tf.keras.models.load_model(str(ARTIFACT_DIR / "fnn_model.keras"))
    fnn_encoder = joblib.load(ARTIFACT_DIR / "fnn_preprocessor.joblib")

    xgb_report = json.loads((ARTIFACT_DIR / "xgb_metrics.json").read_text(encoding="utf-8"))
    fnn_report = json.loads((ARTIFACT_DIR / "fnn_metrics.json").read_text(encoding="utf-8"))
    return xgb_classifier, xgb_encoder, fnn_classifier, fnn_encoder, xgb_report, fnn_report


@st.cache_data
def load_evaluation_split():
    full_test_file = PROCESSED_DIR / "test_100k.parquet"
    fallback_file = ARTIFACT_DIR / "sample_test.parquet"

    if full_test_file.exists():
        frame = pd.read_parquet(full_test_file)
        source_label = "data/processed/test_100k.parquet"
    elif fallback_file.exists():
        frame = pd.read_parquet(fallback_file)
        source_label = "artifacts/sample_test.parquet (fallback)"
    else:
        raise FileNotFoundError(
            "Tidak ditemukan test_100k.parquet maupun artifacts/sample_test.parquet."
        )

    label_col = next((col for col in LABEL_COLUMN_CANDIDATES if col in frame.columns), None)
    if label_col is not None:
        features = frame.drop(columns=[label_col]).copy()
        targets = frame[label_col].copy()
    else:
        features = frame.copy()
        targets = pd.Series(np.zeros(len(frame), dtype=int), index=frame.index)

    return features, targets, source_label


def predict_probabilities(row_df: pd.DataFrame, model_name: str, bundle) -> np.ndarray:
    xgb_clf, xgb_prep, fnn_clf, fnn_prep, _, _ = bundle
    if model_name == "XGBoost":
        transformed = xgb_prep.transform(row_df)
        return xgb_clf.predict_proba(transformed)[0]
    transformed = fnn_prep.transform(row_df).astype(np.float32)
    return fnn_clf.predict(transformed, verbose=0)[0]


def pick_guided_numeric_columns(df: pd.DataFrame, limit: int = 6) -> list[str]:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    prioritized = sorted(
        numeric_cols,
        key=lambda c: (
            0 if any(hint in c.lower() for hint in PRIORITY_NUMERIC_HINTS) else 1,
            c.lower(),
        ),
    )
    return prioritized[:limit]


def render_guided_form(base_row: pd.DataFrame, form_key: str) -> pd.DataFrame:
    working = base_row.copy()
    guided_cols = pick_guided_numeric_columns(working, limit=6)

    if not guided_cols:
        return st.data_editor(working, use_container_width=True, num_rows="fixed", key=f"editor_{form_key}")

    st.caption("Ubah fitur numerik utama di bawah ini untuk menguji sensitivitas prediksi (kolom lain ikut terbawa dari baris acuan).")
    cols_ui = st.columns(2)

    for idx, col_name in enumerate(guided_cols):
        container = cols_ui[idx % 2]
        raw_val = working[col_name].iloc[0]

        if pd.isna(raw_val):
            continue

        if pd.api.types.is_integer_dtype(working[col_name]):
            current_int = int(raw_val)
            span = max(10, abs(current_int) // 2 + 5)
            new_val = container.number_input(
                col_name,
                min_value=current_int - span,
                max_value=current_int + span,
                value=current_int,
                step=1,
                key=f"{form_key}_{col_name}",
            )
            working[col_name] = int(new_val)
        else:
            current_flt = float(raw_val)
            span = max(1.0, abs(current_flt) * 0.5 + 1.0)
            new_val = container.number_input(
                col_name,
                min_value=float(current_flt - span),
                max_value=float(current_flt + span),
                value=float(current_flt),
                step=0.1,
                key=f"{form_key}_{col_name}",
            )
            working[col_name] = float(new_val)

    if st.checkbox("Tampilkan & edit seluruh kolom tabel", value=False, key=f"full_{form_key}"):
        working = st.data_editor(working, use_container_width=True, num_rows="fixed", key=f"grid_{form_key}")

    return working


def main():
    st.title("🍽️ TripAdvisor Europe Rating Simulator")
    st.caption("Eksperimen klasifikasi rating restoran (XGBoost vs Feedforward Neural Network) — UAP ML")

    bundle = load_model_bundle()
    _, _, xgb_report, fnn_report = (
        bundle[0],
        bundle[1],
        bundle[4],
        bundle[5],
    )
    X_eval, y_eval, data_source = load_evaluation_split()

    if "sample_idx" not in st.session_state:
        st.session_state["sample_idx"] = 0

    with st.sidebar:
        st.header("Kontrol Simulasi")
        active_model = st.radio("Arsitektur Model", ["XGBoost", "Feedforward Neural Network"])
        input_mode = st.radio("Mode Input", ["Form Terarah (Rekomendasi)", "Tabel Mentah"])

        max_idx = max(0, len(X_eval) - 1)
        selected_idx = st.number_input(
            "Indeks Data Uji",
            min_value=0,
            max_value=max_idx,
            value=min(int(st.session_state["sample_idx"]), max_idx),
        )
        st.session_state["sample_idx"] = int(selected_idx)

        if st.button("Acak Sampel", use_container_width=True):
            rng = np.random.default_rng()
            st.session_state["sample_idx"] = int(rng.integers(0, len(X_eval)))
            st.rerun()

        st.divider()
        st.caption(f"Dataset aktif: `{data_source}`")

    tab_sim, tab_bench, tab_drivers = st.tabs(
        ["Simulator Prediksi", "Benchmark Model", "Top Features"]
    )

    with tab_sim:
        idx_now = int(st.session_state["sample_idx"])
        baseline_row = X_eval.iloc[[idx_now]].copy()
        raw_target = int(y_eval.iloc[idx_now])
        actual_label = CLASS_LABELS[raw_target] if 0 <= raw_target < len(CLASS_LABELS) else str(raw_target)

        info_cols = [c for c in ("restaurant_name", "city", "country") if c in baseline_row.columns]
        if info_cols:
            meta_text = " · ".join(f"**{c}**: {baseline_row[c].iloc[0]}" for c in info_cols)
            st.markdown(f'<div class="summary-box">{meta_text}</div>', unsafe_allow_html=True)

        left_pane, right_pane = st.columns([1.15, 1])

        with left_pane:
            st.subheader("Konfigurasi Fitur Restoran")
            if input_mode == "Form Terarah (Rekomendasi)":
                edited_row = render_guided_form(baseline_row, form_key=f"guided_{idx_now}_{active_model}")
            else:
                edited_row = st.data_editor(
                    baseline_row,
                    use_container_width=True,
                    num_rows="fixed",
                    key=f"raw_{idx_now}_{active_model}",
                )
            st.info(f"Label aktual pada data uji: **{actual_label}**")

        with right_pane:
            st.subheader("Perbandingan Sebelum vs Sesudah Edit")
            base_probs = predict_probabilities(baseline_row, active_model, bundle)
            edited_probs = predict_probabilities(edited_row, active_model, bundle)

            base_cls = int(np.argmax(base_probs))
            edit_cls = int(np.argmax(edited_probs))
            conf_delta = float(edited_probs[edit_cls] - base_probs[base_cls])

            m1, m2 = st.columns(2)
            m1.metric("Prediksi Awal", CLASS_LABELS[base_cls], f"{base_probs[base_cls]:.2%}")
            m2.metric(
                "Prediksi Setelah Edit",
                CLASS_LABELS[edit_cls],
                f"{conf_delta:+.2%} vs awal",
            )

            if base_cls != edit_cls:
                st.markdown(
                    f'<span class="delta-pill">Perubahan kelas terdeteksi: {CLASS_LABELS[base_cls]} → {CLASS_LABELS[edit_cls]}</span>',
                    unsafe_allow_html=True,
                )

            prob_comparison = pd.DataFrame(
                {
                    "Sebelum Edit": base_probs,
                    "Sesudah Edit": edited_probs,
                },
                index=CLASS_LABELS,
            )
            st.bar_chart(prob_comparison)

    with tab_bench:
        col_xgb, col_fnn = st.columns(2)
        with col_xgb:
            st.markdown(
                f"""<div class="summary-box"><b>XGBoost ({xgb_report['device_used']})</b><br>
                Accuracy: {xgb_report['accuracy']:.4f} | Macro F1: {xgb_report['macro_f1']:.4f} | Durasi: {xgb_report['train_seconds']}s</div>""",
                unsafe_allow_html=True,
            )
        with col_fnn:
            st.markdown(
                f"""<div class="summary-box"><b>Feedforward Neural Network (CPU)</b><br>
                Accuracy: {fnn_report['accuracy']:.4f} | Macro F1: {fnn_report['macro_f1']:.4f} | Durasi: {fnn_report['train_seconds']}s</div>""",
                unsafe_allow_html=True,
            )

        cm_left, cm_right = st.columns(2)
        with cm_left:
            xgb_cm = ARTIFACT_DIR / "xgb_confusion_matrix.png"
            if xgb_cm.exists():
                st.image(str(xgb_cm), caption="XGBoost Confusion Matrix", use_column_width=True)
        with cm_right:
            fnn_cm = ARTIFACT_DIR / "fnn_confusion_matrix.png"
            if fnn_cm.exists():
                st.image(str(fnn_cm), caption="FNN Confusion Matrix", use_column_width=True)

    with tab_drivers:
        st.subheader("Top 15 Fitur Berpengaruh (XGBoost)")
        xgb_clf, xgb_prep = bundle[0], bundle[1]
        feature_names = xgb_prep.get_feature_names_out()
        importances = xgb_clf.feature_importances_
        top_features = (
            pd.DataFrame({"Fitur": feature_names, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .head(15)
        )
        st.bar_chart(top_features.set_index("Fitur"))


if __name__ == "__main__":
    main()