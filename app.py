import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.pipeline import Pipeline

# =========================
# CONFIG
# =========================
st.set_page_config(
    page_title="Analisis Sentimen PPKM (SVM + TF-IDF)",
    page_icon="🧠",
    layout="centered"
)

MODEL_PATH = "model/svm_sentiment_ppkm_balanced.joblib"
STOPWORDS_PATH = "model/stopwords_id.joblib"


# =========================
# LOAD ARTIFACTS
# =========================
@st.cache_resource
def load_artifacts(model_path: str, stopwords_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")
    if not os.path.exists(stopwords_path):
        raise FileNotFoundError(f"Stopwords tidak ditemukan: {stopwords_path}")

    model = joblib.load(model_path)
    stopwords_id = joblib.load(stopwords_path)

    if not isinstance(model, Pipeline):
        st.warning("Model yang diload bukan Pipeline. Pastikan yang disimpan adalah pipeline TF-IDF + SVM.")
    return model, stopwords_id


# =========================
# PREPROCESS (SAMA DENGAN NOTEBOOK)
# =========================
RE_URL = re.compile(r"http\S+|www\S+")
RE_MENTION = re.compile(r"@\w+")
RE_HASH = re.compile(r"#")
RE_RT = re.compile(r"\brt\b")
RE_NUM = re.compile(r"\d+")
RE_NONALPHA = re.compile(r"[^a-zA-Z\s]")
RE_SPACE = re.compile(r"\s+")

def clean_text_fast(text: str) -> str:
    text = str(text).lower()
    text = RE_URL.sub(" ", text)
    text = RE_MENTION.sub(" ", text)
    text = RE_HASH.sub(" ", text)
    text = RE_RT.sub(" ", text)
    text = RE_NUM.sub(" ", text)
    text = RE_NONALPHA.sub(" ", text)
    text = RE_SPACE.sub(" ", text).strip()
    return text

def remove_stopwords_fast(text: str, stopwords_id: set) -> str:
    return " ".join([t for t in text.split() if t not in stopwords_id])

def preprocess_text(text: str, stopwords_id: set) -> str:
    t = clean_text_fast(text)
    t = remove_stopwords_fast(t, stopwords_id)
    return t


# =========================
# PREDICT
# =========================
def predict_sentiment(model: Pipeline, text: str, stopwords_id: set):
    cleaned = preprocess_text(text, stopwords_id)
    pred = model.predict([cleaned])[0]

    # "Confidence" (LinearSVC tidak punya predict_proba)
    conf = None
    try:
        score = model.decision_function([cleaned])[0]
        # score bisa float atau array tergantung classifier
        if isinstance(score, (list, np.ndarray)):
            score = float(score[0])
        conf = float(score)
    except Exception:
        conf = None

    label = "Positif" if pred == 1 else "Negatif"
    return label, pred, cleaned, conf


# =========================
# UI
# =========================
st.title("🧠 Analisis Sentimen Twitter PPKM")
st.caption("Model: TF-IDF + LinearSVC (class_weight='balanced') | Dataset: INA_TweetsPPKM_Labeled_Pure.csv")

with st.expander("ℹ️ Cara kerja singkat"):
    st.write(
        """
1) Teks tweet dibersihkan (lowercase, hapus URL/mention/angka/simbol)  
2) Stopword Indonesia dihapus (Sastrawi stopwords)  
3) TF-IDF mengubah teks jadi fitur numerik  
4) LinearSVC memprediksi sentimen: 0=Negatif, 1=Positif  
        """
    )

# Load model & stopwords
try:
    model, stopwords_id = load_artifacts(MODEL_PATH, STOPWORDS_PATH)
    st.success("Model & stopwords berhasil diload ✅")
except Exception as e:
    st.error(f"Gagal load model/stopwords: {e}")
    st.stop()

# Input single text
# =========================
# UI - Single Prediction
# =========================
st.subheader("🔎 Prediksi 1 Tweet")

# Inisialisasi default text sekali saja
if "txt" not in st.session_state:
    st.session_state["txt"] = "PPKM bikin usaha kecil makin susah, parah banget!"

colA, colB = st.columns(2)

if colA.button("Contoh Negatif", use_container_width=True):
    st.session_state["txt"] = "PPKM bikin usaha sepi, pendapatan turun, susah banget."

# Contoh positif dibuat lebih 'tweet-like' supaya lebih sering kebaca positif oleh model
if colB.button("Contoh Positif", use_container_width=True):
    st.session_state["txt"] = "Aktivitas masyarakat diperbolehkan dengan tetap menerapkan protokol kesehatan.."

text_input = st.text_area("Masukkan teks tweet:", key="txt", height=120)

col1, col2 = st.columns([1, 1])
with col1:
    do_predict = st.button("Prediksi Sentimen", use_container_width=True)
with col2:
    show_clean = st.checkbox("Tampilkan hasil preprocessing", value=True)

if do_predict:
    if text_input.strip() == "":
        st.warning("Teks masih kosong bre 😄")
    else:
        label, pred, cleaned, conf = predict_sentiment(model, text_input, stopwords_id)

        if label == "Positif":
            st.success(f"Hasil Prediksi: **{label} (1)**")
        else:
            st.error(f"Hasil Prediksi: **{label} (0)**")

        if conf is not None:
            arah = "Positif" if conf > 0 else "Negatif"
            st.caption(
                f"Confidence (decision_function): {conf:.4f} "
                f"(>0 cenderung {arah}, semakin jauh dari 0 semakin yakin)"
            )

        if show_clean:
            st.write("**Teks setelah preprocessing:**")
            st.code(cleaned)

st.divider()

# Batch prediction via CSV upload (nilai plus)
st.subheader("📄 Prediksi Banyak Tweet (Upload CSV)")
st.caption("CSV minimal punya 1 kolom berisi teks tweet. Kamu bisa pilih nama kolomnya.")

uploaded = st.file_uploader("Upload file CSV", type=["csv"])
if uploaded is not None:
    try:
        df_up = pd.read_csv(uploaded)
        st.write("Preview data:")
        st.dataframe(df_up.head(10))

        colnames = df_up.columns.tolist()
        text_col = st.selectbox("Pilih kolom teks:", colnames)

        if st.button("Jalankan Prediksi Batch", use_container_width=True):
            texts = df_up[text_col].astype(str).tolist()
            cleaned_list = [preprocess_text(t, stopwords_id) for t in texts]
            preds = model.predict(cleaned_list)

            out = df_up.copy()
            out["tweet_clean"] = cleaned_list
            out["pred_label"] = preds
            out["pred_sentiment"] = np.where(preds == 1, "Positif", "Negatif")

            st.write("Ringkasan hasil prediksi:")
            count = out["pred_sentiment"].value_counts()
            st.bar_chart(count)
            st.write(count)
            st.success("Selesai ✅")
            st.dataframe(out.head(20))

            csv_bytes = out.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download hasil prediksi (CSV)",
                data=csv_bytes,
                file_name="hasil_prediksi_sentimen.csv",
                mime="text/csv",
                use_container_width=True
            )
    except Exception as e:
        st.error(f"Gagal membaca/prediksi file CSV: {e}")