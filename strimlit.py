import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# EDIT
st.set_page_config(page_title="Prediksi Harga LSTM", layout="wide")
st.title("📈 Prediksi Harga Komoditas Pangan dengan LSTM")

@st.cache_resource
def load_lstm_model():
    return load_model("model_lstm.keras")

model = load_lstm_model()

st.sidebar.header("📂 Input Data")

uploaded_file = st.sidebar.file_uploader("Upload data CSV", type=["csv"])
window_size = st.sidebar.number_input("Window Size (Lookback)", min_value=1, value=14)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file, sep=";")

    st.subheader("📊 Data Awal")
    st.dataframe(data.head())

    # Kolom wajib ada minimal 2
    exclude_cols = ["No.", "Tanggal"]
    for col in data.columns:
        if col not in exclude_cols:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    numeric_cols = [col for col in data.columns if col not in exclude_cols and pd.api.types.is_numeric_dtype(data[col])]

    selected_cols = st.multiselect("Pilih tepat 2 komoditas:", numeric_cols, default=numeric_cols[:2])

    if len(selected_cols) != 2:
        st.error("❌ Harus memilih tepat 2 kolom numerik!")
        st.stop()

    st.success(f"Komoditas dipilih: {selected_cols[0]} & {selected_cols[1]}")

    # Ambil data
    values = data[selected_cols].dropna().values   # (n,2)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    # Sequence
    X = []
    for i in range(window_size, len(scaled)):
        X.append(scaled[i-window_size:i, :])
    X = np.array(X)

    # Prediksi multi-output
    predictions = model.predict(X)   # shape (n,2)

    # Inverse transform
    pred_inv = scaler.inverse_transform(predictions)
    actual = values[window_size:, :]

    # Loop hasil tiap komoditas
    for idx, col_name in enumerate(selected_cols):

        st.markdown(f"## 🔹 Prediksi Harga {col_name}")

        actual_series = actual[:, idx]
        pred_series = pred_inv[:, idx]

        # Plot
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(actual_series, label="Aktual")
        ax.plot(pred_series, label="Prediksi")
        ax.set_title(f"Prediksi Harga {col_name}")
        ax.set_xlabel("Waktu")
        ax.set_ylabel("Harga")
        ax.legend()
        st.pyplot(fig)

        # Evaluasi
        mae = mean_absolute_error(actual_series, pred_series)
        rmse = np.sqrt(mean_squared_error(actual_series, pred_series))
        r2 = r2_score(actual_series, pred_series)

        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", f"{mae:.2f}")
        c2.metric("RMSE", f"{rmse:.2f}")
        c3.metric("R²", f"{r2:.4f}")

        st.markdown("---")

else:
    st.info("Silakan upload data CSV terlebih dahulu.")
