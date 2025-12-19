import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# =============================
# KONFIGURASI HALAMAN
# =============================
st.set_page_config(
    page_title="Prediksi Time Series dengan LSTM",
    layout="wide"
)

st.title("📈 Aplikasi Prediksi Time Series Menggunakan LSTM")
st.write("Aplikasi ini langsung menggunakan data dan model yang sudah disiapkan (tanpa upload data).")

# =============================
# LOAD MODEL
# =============================
@st.cache_resource
def load_lstm_model():
    return load_model("model_lstm.keras")

model = load_lstm_model()
st.success("Model LSTM berhasil dimuat")

# =============================
# LOAD DATA (SESUAI COLAB)
# =============================
# =============================
# LOAD DATA (SESUAI COLAB)
# =============================
@st.cache_data
def load_data():
    # SESUAI DENGAN KODE COLAB
    # Pastikan file Excel berada di folder yang sama dengan file streamlit
    file_path = r"C:\Users\asus\Downloads\Data Pangan NEW.xlsx"

    df = pd.read_excel(file_path)
    return df

data = load_data()

st.subheader("📊 Data yang Digunakan")
st.dataframe(data.head())

# =============================
# PILIH KOLOM TARGET
# =============================
target_column = data.columns[0]  # asumsi 1 kolom utama
values = data[target_column].values.reshape(-1, 1)

# =============================
# NORMALISASI
# =============================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(values)

# =============================
# PARAMETER MODEL
# =============================
st.subheader("⚙️ Parameter Prediksi")
time_step = st.number_input("Time Step", min_value=1, max_value=100, value=10)
pred_days = st.number_input("Jumlah langkah prediksi ke depan", min_value=1, max_value=100, value=10)

# =============================
# BUAT SEQUENCE
# =============================
def create_sequences(data, time_step):
    X = []
    for i in range(len(data) - time_step):
        X.append(data[i:i + time_step, 0])
    return np.array(X)

X_input = create_sequences(scaled_data, time_step)
X_input = X_input.reshape((X_input.shape[0], X_input.shape[1], 1))

# =============================
# PREDIKSI
# =============================
if st.button("🔮 Lakukan Prediksi"):
    last_sequence = X_input[-1]
    predictions = []
    current_input = last_sequence

    for _ in range(pred_days):
        pred = model.predict(current_input.reshape(1, time_step, 1), verbose=0)
        predictions.append(pred[0, 0])
        current_input = np.append(current_input[1:], pred)

    predictions = np.array(predictions).reshape(-1, 1)
    predictions_inverse = scaler.inverse_transform(predictions)

    # =============================
    # VISUALISASI
    # =============================
    st.subheader("📈 Hasil Prediksi")
    fig, ax = plt.subplots()
    ax.plot(values, label="Data Aktual")
    ax.plot(range(len(values), len(values) + pred_days), predictions_inverse, label="Prediksi")
    ax.legend()
    st.pyplot(fig)

    # =============================
    # TABEL HASIL
    # =============================
    result_df = pd.DataFrame({"Prediksi": predictions_inverse.flatten()})
    st.subheader("📋 Tabel Hasil Prediksi")
    st.dataframe(result_df)
