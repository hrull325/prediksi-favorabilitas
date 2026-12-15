import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
st.set_page_config(page_title="Prediksi Favorabilitas Politisi", page_icon="🗳️", layout="centered")

# ---------------- Konstanta ----------------
MODEL_PATH = "model_favorability_pipeline.pkl"
KAT = ["politician", "population", "metode"]
NUM = ["sample_size", "numeric_grade", "waktu"]
FITUR = KAT + NUM

POPULASI = {
    "Semua orang dewasa (adults)": "a",
    "Pemilih terdaftar (registered voters)": "rv",
    "Calon pemilih (likely voters)": "lv",
}
METODE = ["Online Panel", "Probability Panel", "Live Phone", "Lainnya"]
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni",
         "Juli", "Agustus", "September", "Oktober", "November", "Desember"]

# Rentang waktu data latih per politisi (tahun + (bulan-1)/12) dan rata-rata favorable historis
WAKTU_MIN = {"Asa Hutchinson": 2022.58, "Chris Christie": 2022.08, "Donald Trump": 2020.83,
             "JD Vance": 2024.5, "Joe Biden": 2020.83, "Kamala Harris": 2020.83,
             "Marianne Williamson": 2023.17, "Mike Pence": 2020.83, "Nikki Haley": 2022.08,
             "Robert F. Kennedy": 2023.25, "Ron DeSantis": 2022.0, "Tim Scott": 2022.0,
             "Tim Walz": 2024.58, "Vivek G. Ramaswamy": 2023.08}
WAKTU_MAKS = {"Asa Hutchinson": 2024.0, "Chris Christie": 2024.0, "Donald Trump": 2024.83,
              "JD Vance": 2024.83, "Joe Biden": 2024.83, "Kamala Harris": 2024.83,
              "Marianne Williamson": 2023.67, "Mike Pence": 2023.75, "Nikki Haley": 2024.08,
              "Robert F. Kennedy": 2024.58, "Ron DeSantis": 2024.0, "Tim Scott": 2023.83,
              "Tim Walz": 2024.83, "Vivek G. Ramaswamy": 2024.0}
RATA2_HISTORIS = {"Asa Hutchinson": 14.6, "Chris Christie": 22.5, "Donald Trump": 41.8,
                  "JD Vance": 36.5, "Joe Biden": 44.6, "Kamala Harris": 42.7,
                  "Marianne Williamson": 14.0, "Mike Pence": 36.3, "Nikki Haley": 31.3,
                  "Robert F. Kennedy": 38.7, "Ron DeSantis": 37.2, "Tim Scott": 25.9,
                  "Tim Walz": 41.8, "Vivek G. Ramaswamy": 24.9}
POLITISI = sorted(RATA2_HISTORIS)
TOLERANSI = 0.02


@st.cache_resource
def muat_model(path):
    """Memuat pipeline sekali saja dan menyimpannya di cache."""
    return joblib.load(path)


def label_waktu(w):
    tahun = int(w + 1e-6)
    bulan = round((w - tahun) * 12)
    return f"{BULAN[bulan]} {tahun}"


def pentingnya_fitur(pipeline):
    """Menjumlahkan feature importance hasil one-hot kembali ke fitur asli."""
    nama = pipeline.named_steps["pre"].get_feature_names_out()
    penting = pipeline.named_steps["model"].feature_importances_
    hasil = dict.fromkeys(FITUR, 0.0)
    for n, v in zip(nama, penting):
        asli = n.split("__", 1)[1]
        for f in FITUR:
            if asli == f or asli.startswith(f + "_"):
                hasil[f] += float(v)
                break
    return pd.Series(hasil).sort_values(ascending=False)


# ---------------- Muat model (error handling) ----------------
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(f"File model '{MODEL_PATH}' tidak ditemukan. Pastikan file berada satu folder dengan aplikasi.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# ---------------- Tampilan ----------------
st.title("🗳️ Prediksi Favorabilitas Politisi")
st.write(
    "Prediksi persentase responden yang menyatakan **favorable** (bersikap positif) terhadap seorang "
    "politisi AS pada suatu survei opini, berdasarkan karakteristik survei dan waktunya."
)

politisi = st.selectbox("Politisi", POLITISI, index=POLITISI.index("Joe Biden"))
populasi_label = st.radio("Populasi responden", list(POPULASI), horizontal=False)
metode = st.selectbox("Metode survei", METODE)
sample_size = st.number_input("Ukuran sampel survei", min_value=500, max_value=10000, value=1500, step=100)
grade = st.number_input("Peringkat kualitas lembaga survei (0,5 – 3,0)", min_value=0.5, max_value=3.0,
                        value=2.8, step=0.1)
kolom1, kolom2 = st.columns(2)
tahun = kolom1.number_input("Tahun survei", min_value=2020, max_value=2026, value=2023, step=1)
bulan = kolom2.selectbox("Bulan survei", BULAN, index=0)

if st.button("Prediksi Favorabilitas"):
    waktu = float(tahun) + BULAN.index(bulan) / 12
    nilai = {
        "politician": politisi,
        "population": POPULASI[populasi_label],
        "metode": metode,
        "sample_size": float(sample_size),
        "numeric_grade": float(grade),
        "waktu": waktu,
    }

    # Validasi: waktu di luar rentang data latih politisi terpilih
    if waktu < WAKTU_MIN[politisi] - TOLERANSI or waktu > WAKTU_MAKS[politisi] + TOLERANSI:
        st.warning(
            f"Data latih untuk {politisi} hanya mencakup {label_waktu(WAKTU_MIN[politisi])} "
            f"sampai {label_waktu(WAKTU_MAKS[politisi])}. Waktu yang Anda pilih berada di luar rentang "
            "tersebut, sehingga prediksi kurang reliable."
        )

    # Inferensi
    try:
        data = pd.DataFrame([nilai], columns=FITUR)
        hasil = float(model.predict(data)[0])
    except Exception as e:
        st.error(f"Prediksi gagal dilakukan: {e}")
    else:
        hasil = min(max(hasil, 0.0), 100.0)  # persentase harus 0-100
        st.subheader("Hasil Prediksi")
        st.metric("Prediksi persentase favorable", f"{hasil:.1f}%")
        selisih = hasil - RATA2_HISTORIS[politisi]
        st.info(
            f"Rata-rata favorable historis {politisi} pada data latih: {RATA2_HISTORIS[politisi]:.1f}%. "
            f"Prediksi ini {abs(selisih):.1f} poin {'di atas' if selisih >= 0 else 'di bawah'} rata-rata tersebut."
        )
        grafik = pd.DataFrame(
            {"Favorable (%)": [RATA2_HISTORIS[politisi], hasil]},
            index=["Rata-rata historis", "Prediksi"],
        )
        st.bar_chart(grafik)

# Informasi model
with st.expander("Tentang model"):
    st.markdown(
        "- **Algoritma:** Random Forest Regressor dalam satu *pipeline* (One-Hot Encoding + StandardScaler)\n"
        "- **Dataset:** favorability_polls.csv (survei favorabilitas politisi AS, 2020–2024), "
        "5.610 baris setelah pembersihan\n"
        "- **Target:** persentase responden favorable\n"
        "- **Fitur:** politisi, populasi, metode, ukuran sampel, peringkat lembaga survei, waktu survei\n"
        "- **Evaluasi pada data uji:** MAE 2,12 poin | RMSE 3,15 poin | R² 0,798"
    )
    try:
        st.caption("Pengaruh tiap fitur terhadap prediksi (feature importance):")
        st.bar_chart(pentingnya_fitur(model))
    except Exception:
        st.caption("Grafik pengaruh fitur tidak tersedia.")

st.caption(
    "Hasil merupakan estimasi model berdasarkan pola pada data survei historis, "
    "bukan hasil survei sebenarnya."
)
