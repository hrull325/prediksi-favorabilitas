# Prediksi Favorabilitas Politisi (Tugas Praktikum Modul 10)

Aplikasi Streamlit yang memprediksi **persentase responden favorable** terhadap seorang politisi AS
dari karakteristik sebuah survei opini.

## Dataset
`favorability_polls.csv` — survei favorabilitas politisi AS (2020–2024), 5.816 baris awal,
5.610 baris setelah pembersihan (politisi dengan data < 30 baris, populasi langka, dan sample size > 10.000 dibuang).

## Model
- Target: `favorable` (%)
- Fitur (6): `politician`, `population`, `metode` (pengelompokan dari `methodology`), `sample_size`,
  `numeric_grade`, `waktu` (tahun + (bulan-1)/12 dari `end_date`)
- Pipeline: ColumnTransformer (OneHotEncoder + StandardScaler) + RandomForestRegressor
- Pembagian data: GroupShuffleSplit per `poll_id` (80:20, random_state=42)
- Hasil data uji: MAE 2,12 | RMSE 3,15 | R² 0,798
- Versi library: scikit-learn 1.9.1, pandas 3.0.6, joblib 1.6.0

## Menjalankan
```
pip install -r requirements.txt
streamlit run app.py
```
Untuk melatih ulang: `python latih_model.py` (butuh `favorability_polls.csv` di folder yang sama).

## Struktur
- `app.py` – aplikasi Streamlit
- `model_favorability_pipeline.pkl` – pipeline hasil serialisasi (joblib)
- `requirements.txt` – dependensi
- `latih_model.py` – kode pelatihan
