# PREDIKSI HUJAN UNTUK HUTAN KAMPUS BERBASIS TENSORFLOW

Aplikasi web (Streamlit) dan program pelatihan model untuk memprediksi apakah akan turun hujan dalam 30 menit ke depan di Hutan Kampus UNESA. Model berupa MLP (TensorFlow/Keras) dengan Random Oversampling. Masukan prediksi terkini berasal dari Open-Meteo.

Project ini dikerjakan oleh :
Renovaldy Arya Prameswara [23050874162]
Akmal Muzhaffar [23050874159]
Fatah Fauzian [23050974141]

## Isi proyek

```
PROYEK_PREDIKSI_HUJAN_V1/
├── app.py                      # Web dashboard (Streamlit)
├── data.py                     # Preprocessing data, hasil ke HASIL DATA/
├── model.py                    # Pelatihan dan evaluasi model, hasil ke HASIL MODEL/
├── requirements.txt            # Daftar paket Python
├── RUN_WEB_WRAPPER_HUJAN.bat   # Menjalankan web di Windows (klik dua kali)
├── .streamlit/config.toml      # Tema tampilan (dibuat otomatis oleh .bat jika belum ada)
├── DATASET MURNI/              # Data masukan mentah
│   ├── Data_Meteorologi.xlsx   #   Weather Underground
│   ├── Data_IMERG.xlsx         #   NASA IMERG (sumber label hujan)
│   └── openmeteo_realtime.xlsx #   Open-Meteo (diproses terpisah)
├── HASIL DATA/                 # Keluaran data.py
└── HASIL MODEL/                # Keluaran model.py dan riwayat prediksi dashboard
```

## Cara kerja singkat

1. **Label.** `rain = 1` jika estimasi curah hujan IMERG 30 menit lebih dari 0 mm, selain itu `0`.
2. **Fitur (7).** Suhu, titik embun, kelembapan, kecepatan angin, tekanan, serta arah angin dalam bentuk sin dan cos.
3. **Pembagian data.** Kronologis 70% training, 15% validation, 15% testing, tanpa diacak.
4. **Normalisasi.** `StandardScaler` hanya dilatih pada data training agar tidak terjadi kebocoran data.
5. **Pelatihan.** Random Oversampling hanya pada data training. Validation dan test tidak diubah.
6. **Ambang batas.** Dipilih dari F1 tertinggi pada data validation, lalu dipakai pada data test dan prediksi terkini.
7. **Prediksi terkini.** Kondisi *current* dari Open-Meteo (satu baris) dinormalisasi dengan scaler yang sama, lalu dimasukkan ke model. Model tidak memakai data jam-jam sebelumnya.

## Persyaratan

- Python **3.12** (disarankan). TensorFlow hanya mendukung versi Python tertentu, jadi versi yang terlalu baru dapat gagal saat instalasi.
- Koneksi internet untuk instalasi paket dan untuk mengambil data Open-Meteo.

Paket yang dipakai: `streamlit`, `plotly`, `pandas`, `numpy`, `scikit-learn`, `joblib`, `openpyxl`, `requests`, `tensorflow`, `tzdata`.

`tzdata` diperlukan di Windows karena `model.py` memakai zona waktu `Asia/Jakarta`. Pastikan baris `tzdata` ada di `requirements.txt`.

## Instalasi (Windows)

Buka Command Prompt atau PowerShell di folder proyek, lalu jalankan:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Folder `.venv` tidak ikut diunggah ke GitHub. Setiap orang membuatnya sendiri dengan langkah di atas.

## Menjalankan

### Cara 1: lewat file .bat

Klik dua kali `RUN_WEB_WRAPPER_HUJAN.bat`. Jika Anda memakai `.venv`, aktifkan dulu lewat Command Prompt (`.venv\Scripts\activate`), lalu jalankan `RUN_WEB_WRAPPER_HUJAN.bat` dari jendela yang sama agar memakai Python dari lingkungan tersebut.

### Cara 2: lewat terminal

```
python -m streamlit run app.py
```

Browser akan terbuka otomatis, biasanya di `http://localhost:8501`.

## Urutan penggunaan pertama kali

Jika folder `HASIL DATA` dan `HASIL MODEL` belum ada atau kosong, hasilnya harus dibuat dulu. Pastikan tiga file di `DATASET MURNI/` tersedia, lalu pilih salah satu cara:

**Lewat web:** buka tab **Jalankan program**, klik **Jalankan keduanya**. Urutannya `data.py` lalu `model.py`. Pelatihan dapat memakan waktu beberapa menit.

**Lewat terminal:**

```
python data.py
python model.py
```

Setelah selesai, jalankan web seperti di bagian *Menjalankan*.

## Panduan tab di web

| Tab | Isi |
|---|---|
| **Prediksi terkini** | Klik **Ambil prediksi sekarang** untuk mengambil data Open-Meteo dan menjalankan model. Menampilkan hasil (hujan atau tidak hujan), probabilitas, dan ambang batas. Di bawahnya: data yang dipakai untuk prediksi, periode data latih, validasi, dan tes, posisi nilai terkini terhadap sebaran data latih dan tes, grafik data per jam sebelumnya, grafik hubungan dua variabel (X dan Y), probabilitas model pada jam-jam sebelumnya, dan riwayat prediksi. |
| **Data** | Ringkasan preprocessing: jumlah baris per tahap, distribusi kelas, proporsi hujan per bulan, sebaran fitur menurut kelas, korelasi antarfitur. |
| **Model** | Metrik pada data test (akurasi, presisi, recall, F1, ROC-AUC, PR-AUC), matriks konfusi, kurva pelatihan, kurva ROC dan presisi-recall. |
| **Pengujian** | Linimasa prediksi pada data test dan eksplorasi ambang batas. Menggeser ambang di sini hanya untuk melihat pertukaran presisi dan recall, bukan untuk melaporkan hasil resmi. |
| **Jalankan program** | Menjalankan `data.py` dan `model.py` dari web, serta status berkas masukan dan keluaran. |

### Membaca tab Prediksi terkini

- Jam observasi dan jam berlaku ditampilkan di bagian atas. Prediksi berlaku 30 menit sejak waktu observasi.
- Tabel status per fitur menunjukkan apakah nilai terkini berada di dalam rentang data latih. Jika ada fitur di luar rentang, baca prediksinya dengan lebih hati-hati.
- Data terkini berasal dari model cuaca Open-Meteo, sedangkan data latih dari stasiun Weather Underground. Pergeseran sebaran antar sumber dapat terjadi.
- Grafik probabilitas pada jam-jam sebelumnya hanya gambaran perilaku model, bukan ukuran akurasi.

## Berkas keluaran penting

| Berkas | Dibuat oleh | Keterangan |
|---|---|---|
| `HASIL DATA/train_raw.csv`, `validation_raw.csv`, `test_raw.csv` | data.py | Pembagian data sebelum normalisasi |
| `HASIL DATA/train.csv`, `validation.csv`, `test.csv` | data.py | Pembagian data setelah normalisasi |
| `HASIL DATA/standard_scaler.pkl` | data.py | Scaler hasil latih pada data training |
| `HASIL DATA/data_report.json` | data.py | Rentang tanggal, jumlah baris, distribusi kelas |
| `HASIL MODEL/random_oversampling_tensorflow/model_tensorflow.keras` | model.py | Model terlatih |
| `HASIL MODEL/random_oversampling_tensorflow/hasil_evaluasi.json` | model.py | Metrik dan ambang batas |
| `HASIL MODEL/prediksi_openmeteo_terbaru.csv` | model.py | Prediksi terkini terakhir dari model.py |
| `HASIL MODEL/riwayat_prediksi_live.csv` | app.py | Riwayat setiap klik prediksi di web |

## Pemecahan masalah

| Masalah | Penyebab dan solusi |
|---|---|
| `ZoneInfoNotFoundError` saat mengambil prediksi | Paket `tzdata` belum terpasang. Jalankan `python -m pip install tzdata`. |
| Instalasi `tensorflow` gagal | Versi Python tidak didukung. Gunakan Python 3.12. |
| Pesan "... tidak ditemukan. Jalankan model.py terlebih dahulu" | Hasil pelatihan belum ada. Ikuti bagian *Urutan penggunaan pertama kali*. |
| Pesan "File tidak ditemukan" saat `data.py` | Periksa nama dan lokasi tiga file di `DATASET MURNI/`. |
| Prediksi gagal mengambil data | Periksa koneksi internet. API Open-Meteo kadang lambat atau tidak dapat dijangkau. |
| Grafik atau tabel kosong di tab Data atau Model | Jalankan `data.py` dan `model.py` dulu. |
| `streamlit` tidak dikenali | Lingkungan virtual belum aktif. Jalankan `.venv\Scripts\activate`, lalu gunakan `python -m streamlit run app.py`. |

## Catatan untuk GitHub

Disarankan membuat `.gitignore` berisi:

```
.venv/
__pycache__/
*.pyc
daftar_file.txt
HASIL MODEL/riwayat_prediksi_live.csv
```

GitHub menolak file di atas 100 MB. Periksa ukuran file CSV besar di `HASIL DATA/` sebelum mengunggah. Jika tidak ikut diunggah, orang lain dapat membuatnya ulang dengan menjalankan `data.py` dan `model.py`.

## Sumber data

- Weather Underground: fitur cuaca historis (data latih).
- NASA IMERG V07: estimasi curah hujan 30 menit untuk label.
- Open-Meteo: masukan prediksi terkini.
