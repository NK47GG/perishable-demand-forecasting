# Laporan Audit Teknis & Penyempurnaan Metodologi Skripsi

**Proyek:** Peramalan Permintaan Berbasis Machine Learning Gradient Boosting (XGBoost) dan Simulasi Monte Carlo untuk Optimasi Persediaan *Perishable Goods* pada UMKM  
**File yang Diaudit & Diperbarui:**
- [skripsi_xgboost_montecarlo_perishable.ipynb](file:///D:/Niko/Projek/Peramalan%20Permintaan%20berbasis%20Machine%20Learning/skripsi_xgboost_montecarlo_perishable.ipynb)
- [app.py](file:///D:/Niko/Projek/Peramalan%20Permintaan%20berbasis%20Machine%20Learning/app.py)
- [requirements.txt](file:///D:/Niko/Projek/Peramalan%20Permintaan%20berbasis%20Machine%20Learning/requirements.txt)

---

## 1. Temuan Audit *Data Leakage* & Perbaikan

Sebelum audit, ditemukan **4 sumber *data leakage* dan *misalignment* waktu** yang berpotensi melemahkan validitas Bab 4 saat diuji dosen penguji:

| No | Jenis Cacat | Lokasi Lama | Dampak Metodologis | Solusi Hasil Perbaikan |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Multi-Step Horizon Lookahead** | `simulate_perishable_inventory` (`.ipynb` Cell 7) & `simulate_perishable` (`app.py`) | Saat memesan pada akhir hari $t$, kode menjumlahkan prediksi 1-step-ahead `forecast_cal[t:t+L+R]` yang fitur `lag_1`/`roll_mean_7`-nya memakai realisasi permintaan masa depan ($y_{t+1}, y_{t+2}$) di Test Set. | Implementasi **Direct Multi-Step Models ($h = 1 \dots L+R$)** dengan fungsi `build_full_calendar_features(..., horizon=h)` sehingga seluruh lag, statistik rolling, fitur TSB, dan trafik toko digeser minimal `shift(h)`. |
| 2 | **Off-by-One Protection Window** | `.ipynb` Cell 7 & `app.py` baris 169–175 | Pemesanan dilakukan di *akhir hari* $t$, tetapi horizon menjumlahkan mulai dari hari $t$ (yang sudah lewat) dan membuang hari terakhir proteksi $t+L+R$. | Horizon proteksi dikoreksi tegas menjadi **$[t + 1,\; t + L + R]$**. |
| 3 | **Kalibrasi $z^*$ & `init_stock` pada Test Set** | `.ipynb` Cell 9 & `app.py` baris 128 | `init_stock` memakai rata-rata prediksi seluruh Test Set; `best_z` dipilih pada Test Set lalu dipakai kembali pada klaim *Out-of-Sample Backtest*. | **`init_stock`** dihitung kausal dari rata-rata historis pra-horizon (`Train` / `Train+Val`). **`z*` dikunci secara *ex-ante* di Validation Horizon** memakai *Out-of-Fold (OOF) Train Residuals* sebelum menguji Test Set. |
| 4 | **Misalignment Kalender `lag_7` (33%)** | `build_features` di atas `daily_open` | Menghapus 37 `closed_days` sebelum `.shift(7)` membuat **33,0% `lag_7` jatuh pada hari-dalam-minggu yang salah** (mis. Minggu memprediksi dari Sabtu). | Seluruh fitur dihitung di atas **indeks kalender penuh (`all_dates`)** dengan hari tutup diset `NaN` pada seri permintaan (`y_open_nan`), sehingga `shift(7 * k)` **100,0% tepat hari-dalam-minggu**. |

**Bukti Verifikasi:** *Automated Canary Future-Masking Test* (`run_canary_leakage_audit()`) merusak seluruh nilai permintaan & trafik toko setelah titik keputusan $t$ (`t+1` s/d akhir) menjadi `999999.0` dan memverifikasi bahwa vektor fitur target tanggal $t + h$ ($h = 1, 2, 3$) berubah sebesar **0,000000000000** (`atol=1e-12`).

---

## 2. Verifikasi Logika FIFO / FEFO *Perishable Goods*

Tiga perbaikan inti pada mekanika inventori *perishable* telah diimplementasikan dan diverifikasi:

1. **Pelacakan *Remaining Shelf Life (RSL)* Eksplisit:**
   - Kohort `cohorts[:, r]` mewakili stok dengan sisa umur simpan $r + 1$ hari (`r = 0` kedaluwarsa malam ini, `r = shelf_life - 1` stok paling segar).
   - Penuaan tetap berjalan setiap malam **termasuk pada hari toko tutup**.
   - Konservasi massa stok $(\text{Stok Awal} + \text{Kedatangan}) = (\text{Terpenuhi} + \text{Kedaluwarsa} + \text{Stok Akhir})$ diverifikasi dengan `assert mass_err < 1e-8`.
2. **Perbaikan *Bug* Review Terlewat saat Hari Tutup (*Anti-Skip Periodic Review*):**
   - Logika lama `(t % review_period == 0) and (is_open == 1)` melewatkan jadwal pesan secara permanen ketika hari review jatuh pada hari tutup.
   - Diganti dengan penghitung `days_since_review` sehingga pemesanan dilakukan pada hari buka pertama yang memenuhi `days_since_review >= review_period`.
3. **Koreksi *Lead-Time Outdating / EWA* (Broekmeulen & van Donselaar, 2009):**
   - Fungsi `estimate_leadtime_outdating()` memproyeksikan stok berumur pendek yang pasti kedaluwarsa selama *lead time* sebelum pesanan baru tiba dan menguranginya dari *effective inventory position*.
4. **Pembuktian Empiris FEFO vs FIFO (Tabel 7):**
   - Fungsi `compare_fefo_vs_fifo_stochastic_rsl()` melacak matriks batch 2D `(arrival_age, rsl)` dengan *Common Random Numbers (CRN)*:
     - Saat seluruh pengiriman datang dengan kesegaran konstan (`freshness_drop_prob = 0.0`), hasil **FEFO dan FIFO identik** secara matematis.
     - Saat pengiriman supplier memiliki variasi sisa umur simpan (`freshness_drop_prob > 0.0`), **FEFO** mengonsumsi stok dengan RSL terpendek lebih dulu sehingga menekan *waste rate* dan total biaya.

---

## 3. Optimasi Akurasi XGBoost (Item *Intermittent* `tomatoes` & `cream`) Tanpa Overfitting

Temuan eksplorasi data menunjukkan mengapa model lama sempat kalah dari MA-7 pada `tomatoes` (WAPE `51.61%` vs `50.86%`):
- **`tomatoes`:** hanya berasal dari 1 menu (`SANDWICH COMPLET`), **12,0%** bernilai nol di hari buka (**50,5%** nol di hari Minggu), dan mengalami lonjakan Sabtu ~3,2× pada *Summer Peak* (Juli–Agustus).
- **`cream`:** berasal dari 2 menu *pastry* akhir pekan, **18,7%** nol di hari buka (**33,7%** nol di hari Selasa).
- Model lama melatih kedua item miring ke kanan (*right-skewed*) ini memakai `reg:squarederror` (L2/Mean), fitur *noise* (`day_of_month`), serta pencarian hiperparameter sampai `max_depth=5`, `min_child_weight=1`, dan `n_estimators=400` tanpa *early stopping*.

**Strategi Perbaikan Tanpa Overfitting:**
- Menambahkan fitur kausal khusus *intermittent*: **`tsb_prob_ewm`**, **`tsb_size_ewm`**, **`tsb_forecast`** (*Teunter-Syntetos-Babai*), **`same_dow_nonzero_4w`**, **`same_dow_median_4w`**, **`roll_median_7/14`**, **`seasonal_dow_proj`**, dan **`store_traffic_ratio_7_28`**.
- Menghapus fitur *noise* (`day_of_month`, `week_of_year`).
- Membandingkan 5 keluarga fungsi objektif ramah data miring & intermittent: **`reg:absoluteerror` (L1/MAE)**, **`reg:pseudohubererror`**, **`reg:tweedie` ($p=1.2$ dan $p=1.5$)**, dan **`reg:squarederror` (L2)**.
- Menggunakan pohon dangkal ter-regularisasi ketat (`max_depth` $\in \{2, 3\}$, `min_child_weight` $\in \{5, 8, 10\}$, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.2`, `reg_lambda=5.0`) dengan ***Early Stopping*** pada konstruktor XGBoost (kompatibel XGBoost 2.x/3.x).
- Memilih konfigurasi menggunakan skor gabungan `0.55 * Val_WAPE + 0.35 * CV_WAPE + 0.10 * max(0, Val_WAPE - Train_WAPE)` serta menampilkan perbandingan `Train WAPE | Val WAPE | Test WAPE` secara transparan di `.ipynb` dan `app.py`.
- Mengganti bootstrap residual homoskedastik dengan **2-Stratum Empirical Bootstrap (Weekday vs Weekend)** agar tidak terjadi bias pemotongan nol pada hari sepi.

---

## 4. Panduan Eksekusi Google Colab & Demo Sidang (`app.py`)

### A. Google Colab (1-Klik *Run All*)
1. Unggah `skripsi_xgboost_montecarlo_perishable.ipynb` ke Google Colab (dan opsional unggah juga `French Bakery Daily Sales with Recipes.zip` ke panel file `/content`).
2. Jika ZIP belum diletakkan di `/content`, sel pertama akan otomatis memunculkan tombol **Upload File** di Colab dan mengekstrak 5 CSV ke `./data/`.
3. Klik **Runtime → Run all**. Seluruh output otomatis tersimpan:
   - **6 Grafik Bab 4 (300 DPI):** `output_bab4/figures/fig1_*.png` s/d `fig6_*.png`
   - **7 Tabel CSV Bab 4:** `output_bab4/tables/tabel_1_*.csv` s/d `tabel_7_*.csv`
   - **Workbook Excel Multi-Sheet:** `output_bab4/tables/Rekap_Tabel_Bab4_Skripsi.xlsx`
   - **Arsip Download Cepat:** `output_bab4_skripsi.zip`

### B. Dashboard Streamlit Demo Sidang
```bash
pip install -r requirements.txt
streamlit run app.py
```
`app.py` otomatis mengekstrak `French Bakery Daily Sales with Recipes.zip` bila folder `data/` belum tersedia, lalu melatih model *multi-horizon* ($h = 1 \dots 12$) satu kali dalam cache agar penggeseran slider *lead time* dan *review period* di sidebar berjalan instan.
