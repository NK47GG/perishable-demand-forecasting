# Optimasi Persediaan *Perishable Goods* UMKM — XGBoost & Monte Carlo (FEFO-EWA)

Sistem peramalan permintaan bahan baku mudah rusak (*perishable goods*) dan optimasi persediaan berbasis **Hybrid XGBoost Multi-Horizon (Anti-Overfitting, Zero Data Leakage)** dan **Simulasi Monte Carlo FEFO-EWA (*2-Stratum Weekday/Weekend Bootstrap*)**.

## Fitur Utama
- **Bebas Data Leakage (Causal Direct Multi-Step `h = 1..12`):** Seluruh fitur kalender, lag *same-day-of-week*, rolling statistics, fitur *intermittent* (TSB), dan matriks horizon hanya memakai data yang tersedia pada akhir hari `t`.
- **Anti-Overfitting & Seleksi Objektif Otomatis:** Membandingkan `L1_MAE`, `PseudoHuber`, `Tweedie_1.2`, `Tweedie_1.5`, dan `L2_MSE` dengan *early stopping* pada himpunan validasi.
- **Simulasi Monte Carlo FEFO-EWA:** Melacak umur simpan per kohor (*First-Expired, First-Out*), memperhitungkan *Expected Outdating / Waste Approximation (EWA)*, dan mengkalibrasi *safety factor* `z*` secara *ex-ante* di horizon validasi sebelum diuji pada *Blind Out-of-Sample Backtest*.
- **Dashboard Interaktif Streamlit (`app.py`):** Otomatis mengekstrak dataset `French Bakery Daily Sales with Recipes.zip`, menyediakan slider parameter persediaan (`shelf life`, `lead time`, `review period`, `ordering cost`, `stockout penalty`, jumlah iterasi MC), 3 tab analisis, serta tombol unduh CSV hasil simulasi.

## Struktur File
- `app.py` — Dashboard interaktif Streamlit untuk demo dan simulasi real-time.
- `skripsi_xgboost_montecarlo_perishable.ipynb` — Notebook lengkap (siap dijalankan di Google Colab) beserta auto-export grafik 300 DPI dan tabel Excel Bab 4.
- `French Bakery Daily Sales with Recipes.zip` — Dataset utama berisi 5 CSV (`sales_daily.csv`, `recipes.csv`, `ingredients.csv`, `closed_days.csv`, `prices.csv`).
- `requirements.txt` — Daftar dependensi Python.
- `LAPORAN_AUDIT_TEKNIS_SKRIPSI.md` — Dokumentasi audit teknis (zero-leakage, FEFO/FIFO, dan anti-overfitting).

## Cara Menjalankan secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan otomatis mengekstrak file `French Bakery Daily Sales with Recipes.zip` ke folder `./data/` saat pertama kali dijalankan.
