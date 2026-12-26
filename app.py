"""
Dashboard Interaktif Demo Sidang Skripsi (Zero Data Leakage & FEFO-EWA):
Peramalan Permintaan Berbasis Machine Learning Gradient Boosting (XGBoost)
dan Simulasi Monte Carlo untuk Optimasi Persediaan Perishable Goods pada UMKM

Cara menjalankan:
1. Install library: pip install -r requirements.txt
2. Pastikan file 'French Bakery Daily Sales with Recipes.zip' ATAU folder ./data/
   berisi 5 file CSV (sales_daily.csv, recipes.csv, ingredients.csv, closed_days.csv, prices.csv)
3. Jalankan: streamlit run app.py
"""

import shutil
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import xgboost as xgb
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

st.set_page_config(
    page_title="Optimasi Persediaan Perishable UMKM — XGBoost & Monte Carlo (FEFO)",
    page_icon="🥐",
    layout="wide",
)

DATA_DIR = Path("data")
REQUIRED_CSVS = [
    "sales_daily.csv",
    "recipes.csv",
    "ingredients.csv",
    "closed_days.csv",
    "prices.csv",
]
TARGET_INGREDIENTS = ["milk", "tomatoes", "ham", "cream", "eggs"]
WARMUP_CAL_DAYS = 56
MAX_SUPPORTED_H = 12  # Mendukung slider Lead Time (1..5) + Review Period (1..7) tanpa retrain
RANDOM_SEED = 42

FR_HOLIDAYS = set(pd.to_datetime([
    "2021-01-01", "2021-04-05", "2021-05-01", "2021-05-08", "2021-05-13",
    "2021-05-24", "2021-07-14", "2021-08-15", "2021-11-01", "2021-11-11", "2021-12-25",
    "2022-01-01", "2022-04-18", "2022-05-01", "2022-05-08", "2022-05-26",
    "2022-06-06", "2022-07-14", "2022-08-15", "2022-11-01", "2022-11-11", "2022-12-25",
]))


def ensure_data_extracted(data_dir: Path = DATA_DIR) -> bool:
    """Otomatis mengekstrak file ZIP dataset di folder kerja bila data/ belum lengkap."""
    if all((data_dir / f).exists() for f in REQUIRED_CSVS):
        return True
    candidate_zips = sorted(
        Path(".").glob("*.zip"),
        key=lambda p: (0 if "bakery" in p.name.lower() else 1, p.name.lower()),
    )
    for zp in candidate_zips:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names_lower = {Path(n).name.lower(): n for n in zf.namelist() if not n.endswith("/")}
                if "sales_daily.csv" not in names_lower:
                    continue
                data_dir.mkdir(parents=True, exist_ok=True)
                for fname in REQUIRED_CSVS:
                    if fname.lower() in names_lower:
                        with zf.open(names_lower[fname.lower()]) as src, open(data_dir / fname, "wb") as dst:
                            shutil.copyfileobj(src, dst)
            if all((data_dir / f).exists() for f in REQUIRED_CSVS):
                return True
        except Exception:
            continue
    return False


@st.cache_data(show_spinner="Memuat dataset & mengonversi MRP bahan baku (kalender penuh)...")
def load_and_prepare_data():
    sales = pd.read_csv(DATA_DIR / "sales_daily.csv", parse_dates=["date"])
    recipes = pd.read_csv(DATA_DIR / "recipes.csv")
    ingredients = pd.read_csv(DATA_DIR / "ingredients.csv")
    closed_days = pd.read_csv(DATA_DIR / "closed_days.csv", parse_dates=["date"])

    all_dates = pd.date_range(sales["date"].min(), sales["date"].max(), freq="D")
    closed_set = set(closed_days["date"])

    merged = sales.merge(recipes, on="article", how="inner")
    merged["kg_used"] = merged["quantity"] * merged["kg_per_unit"]
    daily_all = (
        merged.groupby(["date", "ingredient"])["kg_used"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(all_dates, fill_value=0.0)
        .sort_index()
    )
    daily_total_qty = (
        sales.groupby("date")["quantity"]
        .sum()
        .reindex(all_dates, fill_value=0.0)
        .sort_index()
    )
    return daily_all, daily_total_qty, ingredients, closed_set, all_dates


def build_calendar_horizon_features(
    y_cal: pd.Series,
    total_qty_cal: pd.Series,
    closed_set: set,
    horizon: int = 1,
) -> pd.DataFrame:
    """
    Fitur kalender penuh bebas lookahead leakage untuk target u = t + horizon
    menggunakan informasi yang tersedia pada akhir hari t (<= u - horizon).
    """
    assert horizon >= 1
    idx = y_cal.index
    # DatetimeIndex.isin mengembalikan ndarray -> bungkus pd.Series agar .shift/.where aman
    is_open_s = pd.Series((~idx.isin(closed_set)).astype(int), index=idx)
    y_open_nan = y_cal.where(is_open_s == 1, np.nan)
    tot_open_nan = total_qty_cal.where(is_open_s == 1, np.nan)

    df = pd.DataFrame({"y": y_cal.astype(float), "is_open": is_open_s}, index=idx)

    # Known calendar & store-schedule covariates (tanpa fitur noise day_of_month / week_of_year)
    df["dow"] = idx.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_sunday"] = (df["dow"] == 6).astype(int)
    df["dow_sin"] = np.sin(2.0 * np.pi * df["dow"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["dow"] / 7.0)
    month = idx.month
    df["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    df["is_summer_peak"] = month.isin([7, 8]).astype(int)
    df["is_holiday"] = idx.isin(FR_HOLIDAYS).astype(int)
    df["prev_day_closed"] = (1 - is_open_s.shift(1).fillna(1)).astype(int)
    df["next_day_closed"] = (1 - is_open_s.shift(-1).fillna(1)).astype(int)

    # Cutoff informasi kausal (<= u - horizon)
    base = y_open_nan.shift(horizon)
    tot_base = tot_open_nan.shift(horizon)
    base_ff = base.ffill()

    # Exact calendar same-DOW lags (100% tepat hari-dalam-minggu)
    k0 = int(np.ceil(horizon / 7.0))
    same_dow_cols_8 = pd.concat([y_open_nan.shift(7 * k) for k in range(k0, k0 + 8)], axis=1)
    same_dow_cols_4 = same_dow_cols_8.iloc[:, :4]
    df["same_dow_mean_4w"] = same_dow_cols_4.mean(axis=1)
    df["same_dow_median_4w"] = same_dow_cols_4.median(axis=1)
    df["same_dow_mean_8w"] = same_dow_cols_8.mean(axis=1)
    df["cal_same_dow_1"] = y_open_nan.shift(7 * k0).fillna(df["same_dow_mean_4w"])

    # Rolling & level statistics pada hari buka
    df["last_open_y"] = base_ff
    df["prev2_open_y"] = y_open_nan.shift(horizon + 1).ffill()
    df["roll_mean_7"] = base.rolling(7, min_periods=2).mean()
    df["roll_median_7"] = base.rolling(7, min_periods=2).median()
    df["roll_mean_14"] = base.rolling(14, min_periods=2).mean()
    df["roll_median_14"] = base.rolling(14, min_periods=2).median()
    df["roll_mean_28"] = base.rolling(28, min_periods=2).mean()
    df["roll_std_14"] = base.rolling(14, min_periods=2).std()
    df["ewm_mean_7"] = base_ff.ewm(span=7, adjust=False).mean()
    df["seasonal_dow_proj"] = df["same_dow_mean_4w"] * (
        df["roll_mean_14"] / (df["roll_mean_28"] + 1e-6)
    )

    # Fitur kausal intermittent (Teunter-Syntetos-Babai / TSB)
    is_pos = (y_cal > 0).astype(float).where(is_open_s == 1, np.nan).shift(horizon)
    pos_only = y_cal.where((is_open_s == 1) & (y_cal > 0), np.nan).shift(horizon)
    df["tsb_prob_ewm"] = is_pos.ffill().ewm(alpha=0.15, adjust=False).mean()
    df["tsb_size_ewm"] = pos_only.ffill().fillna(0.0).ewm(alpha=0.15, adjust=False).mean()
    df["tsb_forecast"] = df["tsb_prob_ewm"] * df["tsb_size_ewm"]
    same_dow_nz_4 = pd.concat(
        [(y_open_nan.shift(7 * k) > 0).astype(float).where(y_open_nan.shift(7 * k).notna(), np.nan) for k in range(k0, k0 + 4)],
        axis=1,
    )
    df["same_dow_nonzero_4w"] = same_dow_nz_4.mean(axis=1).astype(float)

    # Momentum trafik makro toko (kausal)
    df["store_traffic_ratio_7_28"] = (
        tot_base.rolling(7, min_periods=2).mean()
        / (tot_base.rolling(28, min_periods=5).mean() + 1e-6)
    )
    for col in df.columns:
        if col != "is_open":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def _calc_wape(y_true, y_pred) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    denom = float(np.sum(yt))
    return float(np.sum(np.abs(yt - yp)) / denom * 100.0) if denom > 0 else np.nan


def _fit_xgb_es(X_tr, y_tr, X_va, y_va, params: dict, es_rounds: int = 30):
    """Kompatibel XGBoost 2.x/3.x: early_stopping_rounds di konstruktor."""
    m = xgb.XGBRegressor(**params, early_stopping_rounds=es_rounds)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    bi = getattr(m, "best_iteration", None)
    bn = int(bi + 1) if bi is not None else int(params["n_estimators"])
    return m, max(25, min(int(params["n_estimators"]), bn))


def _fit_xgb_final(X_all, y_all, params: dict, n_trees: int):
    p_clean = {k: v for k, v in params.items() if k not in ("early_stopping_rounds", "eval_metric")}
    p_clean["n_estimators"] = max(25, int(n_trees))
    m = xgb.XGBRegressor(**p_clean)
    m.fit(X_all, y_all, verbose=False)
    return m


def _build_horizon_matrix(models_by_h, full_feats_by_h, fcols, cal_dates_subset, all_dates, max_h):
    T = len(cal_dates_subset)
    F = np.zeros((T, max_h), dtype=float)
    last_idx = all_dates[-1]
    for h in range(1, max_h + 1):
        target_dates = cal_dates_subset + pd.Timedelta(days=h)
        valid_mask = target_dates <= last_idx
        if np.any(valid_mask):
            df_h = full_feats_by_h[h].loc[target_dates[valid_mask], fcols].ffill().bfill().fillna(0.0)
            F[valid_mask, h - 1] = np.maximum(0.0, models_by_h[h].predict(df_h))
    return F


@st.cache_data(show_spinner="Melatih model XGBoost Multi-Horizon (anti-overfitting, h=1..12)...")
def train_xgboost_for_ingredient(
    ing_name: str,
    _daily_all: pd.DataFrame,
    _daily_total_qty: pd.Series,
    _closed_set: set,
    _all_dates: pd.DatetimeIndex,
    max_h: int = MAX_SUPPORTED_H,
):
    y_cal = _daily_all[ing_name]
    full_feats_by_h = {
        h: build_calendar_horizon_features(y_cal, _daily_total_qty, _closed_set, horizon=h)
        for h in range(1, max_h + 1)
    }
    fcols = [c for c in full_feats_by_h[1].columns if c not in ("y", "is_open")]

    post_h1 = full_feats_by_h[1].iloc[WARMUP_CAL_DAYS:]
    df_open = post_h1[post_h1["is_open"] == 1].drop(columns=["is_open"]).dropna()
    n_total = len(df_open)
    n_tr = int(n_total * 0.70)
    n_va = int(n_total * 0.15)

    tr_dates = df_open.index[:n_tr]
    va_dates = df_open.index[n_tr : n_tr + n_va]
    te_dates = df_open.index[n_tr + n_va :]
    trva_dates = tr_dates.union(va_dates)

    X_tr, y_tr = df_open.loc[tr_dates, fcols], df_open.loc[tr_dates, "y"]
    X_va, y_va = df_open.loc[va_dates, fcols], df_open.loc[va_dates, "y"]
    X_te, y_te = df_open.loc[te_dates, fcols], df_open.loc[te_dates, "y"]
    X_trva, y_trva = df_open.loc[trva_dates, fcols], df_open.loc[trva_dates, "y"]

    base = dict(
        n_estimators=600, max_depth=3, min_child_weight=6, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.80, reg_alpha=0.20, reg_lambda=5.0,
        random_state=RANDOM_SEED, n_jobs=-1,
    )
    candidates = [
        ("L1_MAE", dict(base, objective="reg:absoluteerror", eval_metric="mae")),
        ("PseudoHuber", dict(base, objective="reg:pseudohubererror", huber_slope=0.5, eval_metric="mae")),
        ("Tweedie_1.2", dict(base, objective="reg:tweedie", tweedie_variance_power=1.2, eval_metric="mae")),
        ("Tweedie_1.5", dict(base, objective="reg:tweedie", tweedie_variance_power=1.5, eval_metric="mae")),
        ("L2_MSE", dict(base, objective="reg:squarederror", eval_metric="mae")),
    ]

    best_score = float("inf")
    best_label, best_params, best_n_h1, best_m_val = None, None, 100, None
    for label, params in candidates:
        mv, bn = _fit_xgb_es(X_tr, y_tr, X_va, y_va, params, es_rounds=30)
        tr_w = _calc_wape(y_tr, mv.predict(X_tr))
        va_w = _calc_wape(y_va, mv.predict(X_va))
        score = va_w + 0.15 * max(0.0, va_w - tr_w)
        if score < best_score:
            best_score = score
            best_label, best_params, best_n_h1, best_m_val = label, params, bn, mv

    # Latih Direct Multi-Step models h = 1 .. max_h (Validation & Final)
    models_val_h = {1: best_m_val}
    models_fin_h = {1: _fit_xgb_final(X_trva, y_trva, best_params, int(round(best_n_h1 * 1.10)))}
    for h in range(2, max_h + 1):
        df_h = full_feats_by_h[h]
        Xh_tr = df_h.loc[tr_dates, fcols].ffill().bfill().fillna(0.0)
        yh_tr = df_h.loc[tr_dates, "y"]
        Xh_va = df_h.loc[va_dates, fcols].ffill().bfill().fillna(0.0)
        yh_va = df_h.loc[va_dates, "y"]
        Xh_trva = df_h.loc[trva_dates, fcols].ffill().bfill().fillna(0.0)
        yh_trva = df_h.loc[trva_dates, "y"]
        mv_h, bn_h = _fit_xgb_es(Xh_tr, yh_tr, Xh_va, yh_va, best_params, es_rounds=30)
        models_val_h[h] = mv_h
        models_fin_h[h] = _fit_xgb_final(Xh_trva, yh_trva, best_params, int(round(bn_h * 1.10)))

    tr_pred = np.maximum(0.0, models_fin_h[1].predict(X_trva))
    va_pred = np.maximum(0.0, models_val_h[1].predict(X_va))
    te_pred = np.maximum(0.0, models_fin_h[1].predict(X_te))

    # OOF Train Residuals (dipisah WD/WE) untuk kalibrasi z* ex-ante pada Validation Horizon
    tscv = TimeSeriesSplit(n_splits=4)
    oof_res_list, oof_dow_list = [], []
    for f_idx, (tri, cvi) in enumerate(tscv.split(X_tr)):
        if f_idx == 0:
            continue
        mf = _fit_xgb_final(X_tr.iloc[tri], y_tr.iloc[tri], best_params, max(25, int(round(best_n_h1 * 0.85))))
        oof_res_list.append(y_tr.iloc[cvi].values - np.maximum(0.0, mf.predict(X_tr.iloc[cvi])))
        oof_dow_list.append(np.asarray(tr_dates[cvi].dayofweek))
    oof_res = np.concatenate(oof_res_list)
    oof_dow = np.concatenate(oof_dow_list)
    oof_res_wd = oof_res[oof_dow < 5]
    oof_res_we = oof_res[oof_dow >= 5] if np.sum(oof_dow >= 5) >= 5 else oof_res

    # Out-of-sample Validation Residuals (dipisah WD/WE) untuk evaluasi Test Horizon
    val_res = y_va.values - va_pred
    va_dow = np.asarray(va_dates.dayofweek)
    val_res_wd = val_res[va_dow < 5]
    val_res_we = val_res[va_dow >= 5] if np.sum(va_dow >= 5) >= 5 else val_res

    # Kalender & Matriks Multi-Step Kausal (Validation & Test)
    va_cal = pd.date_range(va_dates.min(), va_dates.max(), freq="D")
    va_is_open = np.array([0 if d in _closed_set else 1 for d in va_cal], dtype=int)
    f_va_1cal = pd.Series(va_pred, index=va_dates).reindex(va_cal, fill_value=0.0).to_numpy(dtype=float)
    F_va_horizon = _build_horizon_matrix(models_val_h, full_feats_by_h, fcols, va_cal, _all_dates, max_h)

    te_cal = pd.date_range(te_dates.min(), te_dates.max(), freq="D")
    te_is_open = np.array([0 if d in _closed_set else 1 for d in te_cal], dtype=int)
    f_te_1cal = pd.Series(te_pred, index=te_dates).reindex(te_cal, fill_value=0.0).to_numpy(dtype=float)
    a_te_cal = pd.Series(y_te.values, index=te_dates).reindex(te_cal, fill_value=0.0).to_numpy(dtype=float)
    F_te_horizon = _build_horizon_matrix(models_fin_h, full_feats_by_h, fcols, te_cal, _all_dates, max_h)

    metrics = {
        "MAE": float(mean_absolute_error(y_te, te_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_te, te_pred))),
        "Train_WAPE": _calc_wape(y_trva, tr_pred),
        "Val_WAPE": _calc_wape(y_va, va_pred),
        "Test_WAPE": _calc_wape(y_te, te_pred),
        "R2": float(r2_score(y_te, te_pred)),
        "MA7_WAPE": _calc_wape(y_te, df_open.loc[te_dates, "roll_mean_7"]),
        "TSB_WAPE": _calc_wape(y_te, df_open.loc[te_dates, "tsb_forecast"]),
        "CalLag7_WAPE": _calc_wape(y_te, df_open.loc[te_dates, "cal_same_dow_1"]),
    }
    fi = pd.Series(models_fin_h[1].feature_importances_, index=fcols).sort_values(ascending=False)

    return {
        "best_label": best_label,
        "best_n_trees": best_n_h1,
        "test_dates": te_dates,
        "y_test": y_te.values,
        "y_pred": te_pred,
        "oof_res_wd": oof_res_wd,
        "oof_res_we": oof_res_we,
        "val_res": val_res,
        "val_res_wd": val_res_wd,
        "val_res_we": val_res_we,
        "va_cal": va_cal,
        "va_is_open": va_is_open,
        "f_va_1cal": f_va_1cal,
        "F_va_horizon": F_va_horizon,
        "te_cal": te_cal,
        "te_is_open": te_is_open,
        "f_te_1cal": f_te_1cal,
        "a_te_cal": a_te_cal,
        "F_te_horizon": F_te_horizon,
        "hist_mean_tr": float(y_tr.mean()),
        "hist_mean_trva": float(y_trva.mean()),
        "metrics": metrics,
        "fi": fi,
    }


def estimate_leadtime_outdating(cohorts_rsl, pipeline_lt, exp_demands_lt):
    sim_c = cohorts_rsl.copy()
    M = sim_c.shape[1]
    outdated = np.zeros(sim_c.shape[0], dtype=float)
    for step, exp_d in enumerate(exp_demands_lt):
        if step < pipeline_lt.shape[1]:
            sim_c[:, M - 1] += pipeline_lt[:, step]
        rem = np.full(sim_c.shape[0], float(exp_d), dtype=float)
        for r in range(M):
            take = np.minimum(sim_c[:, r], rem)
            sim_c[:, r] -= take
            rem -= take
        outdated += sim_c[:, 0]
        if M > 1:
            sim_c[:, :-1] = sim_c[:, 1:]
        sim_c[:, M - 1] = 0.0
    return outdated


def simulate_perishable_fefo(
    f_cal_1step,
    F_horizon,
    cal_dates,
    is_open_cal,
    res_wd,
    res_we,
    shelf_life,
    unit_cost,
    z_factor,
    hist_daily_mean,
    lead_time=1,
    review_period=2,
    n_sims=1000,
    ordering_cost=2.5,
    holding_rate_day=0.005,
    stockout_mult=2.5,
    use_ewa=True,
    static_target=None,
    actual_demand_cal=None,
    seed=RANDOM_SEED,
):
    T = len(f_cal_1step)
    rng = np.random.default_rng(seed)
    dow_arr = np.asarray(cal_dates.dayofweek)
    is_we = dow_arr >= 5

    res_wd = np.asarray(res_wd, dtype=float)
    res_we = np.asarray(res_we, dtype=float) if len(res_we) > 1 else res_wd
    std_wd = float(np.std(res_wd, ddof=1)) if len(res_wd) > 1 else 0.0
    std_we = float(np.std(res_we, ddof=1)) if len(res_we) > 1 else std_wd

    if actual_demand_cal is not None:
        demand_paths = np.asarray(actual_demand_cal, dtype=float).reshape(1, T)
        n_run = 1
    else:
        err_wd = rng.choice(res_wd, size=(n_sims, T), replace=True)
        err_we = rng.choice(res_we, size=(n_sims, T), replace=True)
        sampled_err = np.where(is_we.reshape(1, T), err_we, err_wd)
        demand_paths = np.maximum(0.0, np.asarray(f_cal_1step).reshape(1, T) + sampled_err) * np.asarray(is_open_cal).reshape(1, T)
        n_run = n_sims

    c_h = unit_cost * holding_rate_day
    c_s = unit_cost * stockout_mult
    c_w = unit_cost

    init_stock = max(0.0, float(hist_daily_mean) * float(lead_time + 0.5 * review_period))
    cohorts = np.zeros((n_run, shelf_life), dtype=float)
    fresh_slots = max(1, min(shelf_life, review_period))
    for k in range(fresh_slots):
        cohorts[:, shelf_life - 1 - k] = init_stock / fresh_slots

    pipeline = np.zeros((n_run, T + lead_time + 2), dtype=float)
    order_c = np.zeros(n_run)
    hold_c = np.zeros(n_run)
    short_c = np.zeros(n_run)
    spoil_c = np.zeros(n_run)
    tot_d = np.zeros(n_run)
    tot_m = np.zeros(n_run)
    tot_sp = np.zeros(n_run)
    tot_arr = np.zeros(n_run)
    days_since_review = review_period

    for t in range(T):
        arr = pipeline[:, t]
        cohorts[:, shelf_life - 1] += arr
        tot_arr += arr

        d = demand_paths[:, t]
        rem_d = d.copy()
        for r in range(shelf_life):
            take = np.minimum(cohorts[:, r], rem_d)
            cohorts[:, r] -= take
            rem_d -= take
        unmet = rem_d
        tot_d += d
        tot_m += (d - unmet)
        short_c += unmet * c_s

        expired = cohorts[:, 0].copy()
        tot_sp += expired
        spoil_c += expired * c_w
        if shelf_life > 1:
            cohorts[:, :-1] = cohorts[:, 1:]
        cohorts[:, shelf_life - 1] = 0.0

        on_hand = cohorts.sum(axis=1)
        hold_c += on_hand * c_h

        days_since_review += 1
        if (is_open_cal[t] == 1) and (days_since_review >= review_period):
            days_since_review = 0
            H = lead_time + review_period
            h_avail = min(H, T - 1 - t)
            if h_avail > 0:
                if static_target is not None:
                    S_t = float(static_target)
                    exp_vec = np.array([hist_daily_mean * is_open_cal[t + h] for h in range(1, h_avail + 1)], dtype=float)
                else:
                    exp_vec = np.array([
                        max(0.0, float(F_horizon[t, h - 1])) * is_open_cal[t + h]
                        for h in range(1, h_avail + 1)
                    ], dtype=float)
                    var_h = sum(
                        ((std_we ** 2) if is_we[t + h] else (std_wd ** 2)) * is_open_cal[t + h]
                        for h in range(1, h_avail + 1)
                    )
                    S_t = max(0.0, float(np.sum(exp_vec)) + z_factor * np.sqrt(var_h))

                in_transit = pipeline[:, t + 1 : t + lead_time].sum(axis=1) if lead_time > 1 else np.zeros(n_run)
                if use_ewa and (static_target is None):
                    lt_h = min(lead_time, h_avail)
                    est_waste = estimate_leadtime_outdating(cohorts, pipeline[:, t + 1 : t + 1 + lt_h], exp_vec[:lt_h])
                else:
                    est_waste = np.zeros(n_run)

                eff_ip = np.maximum(0.0, on_hand + in_transit - est_waste)
                oq = np.maximum(0.0, S_t - eff_ip)
                order_c += (oq > 1e-6).astype(float) * ordering_cost
                pipeline[:, t + lead_time] += oq

    tot_c = order_c + hold_c + short_c + spoil_c
    fr = np.where(tot_d > 0, tot_m / tot_d * 100.0, 100.0)
    wr = np.where((tot_arr + init_stock) > 0, tot_sp / (tot_arr + init_stock) * 100.0, 0.0)
    return {
        "z_factor": float(z_factor),
        "expected_total_cost": float(np.mean(tot_c)),
        "ordering_cost": float(np.mean(order_c)),
        "holding_cost": float(np.mean(hold_c)),
        "stockout_cost": float(np.mean(short_c)),
        "spoilage_cost": float(np.mean(spoil_c)),
        "fill_rate_pct": float(np.mean(fr)),
        "waste_rate_pct": float(np.mean(wr)),
    }


# ==============================================================================
# UI LAYOUT
# ==============================================================================
st.title("🥐 Optimasi Persediaan *Perishable Goods* UMKM")
st.caption(
    "Hybrid **XGBoost Multi-Horizon (Anti-Overfitting, Zero-Leakage)** + "
    "**Simulasi Monte Carlo FEFO-EWA (2-Stratum Bootstrap)** — *French Bakery Daily Sales with Recipes*"
)

if not ensure_data_extracted(DATA_DIR):
    st.error(
        "Dataset belum tersedia. Letakkan file `French Bakery Daily Sales with Recipes.zip` "
        "atau 5 file CSV (`sales_daily.csv`, `recipes.csv`, `ingredients.csv`, `closed_days.csv`, `prices.csv`) "
        "di folder `data/` lalu refresh halaman."
    )
    st.stop()

daily_all, daily_total_qty, ingredients_df, closed_set, all_dates = load_and_prepare_data()

with st.sidebar:
    st.header("⚙️ Parameter Simulasi")
    sel_ing = st.selectbox("Pilih Bahan Baku Perishable", TARGET_INGREDIENTS, format_func=lambda x: x.capitalize())
    row_info = ingredients_df[ingredients_df["ingredient"] == sel_ing].iloc[0]

    shelf_life = st.slider("Umur Simpan / Shelf Life (Hari)", 2, 30, int(row_info["shelf_life_days"]))
    unit_cost = st.number_input("Harga Modal (EUR/kg)", min_value=0.5, max_value=50.0, value=float(row_info["eur_per_kg"]), step=0.5)
    lead_time = st.slider("Lead Time Supplier (Hari)", 1, 5, 1)
    review_period = st.slider("Periode Review Pesan (Hari)", 1, 7, 2)
    ordering_cost = st.number_input("Biaya Pesan Tetap (EUR/order)", 0.0, 20.0, 2.5, step=0.5)
    stockout_mult = st.slider("Penalti Stockout (x Harga Modal)", 1.0, 5.0, 2.5, step=0.5)
    n_sims = st.select_slider("Jumlah Iterasi Monte Carlo", options=[500, 1000, 2000, 5000], value=1000)
    use_ewa = st.checkbox("Koreksi Proyeksi Kedaluwarsa (FEFO-EWA)", value=True)

res = train_xgboost_for_ingredient(sel_ing, daily_all, daily_total_qty, closed_set, all_dates, MAX_SUPPORTED_H)

# 1. Kalibrasi z* 100% Ex-Ante pada Validation Horizon (memakai OOF Train Residuals)
z_grid = np.round(np.arange(-0.4, 2.41, 0.2), 2)
val_mc_df = pd.DataFrame([
    simulate_perishable_fefo(
        res["f_va_1cal"], res["F_va_horizon"], res["va_cal"], res["va_is_open"],
        res["oof_res_wd"], res["oof_res_we"], shelf_life, unit_cost, float(z),
        res["hist_mean_tr"], lead_time, review_period, min(n_sims, 1000),
        ordering_cost, 0.005, stockout_mult, use_ewa=use_ewa,
    ) for z in z_grid
])
best_z = float(val_mc_df.loc[val_mc_df["expected_total_cost"].idxmin(), "z_factor"])

# 2. Evaluasi Ekspektasi Monte Carlo pada Test Horizon (z* sudah dikunci dari Validasi)
mc_df = pd.DataFrame([
    simulate_perishable_fefo(
        res["f_te_1cal"], res["F_te_horizon"], res["te_cal"], res["te_is_open"],
        res["val_res_wd"], res["val_res_we"], shelf_life, unit_cost, float(z),
        res["hist_mean_trva"], lead_time, review_period, n_sims,
        ordering_cost, 0.005, stockout_mult, use_ewa=use_ewa,
    ) for z in z_grid
])
best_row = mc_df[mc_df["z_factor"] == best_z].iloc[0]

static_S = res["hist_mean_trva"] * (lead_time + review_period) * 1.20
base_mc = simulate_perishable_fefo(
    res["f_te_1cal"], res["F_te_horizon"], res["te_cal"], res["te_is_open"],
    res["val_res_wd"], res["val_res_we"], shelf_life, unit_cost, 0.0,
    res["hist_mean_trva"], lead_time, review_period, n_sims,
    ordering_cost, 0.005, stockout_mult, use_ewa=False, static_target=static_S,
)
saving_pct = (base_mc["expected_total_cost"] - best_row["expected_total_cost"]) / base_mc["expected_total_cost"] * 100.0

# 3. Blind Out-of-Sample Backtest pada permintaan aktual Test Set
bt_base = simulate_perishable_fefo(
    res["f_te_1cal"], res["F_te_horizon"], res["te_cal"], res["te_is_open"],
    res["val_res_wd"], res["val_res_we"], shelf_life, unit_cost, 0.0,
    res["hist_mean_trva"], lead_time, review_period, 1,
    ordering_cost, 0.005, stockout_mult, use_ewa=False, static_target=static_S,
    actual_demand_cal=res["a_te_cal"],
)
bt_opt = simulate_perishable_fefo(
    res["f_te_1cal"], res["F_te_horizon"], res["te_cal"], res["te_is_open"],
    res["val_res_wd"], res["val_res_we"], shelf_life, unit_cost, best_z,
    res["hist_mean_trva"], lead_time, review_period, 1,
    ordering_cost, 0.005, stockout_mult, use_ewa=use_ewa,
    actual_demand_cal=res["a_te_cal"],
)
bt_saving = (bt_base["expected_total_cost"] - bt_opt["expected_total_cost"]) / bt_base["expected_total_cost"] * 100.0

# KPI Cards
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "Test WAPE XGBoost",
    f"{res['metrics']['Test_WAPE']:.2f}%",
    delta=f"{res['metrics']['Test_WAPE'] - res['metrics']['MA7_WAPE']:.2f}% vs Cal MA-7",
    delta_color="inverse",
)
c2.metric("z* (Ex-Ante Validasi)", f"{best_z:.1f}", help=f"Objektif terpilih: {res['best_label']} (n_trees={res['best_n_trees']})")
c3.metric("MC Expected Cost", f"€{best_row['expected_total_cost']:.2f}", delta=f"{-saving_pct:+.1f}% vs Baseline", delta_color="inverse")
c4.metric("Real Backtest Cost", f"€{bt_opt['expected_total_cost']:.2f}", delta=f"{-bt_saving:+.1f}% vs Baseline", delta_color="inverse")
c5.metric("Fill Rate / Waste (MC)", f"{best_row['fill_rate_pct']:.1f}%", delta=f"Waste {best_row['waste_rate_pct']:.2f}%", delta_color="off")

tab1, tab2, tab3 = st.tabs(["📈 Peramalan & Audit Overfitting", "🎲 Optimasi Monte Carlo (FEFO-EWA)", "📊 Tabel & Download"])

with tab1:
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Train WAPE", f"{res['metrics']['Train_WAPE']:.2f}%")
    m2.metric("Val WAPE", f"{res['metrics']['Val_WAPE']:.2f}%")
    m3.metric("Test WAPE", f"{res['metrics']['Test_WAPE']:.2f}%")
    m4.metric("TSB Baseline WAPE", f"{res['metrics']['TSB_WAPE']:.2f}%")
    m5.metric("Objektif Terpilih", res["best_label"])

    col_a, col_b = st.columns([2, 1])
    with col_a:
        fig, ax = plt.subplots(figsize=(9, 4))
        te_we = np.asarray(res["test_dates"].dayofweek) >= 5
        b_std = np.where(te_we, np.std(res["val_res_we"], ddof=1), np.std(res["val_res_wd"], ddof=1))
        ax.plot(res["test_dates"], res["y_test"], label="Aktual (kg)", color="#1B365D", lw=1.8)
        ax.plot(res["test_dates"], res["y_pred"], label=f"XGBoost [{res['best_label']}]", color="#0F766E", lw=1.8, ls="--")
        ax.fill_between(
            res["test_dates"],
            np.maximum(0.0, res["y_pred"] - 1.96 * b_std),
            res["y_pred"] + 1.96 * b_std,
            color="#0F766E", alpha=0.14, label="95% Stratified Band (WD/WE)"
        )
        ax.set_title(f"Aktual vs Prediksi XGBoost — {sel_ing.capitalize()} (Test Set)", fontweight="bold")
        ax.set_ylabel("Permintaan (kg)"); ax.legend(); ax.grid(True, ls="--", alpha=0.5)
        fig.autofmt_xdate()
        st.pyplot(fig)
        plt.close(fig)
    with col_b:
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        top10 = res["fi"].head(10)[::-1]
        ax2.barh(top10.index, top10.values, color="#1B365D")
        ax2.set_title("Top 10 Feature Importance", fontweight="bold")
        ax2.grid(axis="x", ls="--", alpha=0.5)
        st.pyplot(fig2)
        plt.close(fig2)

with tab2:
    col_c, col_d = st.columns([2, 1])
    with col_c:
        fig3, ax1 = plt.subplots(figsize=(9, 4.3))
        ax1.plot(mc_df["z_factor"], mc_df["expected_total_cost"], marker="o", color="#1B365D", lw=2, label="Expected Total Cost (EUR)")
        ax1.plot(mc_df["z_factor"], mc_df["stockout_cost"], ls="--", color="#DC2626", lw=1.5, label="Stockout Cost")
        ax1.plot(mc_df["z_factor"], mc_df["spoilage_cost"], ls="-.", color="#D97706", lw=1.5, label="Spoilage Cost")
        ax1.scatter([best_z], [best_row["expected_total_cost"]], color="#0F766E", s=130, zorder=5, label=f"z* (Ex-Ante Val) = {best_z:.1f}")
        ax1.set_xlabel("Safety Factor (z)"); ax1.set_ylabel("Biaya Ekspektasi (EUR)"); ax1.grid(True, ls="--", alpha=0.5)
        ax2 = ax1.twinx()
        ax2.plot(mc_df["z_factor"], mc_df["fill_rate_pct"], ls=":", color="#0F766E", lw=1.8, label="Fill Rate (%)")
        ax2.set_ylabel("Fill Rate (%)", color="#0F766E"); ax2.set_ylim(50, 102)
        l1, lb1 = ax1.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
        ax1.set_title(f"Kurva Trade-Off Biaya Monte Carlo FEFO-EWA ({n_sims:,} Iterasi) — {sel_ing.capitalize()}", fontweight="bold")
        st.pyplot(fig3)
        plt.close(fig3)
    with col_d:
        fig4, ax4 = plt.subplots(figsize=(5, 4.3))
        sns.histplot(res["val_res_wd"], bins=15, stat="density", color="#1B365D", alpha=0.45, label="Weekday", ax=ax4)
        sns.histplot(res["val_res_we"], bins=10, stat="density", color="#DC2626", alpha=0.40, label="Weekend", ax=ax4)
        xv = np.linspace(res["val_res"].min(), res["val_res"].max(), 150)
        ax4.plot(xv, stats.norm.pdf(xv, np.mean(res["val_res"]), np.std(res["val_res"], ddof=1)), color="#0F766E", lw=1.8, ls="--", label="Ref Normal")
        ax4.set_title("Distribusi Residual Validasi (WD vs WE)", fontweight="bold")
        ax4.set_xlabel("Residual (kg)"); ax4.legend()
        st.pyplot(fig4)
        plt.close(fig4)

with tab3:
    st.subheader("Ringkasan Validasi Out-of-Sample Backtest (Test Set)")
    bt_tbl = pd.DataFrame([
        {"Kebijakan": "Baseline UMKM Statis", "Real Cost (EUR)": round(bt_base["expected_total_cost"], 2), "Fill Rate (%)": round(bt_base["fill_rate_pct"], 2), "Waste Rate (%)": round(bt_base["waste_rate_pct"], 2)},
        {"Kebijakan": f"XGBoost + MC FEFO-EWA (z*={best_z:.1f})", "Real Cost (EUR)": round(bt_opt["expected_total_cost"], 2), "Fill Rate (%)": round(bt_opt["fill_rate_pct"], 2), "Waste Rate (%)": round(bt_opt["waste_rate_pct"], 2)},
    ])
    st.dataframe(bt_tbl, use_container_width=True)

    st.subheader("Hasil Simulasi Monte Carlo Test Horizon per Kandidat Safety Factor (z)")
    st.dataframe(mc_df.round(3), use_container_width=True)
    st.download_button(
        "⬇️ Download Tabel Simulasi Test Horizon (CSV)",
        data=mc_df.to_csv(index=False).encode("utf-8"),
        file_name=f"montecarlo_fefo_{sel_ing}_sl{shelf_life}.csv",
        mime="text/csv",
    )
