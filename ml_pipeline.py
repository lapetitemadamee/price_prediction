"""
================================================================================
Etap 2 projektu ML: modelowanie i predykcja cen mieszkan w Polsce
================================================================================

Dwa osobne problemy regresji (zgodnie z planem z prezentacji 05.11):

    RYNEK SPRZEDAZY  -> glowna metoda: Gradient Boosting (HistGradientBoosting)
    RYNEK NAJMU      -> glowna metoda: Random Forest

Dla obu rynkow porownujemy te same modele:
    Naive  : mediana PLN/m2 dla miasta x metraz (baseline z prezentacji)
    Ridge  : regresja grzbietowa (baseline liniowy)
    RF     : Random Forest
    HGB    : Gradient Boosting (histogramowy)

Kluczowe decyzje metodologiczne:
    * zmienna celu t = ln(price); metryki liczone po powrocie do PLN,
    * podzial 80/20 GRUPOWY wg `id` ogloszenia (to samo ogloszenie wystepuje
      w wielu miesiacach - zwykly podzial losowy powodowalby wyciek danych),
    * strojenie hiperparametrow: 5-fold GroupKFold na zbiorze treningowym,
    * zbior testowy uzyty tylko raz, do koncowego porownania,
    * wartosci odstajace NIE sa usuwane (ln y ogranicza ich wplyw),
    * braki: mediana + wskaznik braku (Ridge, RF); HGB obsluguje NaN natywnie.

Wyniki: katalog ./outputs/ml  (wykresy PNG + tabele CSV/JSON).

Uruchomienie:
    python ml_pipeline.py            # pelny przebieg (kilkanascie minut)
    python ml_pipeline.py --fast     # szybki test na ~8% danych
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit,
                                     RandomizedSearchCV, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ------------------------------------------------------------------ #
# Konfiguracja                                                       #
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs", "ml")
SEED = 42

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["figure.autolayout"] = True

RAW_NUM = ["squareMeters", "rooms", "floor", "floorCount", "buildYear",
           "latitude", "longitude", "centreDistance", "poiCount",
           "schoolDistance", "clinicDistance", "postOfficeDistance",
           "kindergartenDistance", "restaurantDistance", "collegeDistance",
           "pharmacyDistance"]
RAW_CAT = ["city", "type", "ownership", "buildingMaterial", "condition"]
RAW_BIN = ["hasParkingSpace", "hasBalcony", "hasElevator", "hasSecurity",
           "hasStorageRoom"]
RAW_COLS = RAW_NUM + RAW_CAT + RAW_BIN + ["period"]

ENGINEERED = ["floorRatio", "sqmPerRoom", "lnSqm", "monthIdx"]
NUM_FEATS = RAW_NUM + ENGINEERED + RAW_BIN
CAT_FEATS = RAW_CAT

MARKETS = {
    "sale": {"label": "sprzedaz", "main": "HGB", "unit": "PLN"},
    "rent": {"label": "najem", "main": "RF", "unit": "PLN/mies."},
}
MODEL_NAMES = {"Naive": "Naiwny (miasto x m2)", "Ridge": "Ridge",
               "RF": "Random Forest", "HGB": "Gradient Boosting"}


def section(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)


def savefig(name: str) -> None:
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [zapisano] {os.path.relpath(path, BASE_DIR)}", flush=True)


# ------------------------------------------------------------------ #
# 1. Dane i inzynieria cech                                          #
# ------------------------------------------------------------------ #
def load_market(market: str) -> pd.DataFrame:
    pattern = "apartments_pl_*.csv" if market == "sale" else "apartments_rent_pl_*.csv"
    frames = []
    for f in sorted(glob.glob(os.path.join(DATA_DIR, pattern))):
        d = pd.read_csv(f)
        d["period"] = "_".join(os.path.splitext(os.path.basename(f))[0].split("_")[-2:])
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    n0 = len(df)
    df = df[(df["price"] > 0) & (df["squareMeters"] > 0)].reset_index(drop=True)
    print(f"[{market}] wczytano {n0:,} wierszy, po walidacji {len(df):,}; "
          f"unikalnych ogloszen: {df['id'].nunique():,}", flush=True)
    return df


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Bezstanowa inzynieria cech (dziala na surowych kolumnach).

    floorRatio = floor / floorCount        (wzgledne polozenie na pietrze)
    sqmPerRoom = squareMeters / rooms      (przestronnosc)
    lnSqm      = ln(squareMeters)          (liniowa relacja log-log dla Ridge)
    monthIdx   = liczba miesiecy od 2023-08 (dryf cen w czasie)
    Zmienne tak/nie -> {1, 0}; braki kategorii -> 'missing'.
    """
    X = X.copy()
    for c in RAW_NUM:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X["floorRatio"] = X["floor"] / X["floorCount"].where(X["floorCount"] > 0)
    X["sqmPerRoom"] = X["squareMeters"] / X["rooms"].where(X["rooms"] > 0)
    X["lnSqm"] = np.log(X["squareMeters"].clip(lower=1.0))
    per = X["period"].astype(str)
    X["monthIdx"] = ((per.str.slice(0, 4).astype(int) - 2023) * 12
                     + per.str.slice(5, 7).astype(int) - 8).astype(float)
    for c in RAW_BIN:
        X[c] = X[c].map({"yes": 1.0, "no": 0.0}).astype(float)
    for c in RAW_CAT:
        X[c] = X[c].astype(object).where(X[c].notna(), "missing").astype(str)
    return X[CAT_FEATS + NUM_FEATS]


def make_pipeline(kind: str, estimator) -> Pipeline:
    """Pipeline: inzynieria cech -> preprocessing -> model."""
    if kind == "hgb":
        prep = ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=np.nan), CAT_FEATS),
            ("num", "passthrough", NUM_FEATS)])          # NaN obslugiwane natywnie
    else:
        num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
        if kind == "ridge":
            num_steps.append(("sc", StandardScaler()))
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATS),
            ("num", Pipeline(num_steps), NUM_FEATS)])
    return Pipeline([("fe", FunctionTransformer(add_features, validate=False)),
                     ("prep", prep), ("model", estimator)])


# ------------------------------------------------------------------ #
# 2. Metryki i model naiwny                                          #
# ------------------------------------------------------------------ #
class NaiveCityPricePerSqm:
    """Baseline: cena = mediana(PLN/m2) w miescie z TRAIN  x  squareMeters."""

    def fit(self, X: pd.DataFrame, price: np.ndarray):
        ppsqm = pd.Series(price / X["squareMeters"].values, index=X.index)
        self.med_ = ppsqm.groupby(X["city"].values).median()
        self.glob_ = float(ppsqm.median())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        m = X["city"].map(self.med_).fillna(self.glob_).values
        return m * X["squareMeters"].values


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """MAE, RMSE, R2, MAPE w PLN oraz R2/RMSE na skali ln."""
    err = y - p
    ln_y, ln_p = np.log(y), np.log(np.clip(p, 1.0, None))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
        "MAPE": float(100 * np.mean(np.abs(err) / y)),
        "RMSE_ln": float(np.sqrt(np.mean((ln_y - ln_p) ** 2))),
        "R2_ln": float(1 - np.sum((ln_y - ln_p) ** 2) / np.sum((ln_y - ln_y.mean()) ** 2)),
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, b: int = 300) -> dict:
    """95% przedzialy ufnosci (bootstrap percentylowy) dla MAE, R2, MAPE."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    res = {"MAE": [], "R2": [], "MAPE": []}
    for _ in range(b):
        i = rng.integers(0, n, n)
        yy, pp = y[i], p[i]
        e = yy - pp
        res["MAE"].append(np.mean(np.abs(e)))
        res["R2"].append(1 - np.sum(e ** 2) / np.sum((yy - yy.mean()) ** 2))
        res["MAPE"].append(100 * np.mean(np.abs(e) / yy))
    out = {}
    for k, v in res.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[f"{k}_lo"], out[f"{k}_hi"] = float(lo), float(hi)
    return out


# ------------------------------------------------------------------ #
# 3. Trenowanie i strojenie                                          #
# ------------------------------------------------------------------ #
def search_space(fast: bool) -> dict:
    n_iter = 3 if fast else 10
    return {
        "cv": 3 if fast else 5,
        "n_iter_hgb": n_iter,
        "n_iter_rf": 3 if fast else 6,
        "hgb_max_iter": 200 if fast else 1000,
        "rf_trees": 40 if fast else 200,
    }


def hgb_estimator(cfg: dict, **kw) -> HistGradientBoostingRegressor:
    params = dict(max_iter=cfg["hgb_max_iter"], early_stopping=True,
                  validation_fraction=0.1, n_iter_no_change=25,
                  categorical_features=list(range(len(CAT_FEATS))),
                  random_state=SEED)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


def rf_estimator(cfg: dict, **kw) -> RandomForestRegressor:
    params = dict(n_estimators=cfg["rf_trees"], max_samples=0.7, n_jobs=-1,
                  random_state=SEED)
    params.update(kw)
    return RandomForestRegressor(**params)


def fit_models(Xtr, ttr, gtr, market: str, cfg: dict) -> tuple[dict, pd.DataFrame, dict]:
    """Zwraca: wytrenowane modele, tabele CV, najlepsze hiperparametry."""
    cv = GroupKFold(n_splits=cfg["cv"])
    scoring = "neg_root_mean_squared_error"
    main = MARKETS[market]["main"]
    models, cv_rows, best = {}, [], {}

    def record(name, mean_rmse, std_rmse, tuned):
        cv_rows.append({"model": name, "cv_RMSE_ln": mean_rmse, "cv_std": std_rmse,
                        "tuned": tuned})

    # ---- Ridge: siatka po lambda (alpha) ----
    t0 = time.time()
    gs = GridSearchCV(make_pipeline("ridge", Ridge()),
                      {"model__alpha": np.logspace(-2, 3, 11)},
                      cv=cv, scoring=scoring, n_jobs=1)
    gs.fit(Xtr, ttr, groups=gtr)
    models["Ridge"], best["Ridge"] = gs.best_estimator_, gs.best_params_
    i = gs.best_index_
    record("Ridge", -gs.cv_results_["mean_test_score"][i], gs.cv_results_["std_test_score"][i], True)
    print(f"  Ridge   : alpha={gs.best_params_['model__alpha']:.3g}  "
          f"CV RMSE(ln)={-gs.best_score_:.4f}  ({time.time()-t0:.0f}s)", flush=True)

    # ---- Gradient Boosting ----
    t0 = time.time()
    hgb_pipe = make_pipeline("hgb", hgb_estimator(cfg))
    if main == "HGB":
        dist = {"model__learning_rate": [0.03, 0.05, 0.08, 0.12],
                "model__max_leaf_nodes": [31, 63, 127, 255],
                "model__min_samples_leaf": [20, 50, 100],
                "model__l2_regularization": [0.0, 0.1, 1.0, 10.0],
                "model__max_depth": [None, 12]}
        rs = RandomizedSearchCV(hgb_pipe, dist, n_iter=cfg["n_iter_hgb"], cv=cv,
                                scoring=scoring, n_jobs=1, random_state=SEED)
        rs.fit(Xtr, ttr, groups=gtr)
        models["HGB"], best["HGB"] = rs.best_estimator_, rs.best_params_
        i = rs.best_index_
        record("HGB", -rs.cv_results_["mean_test_score"][i], rs.cv_results_["std_test_score"][i], True)
        pd.DataFrame(rs.cv_results_).to_csv(
            os.path.join(OUT_DIR, f"cv_search_hgb_{market}.csv"), index=False)
        print(f"  HGB     : {rs.best_params_}  CV RMSE(ln)={-rs.best_score_:.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    else:
        ref = make_pipeline("hgb", hgb_estimator(cfg, learning_rate=0.08, max_leaf_nodes=63,
                                                 min_samples_leaf=50, l2_regularization=1.0))
        sc = cross_val_score(ref, Xtr, ttr, groups=gtr, cv=cv, scoring=scoring, n_jobs=1)
        record("HGB", -sc.mean(), sc.std(), False)
        models["HGB"] = ref.fit(Xtr, ttr)
        best["HGB"] = "parametry stale (referencja)"
        print(f"  HGB     : (referencja, bez strojenia) CV RMSE(ln)={-sc.mean():.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    # ---- Random Forest ----
    t0 = time.time()
    rf_pipe = make_pipeline("rf", rf_estimator(cfg))
    if main == "RF":
        dist = {"model__max_features": [0.3, 0.5, 0.8],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_depth": [None, 25]}
        rs = RandomizedSearchCV(rf_pipe, dist, n_iter=cfg["n_iter_rf"], cv=cv,
                                scoring=scoring, n_jobs=1, random_state=SEED)
        rs.fit(Xtr, ttr, groups=gtr)
        models["RF"], best["RF"] = rs.best_estimator_, rs.best_params_
        i = rs.best_index_
        record("RF", -rs.cv_results_["mean_test_score"][i], rs.cv_results_["std_test_score"][i], True)
        pd.DataFrame(rs.cv_results_).to_csv(
            os.path.join(OUT_DIR, f"cv_search_rf_{market}.csv"), index=False)
        print(f"  RF      : {rs.best_params_}  CV RMSE(ln)={-rs.best_score_:.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    else:
        ref = make_pipeline("rf", rf_estimator(cfg, max_features=0.5, min_samples_leaf=2,
                                               max_samples=0.5))
        sc = cross_val_score(ref, Xtr, ttr, groups=gtr, cv=cv, scoring=scoring, n_jobs=1)
        record("RF", -sc.mean(), sc.std(), False)
        models["RF"] = ref.fit(Xtr, ttr)
        best["RF"] = "parametry stale (referencja)"
        print(f"  RF      : (referencja, bez strojenia) CV RMSE(ln)={-sc.mean():.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    return models, pd.DataFrame(cv_rows), best


# ------------------------------------------------------------------ #
# 4. Wizualizacje diagnostyczne                                      #
# ------------------------------------------------------------------ #
def plot_model_comparison(tbl: pd.DataFrame, market: str) -> None:
    label = MARKETS[market]["label"]
    order = [m for m in ["Naive", "Ridge", "RF", "HGB"] if m in tbl.index]
    colors = {m: ("#c0392b" if m == MARKETS[market]["main"] else "#7f8c8d") for m in order}
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    fig.suptitle(f"Porownanie modeli na zbiorze testowym - {label} "
                 f"(czerwony = glowna metoda)", fontweight="bold")
    for ax, met, title in zip(axes, ["MAE", "RMSE", "MAPE", "R2"],
                              ["MAE [PLN]", "RMSE [PLN]", "MAPE [%]", "R2"]):
        vals = tbl.loc[order, met].values
        ax.bar(order, vals, color=[colors[m] for m in order])
        if f"{met}_lo" in tbl.columns:
            lo = vals - tbl.loc[order, f"{met}_lo"].values
            hi = tbl.loc[order, f"{met}_hi"].values - vals
            ax.errorbar(order, vals, yerr=[lo, hi], fmt="none", ecolor="black", capsize=4)
        for x, v in zip(order, vals):
            ax.text(x, v, f"{v:.3g}" if met == "R2" else f"{v:,.1f}".replace(",", " "),
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
    savefig(f"10_model_comparison_{market}.png")


def plot_pred_vs_actual(y, p, market: str, name: str) -> None:
    label = MARKETS[market]["label"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.suptitle(f"Predykcja vs. wartosc rzeczywista - {label}, model {MODEL_NAMES[name]}",
                 fontweight="bold")
    lo, hi = np.percentile(np.log10(y), [0.5, 99.5])
    axes[0].hexbin(np.log10(y), np.log10(np.clip(p, 1, None)), gridsize=70, bins="log",
                   cmap="viridis", extent=(lo, hi, lo, hi))
    axes[0].plot([lo, hi], [lo, hi], "r--", lw=1.2, label="y = y_hat")
    axes[0].set_xlabel("log10(cena rzeczywista)")
    axes[0].set_ylabel("log10(cena przewidywana)")
    axes[0].set_title("Skala logarytmiczna (gestosc punktow)")
    axes[0].legend()
    pct = 100 * (p - y) / y
    axes[1].hist(np.clip(pct, -60, 100), bins=100, color="#2980b9")
    axes[1].axvline(0, color="r", ls="--")
    axes[1].axvline(np.median(pct), color="green", ls="--",
                    label=f"mediana bledu = {np.median(pct):.1f}%")
    axes[1].set_xlabel("blad wzgledny (y_hat - y)/y [%]")
    axes[1].set_title("Rozklad bledu wzglednego")
    axes[1].legend()
    savefig(f"11_pred_vs_actual_{market}.png")


def plot_residuals(t_true, t_pred, market: str, name: str) -> dict:
    """Diagnostyka reszt na skali ln: reszty vs fitted, histogram, QQ-plot."""
    label = MARKETS[market]["label"]
    res = t_true - t_pred
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    fig.suptitle(f"Diagnostyka reszt (skala ln) - {label}, {MODEL_NAMES[name]}", fontweight="bold")
    idx = np.random.default_rng(SEED).choice(len(res), min(8000, len(res)), replace=False)
    axes[0].scatter(t_pred[idx], res[idx], s=4, alpha=0.3, color="#34495e")
    axes[0].axhline(0, color="r", ls="--")
    axes[0].set_xlabel("ln(cena) przewidywana")
    axes[0].set_ylabel("reszta  e = ln y - ln y_hat")
    axes[0].set_title("Reszty vs. wartosci dopasowane")
    sns.histplot(res, bins=80, stat="density", ax=axes[1], color="#8e44ad")
    xs = np.linspace(res.min(), res.max(), 300)
    axes[1].plot(xs, stats.norm.pdf(xs, res.mean(), res.std()), "r-", label="N(mu, sigma)")
    axes[1].set_title("Histogram reszt")
    axes[1].legend()
    stats.probplot(res, dist="norm", plot=axes[2])
    axes[2].set_title("QQ-plot reszt")
    savefig(f"12_residual_diagnostics_{market}.png")
    return {"resid_mean": float(res.mean()), "resid_std": float(res.std()),
            "resid_skew": float(stats.skew(res)), "resid_kurtosis": float(stats.kurtosis(res))}


def plot_error_by_city(Xte, y, p_main, p_naive, market: str, name: str) -> pd.DataFrame:
    label = MARKETS[market]["label"]
    d = pd.DataFrame({"city": Xte["city"].values, "y": y, "main": p_main, "naive": p_naive})
    d["ape_main"] = 100 * np.abs(d["y"] - d["main"]) / d["y"]
    d["ape_naive"] = 100 * np.abs(d["y"] - d["naive"]) / d["y"]
    d["ae_main"] = np.abs(d["y"] - d["main"])
    g = d.groupby("city").agg(n=("y", "size"), MAPE_main=("ape_main", "mean"),
                              MAPE_naive=("ape_naive", "mean"), MAE_main=("ae_main", "mean"))
    g = g[g["n"] >= 30].sort_values("MAPE_main")
    g.round(2).to_csv(os.path.join(OUT_DIR, f"error_by_city_{market}.csv"))
    fig, ax = plt.subplots(figsize=(11, 6.5))
    y_pos = np.arange(len(g))
    ax.barh(y_pos - 0.2, g["MAPE_naive"], height=0.4, color="#bdc3c7", label="model naiwny")
    ax.barh(y_pos + 0.2, g["MAPE_main"], height=0.4, color="#c0392b",
            label=MODEL_NAMES[name])
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{c} (n={n})" for c, n in zip(g.index, g["n"])])
    ax.set_xlabel("MAPE [%]")
    ax.set_title(f"Blad predykcji wg miasta - {label}")
    ax.legend()
    savefig(f"13_error_by_city_{market}.png")
    return g


def plot_error_by_decile(y, p, market: str, name: str) -> None:
    label = MARKETS[market]["label"]
    d = pd.DataFrame({"y": y, "p": p})
    d["decile"] = pd.qcut(d["y"], 10, labels=[f"D{i}" for i in range(1, 11)])
    d["pe"] = 100 * (d["p"] - d["y"]) / d["y"]
    d["ape"] = d["pe"].abs()
    g = d.groupby("decile", observed=True).agg(MAPE=("ape", "mean"), bias=("pe", "median"))
    g.round(2).to_csv(os.path.join(OUT_DIR, f"error_by_price_decile_{market}.csv"))
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.bar(g.index.astype(str), g["MAPE"], color="#2980b9", label="MAPE")
    ax.plot(g.index.astype(str), g["bias"], "o-", color="#e67e22", label="mediana bledu (obciazenie)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("decyl ceny rzeczywistej (D1 = najtansze)")
    ax.set_ylabel("[%]")
    ax.set_title(f"Blad wg decyla ceny - {label}, {MODEL_NAMES[name]}")
    ax.legend()
    savefig(f"14_error_by_price_decile_{market}.png")


def plot_permutation_importance(model, Xte, tte, market: str, name: str, cfg: dict) -> pd.DataFrame:
    label = MARKETS[market]["label"]
    n = min(len(Xte), 2500 if cfg["cv"] == 3 else 8000)
    idx = np.random.default_rng(SEED).choice(len(Xte), n, replace=False)
    pi = permutation_importance(model, Xte.iloc[idx], tte[idx], n_repeats=5,
                                scoring="neg_root_mean_squared_error",
                                random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": Xte.columns, "importance": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("importance", ascending=False)
    imp.to_csv(os.path.join(OUT_DIR, f"permutation_importance_{market}.csv"), index=False)
    top = imp.head(15).iloc[::-1]
    plt.figure(figsize=(10, 6.5))
    plt.barh(top["feature"], top["importance"], xerr=top["std"], color="#16a085")
    plt.xlabel("wzrost RMSE (skala ln) po losowym przemieszaniu cechy")
    plt.title(f"Permutation importance - {label}, {MODEL_NAMES[name]}")
    savefig(f"15_permutation_importance_{market}.png")
    return imp


# ------------------------------------------------------------------ #
# 5. Wplyw zmiennych na predykcje (PDP + scenariusze what-if)         #
# ------------------------------------------------------------------ #
def predict_grid(model, Xs: pd.DataFrame, col: str, grid) -> np.ndarray:
    """Macierz (len(grid), len(Xs)) predykcji ln(cena) po podstawieniu cechy `col`."""
    big = pd.concat([Xs.assign(**{col: v}) for v in grid], ignore_index=True)
    return model.predict(big).reshape(len(grid), len(Xs))


def feature_effects(model, Xtr, Xte, market: str, name: str) -> dict:
    """Partial dependence w PLN: srednia (po ln) predykcja przy zmienianej cesze
    i pasmo 10-90 percentyl (krzywe ICE)."""
    label = MARKETS[market]["label"]
    Xs = Xte.sample(min(1500, len(Xte)), random_state=SEED)
    feats = [("squareMeters", "powierzchnia [m2]"), ("centreDistance", "odleglosc od centrum [km]"),
             ("buildYear", "rok budowy"), ("rooms", "liczba pokoi"),
             ("floor", "pietro"), ("poiCount", "liczba POI w poblizu")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.suptitle(f"Wplyw zmiennych na przewidywana cene - {label}, {MODEL_NAMES[name]}\n"
                 "(zmiana ceny [%] wzgledem mediany cechy; reszta cech bez zmian)",
                 fontweight="bold")
    unit = "PLN" if market == "sale" else "PLN/mies."
    rows = []
    for ax, (col, lab) in zip(axes.ravel(), feats):
        series = pd.to_numeric(Xtr[col], errors="coerce").dropna()
        if col == "rooms":
            grid = np.arange(1, 6)
        elif col == "floor":
            grid = np.arange(0, 11)
        elif col == "buildYear":
            grid = np.arange(1950, 2025, 3)
        else:
            lo, hi = np.percentile(series, [2, 98])
            grid = np.linspace(lo, hi, 25)
        P = predict_grid(model, Xs, col, grid)               # ln(cena), (grid x N)
        ref = int(np.argmin(np.abs(grid - series.median())))  # punkt odniesienia
        rel = 100 * (np.exp(P - P[ref]) - 1)                  # krzywe ICE wycentrowane [%]
        mean = rel.mean(axis=1)
        ax.fill_between(grid, np.percentile(rel, 10, axis=1), np.percentile(rel, 90, axis=1),
                        alpha=0.25, color="#2980b9", label="pasmo 10-90% (ICE)")
        ax.plot(grid, mean, "o-", color="#c0392b", lw=2, ms=3, label="srednia")
        ax.axhline(0, color="k", lw=0.8)
        ax.axvline(grid[ref], color="gray", ls=":", lw=1)
        ax.set_xlabel(lab)
        ax.set_ylabel("zmiana ceny [%]")
        ax.legend(fontsize=8, loc="best")
        abs_mean = np.exp(P.mean(axis=1))
        for g_, m_, r_ in zip(grid, abs_mean, mean):
            rows.append({"feature": col, "value": float(g_), f"pred_{unit}": float(m_),
                         "rel_change_pct": float(r_)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, f"feature_effects_{market}.csv"), index=False)
    savefig(f"17_feature_effects_{market}.png")

    # Efekt miasta (ceteris paribus: te same mieszkania wycenione w kazdym miescie)
    cities = sorted(Xtr["city"].unique())
    Pc = predict_grid(model, Xs, "city", cities)
    city_eff = pd.Series(np.exp(Pc.mean(axis=1)), index=cities).sort_values(ascending=False)

    # Mapa cieplna: powierzchnia x odleglosc od centrum
    Xh = Xte.sample(min(500, len(Xte)), random_state=SEED + 1)
    areas = np.linspace(25, 120, 20)
    dists = np.linspace(0.5, 12, 20)
    H = np.zeros((len(dists), len(areas)))
    for j, a in enumerate(areas):
        Xa = Xh.assign(squareMeters=a)
        P = predict_grid(model, Xa, "centreDistance", dists)
        H[:, j] = np.exp(P.mean(axis=1))
    return {"city_effect": city_eff, "heat": H, "areas": areas, "dists": dists}


def plot_city_and_heatmap(effects: dict) -> None:
    # --- efekt miasta ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle("Efekt lokalizacji: ta sama probka mieszkan wyceniona w kazdym miescie "
                 "(model glowny, ceteris paribus)", fontweight="bold")
    for ax, m in zip(axes, ["sale", "rent"]):
        s = effects[m]["city_effect"]
        scale, unit = (1e3, "tys. PLN") if m == "sale" else (1.0, "PLN / mies.")
        ax.barh(s.index[::-1], s.values[::-1] / scale, color=sns.color_palette("viridis", len(s))[::-1])
        ax.set_xlabel(f"przewidywana cena [{unit}]")
        ax.set_title(MARKETS[m]["label"])
    savefig("18_city_effect.png")

    # --- mapa cieplna ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Interakcja powierzchni i odleglosci od centrum (model glowny)",
                 fontweight="bold")
    for ax, m in zip(axes, ["sale", "rent"]):
        e = effects[m]
        scale, unit = (1e3, "tys. PLN") if m == "sale" else (1.0, "PLN / mies.")
        im = ax.pcolormesh(e["areas"], e["dists"], e["heat"] / scale, cmap="YlOrRd", shading="auto")
        cs = ax.contour(e["areas"], e["dists"], e["heat"] / scale, colors="k", linewidths=0.6, levels=8)
        ax.clabel(cs, fmt="%.0f", fontsize=7)
        ax.set_xlabel("powierzchnia [m2]")
        ax.set_ylabel("odleglosc od centrum [km]")
        ax.set_title(MARKETS[m]["label"])
        plt.colorbar(im, ax=ax, label=f"cena [{unit}]")
    savefig("19_area_distance_heatmap.png")


# ------------------------------------------------------------------ #
# 6. Przebieg dla jednego rynku                                      #
# ------------------------------------------------------------------ #
def run_market(market: str, args, cfg: dict) -> tuple[pd.DataFrame, dict]:
    info = MARKETS[market]
    section(f"RYNEK: {info['label'].upper()}  (glowna metoda: {MODEL_NAMES[info['main']]})")
    df = load_market(market)
    if args.fast:
        keep = df["id"].drop_duplicates().sample(frac=0.08, random_state=SEED)
        df = df[df["id"].isin(keep)].reset_index(drop=True)
        print(f"  [fast] podprobka: {len(df):,} wierszy", flush=True)

    X, price, groups = df[RAW_COLS], df["price"].values.astype(float), df["id"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(gss.split(X, price, groups))
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr, yte = price[tr], price[te]
    gtr = groups[tr]
    ttr, tte = np.log(ytr), np.log(yte)
    assert not set(groups[tr]) & set(groups[te]), "wyciek ogloszen miedzy train a test!"
    print(f"  train={len(tr):,}  test={len(te):,}  (rozlaczne grupy `id`)", flush=True)

    # --- modele ---
    naive = NaiveCityPricePerSqm().fit(Xtr, ytr)
    models, cv_tbl, best = fit_models(Xtr, ttr, gtr, market, cfg)
    cv_tbl.to_csv(os.path.join(OUT_DIR, f"cv_summary_{market}.csv"), index=False)

    # --- test (jednorazowo) ---
    preds = {"Naive": naive.predict(Xte)}
    tpred = {}
    for k, m in models.items():
        tpred[k] = m.predict(Xte)
        preds[k] = np.exp(tpred[k])
    rows = {}
    for k, p in preds.items():
        rows[k] = {**metrics(yte, p), **bootstrap_ci(yte, p)}
    tbl = pd.DataFrame(rows).T
    tbl.round(4).to_csv(os.path.join(OUT_DIR, f"metrics_test_{market}.csv"))
    print("\n  WYNIKI NA ZBIORZE TESTOWYM:")
    print(tbl[["MAE", "RMSE", "R2", "MAPE", "RMSE_ln", "R2_ln"]].round(3).to_string(), flush=True)

    best_by_test = tbl.drop(index="Naive")["RMSE_ln"].idxmin()
    main = info["main"]
    print(f"\n  glowna metoda dla rynku: {main};  najnizszy RMSE(ln) na ttescie: {best_by_test}")
    if best_by_test != main:
        print(f"  UWAGA: metoda {best_by_test} jest na tescie lepsza od zalozonej {main}.")

    # --- wizualizacje i diagnostyka (model glowny) ---
    plot_model_comparison(tbl, market)
    plot_pred_vs_actual(yte, preds[main], market, main)
    resid_stats = plot_residuals(tte, tpred[main], market, main)
    plot_error_by_city(Xte, yte, preds[main], preds["Naive"], market, main)
    plot_error_by_decile(yte, preds[main], market, main)
    imp = plot_permutation_importance(models[main], Xte, tte, market, main, cfg)
    print("\n  Top-8 cech (permutation importance):")
    print(imp.head(8).round(4).to_string(index=False), flush=True)
    eff = feature_effects(models[main], Xtr, Xte, market, main)

    summary = {"market": market, "main_model": main, "n_train": int(len(tr)),
               "n_test": int(len(te)), "best_params": {k: (v if isinstance(v, str) else
                                                           {a: (float(b) if isinstance(b, (int, float, np.number)) else b)
                                                            for a, b in v.items()})
                                                       for k, v in best.items()},
               "residuals_ln": resid_stats, "best_on_test": best_by_test}
    tbl["market"] = market
    return tbl, {"summary": summary, "effects": eff}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="szybki test na podprobce")
    args = ap.parse_args()
    cfg = search_space(args.fast)
    os.makedirs(OUT_DIR, exist_ok=True)
    np.random.seed(SEED)
    t0 = time.time()

    all_tbl, effects, summaries = [], {}, {}
    for market in ("sale", "rent"):
        tbl, extra = run_market(market, args, cfg)
        all_tbl.append(tbl.reset_index().rename(columns={"index": "model"}))
        effects[market] = extra["effects"]
        summaries[market] = extra["summary"]

    section("WIZUALIZACJE ZBIORCZE")
    plot_city_and_heatmap(effects)
    pd.concat(all_tbl).round(4).to_csv(os.path.join(OUT_DIR, "metrics_test_all.csv"), index=False)
    with open(os.path.join(OUT_DIR, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False, default=str)
    section("ZAKONCZONO")
    print(f"Czas wykonania: {(time.time() - t0) / 60:.1f} min; wyniki w outputs/ml", flush=True)


if __name__ == "__main__":
    main()
