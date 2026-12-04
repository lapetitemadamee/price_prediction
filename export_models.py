"""
Eksport modeli dla aplikacji (app.py).

Odtwarza modele glowne (sprzedaz: Gradient Boosting, najem: Random Forest)
z najlepszymi hiperparametrami zapisanymi w outputs/ml/run_summary.json,
na TYM SAMYM podziale train/test (GroupShuffleSplit, seed 42) co w ml_pipeline.py.
Dodatkowo zapisuje Ridge i model naiwny (do porownania w aplikacji) oraz metadane:
domyslne wartosci cech wg miasta, zakresy i kwantyle reszt (przedzialy predykcji).

Uruchomienie:  python export_models.py
"""

from __future__ import annotations

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit

import ml_pipeline as mp

MODEL_DIR = os.path.join(mp.BASE_DIR, "models")
SUMMARY = os.path.join(mp.OUT_DIR, "run_summary.json")
INT_PARAMS = {"max_leaf_nodes", "min_samples_leaf", "max_depth"}


def clean_params(raw: dict) -> dict:
    """'model__x': 20.0 -> x=20 (int dla parametrow calkowitych)."""
    out = {}
    for k, v in raw.items():
        k = k.replace("model__", "")
        out[k] = int(v) if (k in INT_PARAMS and v is not None) else v
    return out


def main() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(SUMMARY, encoding="utf-8") as f:
        summary = json.load(f)
    cfg = mp.search_space(fast=False)
    meta: dict = {"markets": {}}
    t0 = time.time()

    for market in ("sale", "rent"):
        info = summary[market]
        main_name = info["main_model"]
        print(f"\n[{market}] model glowny: {main_name}", flush=True)

        df = mp.load_market(market)
        X, price, groups = df[mp.RAW_COLS], df["price"].values.astype(float), df["id"].values
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2,
                                        random_state=mp.SEED).split(X, price, groups))
        Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
        ytr, yte = price[tr], price[te]
        assert len(tr) == info["n_train"] and len(te) == info["n_test"], "inny podzial niz w raporcie!"

        # --- model glowny z najlepszymi hiperparametrami ---
        params = clean_params(info["best_params"][main_name])
        if main_name == "HGB":
            pipe = mp.make_pipeline("hgb", mp.hgb_estimator(cfg, **params))
        else:
            pipe = mp.make_pipeline("rf", mp.rf_estimator(cfg, **params))
        pipe.fit(Xtr, np.log(ytr))
        pred = np.exp(pipe.predict(Xte))
        m = mp.metrics(yte, pred)
        print(f"  test: MAPE={m['MAPE']:.2f}%  R2={m['R2']:.4f}  RMSE_ln={m['RMSE_ln']:.4f} "
              f"(raport ma te same wartosci)", flush=True)

        # --- Ridge (porownanie) ---
        alpha = clean_params(info["best_params"]["Ridge"])["alpha"]
        ridge = mp.make_pipeline("ridge", Ridge(alpha=alpha)).fit(Xtr, np.log(ytr))

        # --- zapis modeli ---
        main_path = os.path.join(MODEL_DIR, f"{market}_{main_name.lower()}.joblib")
        ridge_path = os.path.join(MODEL_DIR, f"{market}_ridge.joblib")
        joblib.dump(pipe, main_path, compress=3)
        joblib.dump(ridge, ridge_path, compress=3)
        print(f"  zapisano {os.path.basename(main_path)} "
              f"({os.path.getsize(main_path) / 1e6:.1f} MB), "
              f"{os.path.basename(ridge_path)} ({os.path.getsize(ridge_path) / 1e6:.2f} MB)", flush=True)

        # --- metadane ---
        res = np.log(yte) - np.log(pred)
        naive = mp.NaiveCityPricePerSqm().fit(Xtr, ytr)
        num_cols = [c for c in mp.RAW_NUM]
        city_def = (df.groupby("city")[num_cols].median()).round(4)
        levels = {c: sorted(df[c].dropna().astype(str).unique().tolist())
                  for c in ["type", "ownership", "buildingMaterial", "condition"]}
        meta["markets"][market] = {
            "main_model": main_name,
            "main_file": os.path.basename(main_path),
            "ridge_file": os.path.basename(ridge_path),
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "test_metrics": {k: float(v) for k, v in m.items()},
            "resid_q": {f"q{int(q * 100):02d}": float(np.quantile(res, q))
                        for q in (0.05, 0.10, 0.90, 0.95)},
            "resid_std": float(res.std()),
            "naive_city_ppsqm": {k: float(v) for k, v in naive.med_.items()},
            "naive_global_ppsqm": naive.glob_,
            "city_defaults": {c: {k: (None if pd.isna(v) else float(v)) for k, v in row.items()}
                              for c, row in city_def.iterrows()},
            "global_defaults": {k: float(df[k].median()) for k in
                                ["squareMeters", "rooms", "floor", "floorCount", "buildYear"]},
            "levels": levels,
            "periods": sorted(df["period"].unique().tolist()),
        }

    with open(os.path.join(MODEL_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    print(f"\nGotowe w {(time.time() - t0) / 60:.1f} min -> {MODEL_DIR}", flush=True)


if __name__ == "__main__":
    main()
