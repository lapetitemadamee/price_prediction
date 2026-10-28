"""
================================================================================
Etap 1 projektu ML: Eksploracyjna Analiza Danych (EDA) i profilowanie danych
Dataset: ceny mieszkan w Polsce (sprzedaz + najem), 2023-2024
================================================================================

Zakres:
    1. Wczytanie i scalenie plikow miesiecznych (sprzedaz / najem).
    2. Profilowanie danych (typy, braki, statystyki opisowe).
    3. Analiza rozkladow cen (histogramy, KDE, skosnosc, kurtoza,
       transformacja logarytmiczna, test normalnosci).
    4. Mapy korelacji Pearsona i Spearmana.
    5. Identyfikacja wartosci odstajacych (regula IQR oraz Z-score).
    6. Porownanie cen (sprzedaz/najem) miedzy miastami + rentownosc najmu.

Wyniki (wykresy + raporty CSV/TXT) zapisywane sa do katalogu ./outputs.

Uruchomienie:
    python eda_profiling.py
"""

from __future__ import annotations

import glob
import os
import warnings
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # backend bez GUI - zapis do plikow
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ #
# Konfiguracja                                                       #
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "outputs")

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["figure.autolayout"] = True

# Kolumny numeryczne, ktore wejda do analizy korelacji / rozkladow
NUMERIC_FEATURES = [
    "squareMeters", "rooms", "floor", "floorCount", "buildYear",
    "centreDistance", "poiCount", "schoolDistance", "clinicDistance",
    "postOfficeDistance", "kindergartenDistance", "restaurantDistance",
    "collegeDistance", "pharmacyDistance", "price",
]


# ------------------------------------------------------------------ #
# Narzedzia pomocnicze                                               #
# ------------------------------------------------------------------ #
def ensure_out_dir() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)


def savefig(name: str) -> None:
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  [zapisano] {os.path.relpath(path, BASE_DIR)}")


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ------------------------------------------------------------------ #
# 1. Wczytanie i scalenie danych                                     #
# ------------------------------------------------------------------ #
def load_dataset() -> pd.DataFrame:
    """Scala wszystkie pliki miesieczne i dodaje kolumny 'market' oraz 'period'."""
    sale_files = sorted(glob.glob(os.path.join(DATA_DIR, "apartments_pl_*.csv")))
    rent_files = sorted(glob.glob(os.path.join(DATA_DIR, "apartments_rent_pl_*.csv")))

    frames = []
    for market, files in (("sale", sale_files), ("rent", rent_files)):
        for f in files:
            df = pd.read_csv(f)
            # Okres wynika z nazwy pliku: ..._YYYY_MM.csv
            stem = os.path.splitext(os.path.basename(f))[0]
            period = "_".join(stem.split("_")[-2:])
            df["market"] = market
            df["period"] = period
            frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    print(f"Wczytano {len(sale_files)} plikow sprzedazy i {len(rent_files)} plikow najmu.")
    print(f"Laczny rozmiar surowego zbioru: {data.shape[0]:,} wierszy x {data.shape[1]} kolumn.")
    return data


# ------------------------------------------------------------------ #
# 2. Profilowanie danych                                             #
# ------------------------------------------------------------------ #
def profile_data(df: pd.DataFrame) -> None:
    section("2. PROFILOWANIE DANYCH")

    # Typy i braki
    profile = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_missing": df.isna().sum(),
        "pct_missing": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(),
    })
    profile = profile.sort_values("pct_missing", ascending=False)
    profile.to_csv(os.path.join(OUT_DIR, "profile_columns.csv"))
    print("Profil kolumn (typy, braki, unikalnosc) -> outputs/profile_columns.csv")
    print(profile.to_string())

    # Statystyki opisowe cech numerycznych w rozbiciu na rynek
    desc = df.groupby("market")[NUMERIC_FEATURES].describe().T
    desc.to_csv(os.path.join(OUT_DIR, "profile_describe.csv"))
    print("\nStatystyki opisowe -> outputs/profile_describe.csv")

    # Wizualizacja brakow danych
    miss = profile[profile["pct_missing"] > 0]
    if not miss.empty:
        plt.figure(figsize=(9, max(3, 0.4 * len(miss))))
        sns.barplot(x=miss["pct_missing"], y=miss.index, color="#c0392b")
        plt.xlabel("Udzial brakow [%]")
        plt.ylabel("Kolumna")
        plt.title("Braki danych wg kolumn")
        savefig("01_missing_values.png")


# ------------------------------------------------------------------ #
# 3. Analiza rozkladow cen                                           #
# ------------------------------------------------------------------ #
def price_distribution_stats(series: pd.Series) -> dict:
    """Zwraca kluczowe momenty rozkladu i wynik testu normalnosci."""
    x = series.dropna().astype(float)
    x = x[x > 0]
    log_x = np.log(x)

    # Test D'Agostino-Pearson na probce (ograniczonej dla wydajnosci)
    sample = x.sample(min(len(x), 5000), random_state=42)
    _, p_raw = stats.normaltest(sample)
    _, p_log = stats.normaltest(np.log(sample))

    return {
        "n": int(x.shape[0]),
        "mean": float(x.mean()),
        "median": float(x.median()),
        "std": float(x.std()),
        "cv": float(x.std() / x.mean()),       # wspolczynnik zmiennosci
        "skewness": float(stats.skew(x)),       # skosnosc
        "kurtosis": float(stats.kurtosis(x)),   # kurtoza (nadwyzkowa)
        "skewness_log": float(stats.skew(log_x)),
        "normaltest_p_raw": float(p_raw),
        "normaltest_p_log": float(p_log),
    }


def analyze_price_distribution(df: pd.DataFrame) -> None:
    section("3. ANALIZA ROZKLADOW CEN")

    stats_rows = []
    for market in ("sale", "rent"):
        sub = df[df["market"] == market]
        price = sub["price"].dropna()
        price = price[price > 0].astype(float)
        log_price = np.log(price)

        s = price_distribution_stats(sub["price"])
        s["market"] = market
        stats_rows.append(s)

        print(f"\n[{market}] n={s['n']:,}  srednia={s['mean']:.1f}  mediana={s['median']:.1f}")
        print(f"         skosnosc={s['skewness']:.3f}  kurtoza={s['kurtosis']:.3f}  "
              f"CV={s['cv']:.3f}")
        print(f"         normaltest p(raw)={s['normaltest_p_raw']:.2e}  "
              f"p(log)={s['normaltest_p_log']:.2e}")

        # Panel: histogram + KDE (skala naturalna i logarytmiczna) + QQ-plot
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle(f"Rozklad ceny - rynek '{market}'", fontsize=14, fontweight="bold")

        sns.histplot(price, kde=True, ax=axes[0, 0], color="#2980b9", bins=60)
        axes[0, 0].axvline(s["mean"], color="red", ls="--", label=f"srednia={s['mean']:.0f}")
        axes[0, 0].axvline(s["median"], color="green", ls="--", label=f"mediana={s['median']:.0f}")
        axes[0, 0].set_title("Skala naturalna")
        axes[0, 0].legend()

        sns.histplot(log_price, kde=True, ax=axes[0, 1], color="#8e44ad", bins=60)
        axes[0, 1].set_title("Skala logarytmiczna  ln(price)")
        axes[0, 1].set_xlabel("ln(price)")

        sns.boxplot(x=price, ax=axes[1, 0], color="#16a085")
        axes[1, 0].set_title("Boxplot (skala naturalna)")

        stats.probplot(log_price, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title("Wykres kwantyl-kwantyl  ln(price) vs. N(0,1)")

        savefig(f"02_price_distribution_{market}.png")

    # Porownanie rynkow na jednym wykresie (log)
    plt.figure(figsize=(10, 6))
    for market, color in (("sale", "#2980b9"), ("rent", "#e67e22")):
        p = df[(df["market"] == market) & (df["price"] > 0)]["price"].dropna()
        sns.kdeplot(np.log(p.astype(float)), label=market, fill=True, alpha=0.4, color=color)
    plt.xlabel("ln(price)")
    plt.title("Porownanie rozkladow ln(ceny): sprzedaz vs. najem")
    plt.legend()
    savefig("03_price_kde_compare.png")

    pd.DataFrame(stats_rows).set_index("market").to_csv(
        os.path.join(OUT_DIR, "price_distribution_stats.csv"))
    print("\nStatystyki rozkladow -> outputs/price_distribution_stats.csv")


# ------------------------------------------------------------------ #
# 4. Mapy korelacji                                                  #
# ------------------------------------------------------------------ #
def correlation_maps(df: pd.DataFrame) -> None:
    section("4. MAPY KORELACJI (Pearson / Spearman)")

    for market in ("sale", "rent"):
        sub = df[df["market"] == market][NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")

        for method in ("pearson", "spearman"):
            corr = sub.corr(method=method)
            corr.to_csv(os.path.join(OUT_DIR, f"corr_{method}_{market}.csv"))

            plt.figure(figsize=(12, 10))
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                        vmin=-1, vmax=1, center=0, square=True,
                        cbar_kws={"shrink": 0.8}, annot_kws={"size": 7})
            plt.title(f"Korelacja {method.capitalize()} - rynek '{market}'",
                      fontsize=13, fontweight="bold")
            savefig(f"04_corr_{method}_{market}.png")

        # Ranking korelacji z cena (Pearson vs Spearman)
        pear = sub.corr(method="pearson")["price"].drop("price")
        spear = sub.corr(method="spearman")["price"].drop("price")
        ranking = pd.DataFrame({"pearson": pear, "spearman": spear})
        ranking["abs_spearman"] = ranking["spearman"].abs()
        ranking = ranking.sort_values("abs_spearman", ascending=False).drop(columns="abs_spearman")
        ranking.to_csv(os.path.join(OUT_DIR, f"corr_with_price_{market}.csv"))
        print(f"\n[{market}] korelacja cech z cena (malejaco wg |Spearman|):")
        print(ranking.round(3).to_string())


# ------------------------------------------------------------------ #
# 5. Identyfikacja wartosci odstajacych                              #
# ------------------------------------------------------------------ #
def detect_outliers(df: pd.DataFrame) -> None:
    section("5. IDENTYFIKACJA WARTOSCI ODSTAJACYCH (IQR + Z-score)")

    summary_rows = []
    for market in ("sale", "rent"):
        price = df[(df["market"] == market) & (df["price"] > 0)]["price"].dropna().astype(float)
        n = len(price)

        # --- Metoda IQR (reguła 1.5 * IQR, Tukey) ---
        q1, q3 = np.percentile(price, [25, 75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_mask = (price < lower) | (price > upper)

        # --- Metoda Z-score (|z| > 3) ---
        z = np.abs(stats.zscore(price))
        z_mask = z > 3

        # --- Metoda Z-score na log(price) (odpornosc na skosnosc) ---
        log_z = np.abs(stats.zscore(np.log(price)))
        logz_mask = log_z > 3

        row = {
            "market": market,
            "n": n,
            "Q1": q1, "Q3": q3, "IQR": iqr,
            "lower_bound": lower, "upper_bound": upper,
            "n_outliers_iqr": int(iqr_mask.sum()),
            "pct_outliers_iqr": round(iqr_mask.mean() * 100, 2),
            "n_outliers_zscore": int(z_mask.sum()),
            "pct_outliers_zscore": round(z_mask.mean() * 100, 2),
            "n_outliers_logzscore": int(logz_mask.sum()),
            "pct_outliers_logzscore": round(logz_mask.mean() * 100, 2),
        }
        summary_rows.append(row)

        print(f"\n[{market}]  n={n:,}")
        print(f"  IQR:            Q1={q1:.0f}  Q3={q3:.0f}  IQR={iqr:.0f}  "
              f"granice=[{lower:.0f}, {upper:.0f}]")
        print(f"  outliery IQR:        {row['n_outliers_iqr']:,} ({row['pct_outliers_iqr']}%)")
        print(f"  outliery |z|>3:      {row['n_outliers_zscore']:,} ({row['pct_outliers_zscore']}%)")
        print(f"  outliery |z_log|>3:  {row['n_outliers_logzscore']:,} ({row['pct_outliers_logzscore']}%)")

        # Wizualizacja: boxplot + histogram z zaznaczonymi granicami IQR
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"Wartosci odstajace ceny - rynek '{market}'", fontweight="bold")

        sns.boxplot(x=price, ax=axes[0], color="#f39c12", flierprops={"markersize": 3})
        axes[0].set_title("Boxplot (reguła Tukeya 1.5*IQR)")

        sns.histplot(price, bins=80, ax=axes[1], color="#34495e")
        axes[1].axvline(lower, color="red", ls="--", label="granica dolna IQR")
        axes[1].axvline(upper, color="red", ls="--", label="granica gorna IQR")
        axes[1].set_title("Histogram z granicami IQR")
        axes[1].legend()
        savefig(f"05_outliers_{market}.png")

    pd.DataFrame(summary_rows).set_index("market").to_csv(
        os.path.join(OUT_DIR, "outliers_summary.csv"))
    print("\nPodsumowanie outlierow -> outputs/outliers_summary.csv")


# ------------------------------------------------------------------ #
# 6. Porownanie miedzy miastami                                      #
# ------------------------------------------------------------------ #
def compare_cities(df: pd.DataFrame) -> None:
    section("6. POROWNANIE CEN MIEDZY MIASTAMI")

    # Cena za metr kwadratowy - umozliwia sprawiedliwe porownanie miast
    df = df.copy()
    df["pricePerSqm"] = df["price"] / df["squareMeters"]

    for market, label in (("sale", "sprzedaz"), ("rent", "najem")):
        sub = df[(df["market"] == market) & (df["price"] > 0) & (df["squareMeters"] > 0)]

        # Tabela statystyk per miasto
        agg = sub.groupby("city").agg(
            n=("price", "size"),
            price_mean=("price", "mean"),
            price_median=("price", "median"),
            price_std=("price", "std"),
            ppsqm_mean=("pricePerSqm", "mean"),
            ppsqm_median=("pricePerSqm", "median"),
            sqm_median=("squareMeters", "median"),
        ).round(1)
        agg = agg.sort_values("ppsqm_median", ascending=False)
        agg.to_csv(os.path.join(OUT_DIR, f"city_stats_{market}.csv"))

        print(f"\n[{label}] statystyki cen wg miasta (sort: mediana ceny za m2):")
        print(agg.to_string())

        order = agg.index.tolist()  # kolejnosc od najdrozszego miasta

        # --- Wykres 1: mediana ceny za m2 (ranking miast) ---
        plt.figure(figsize=(11, 6))
        sns.barplot(data=sub, x="pricePerSqm", y="city", order=order,
                    estimator=np.median, errorbar=None, palette="viridis")
        plt.xlabel("Mediana ceny za m2 [PLN/m2]")
        plt.ylabel("Miasto")
        plt.title(f"Ranking miast wg mediany ceny za m2 - {label}")
        savefig(f"06_city_ppsqm_rank_{market}.png")

        # --- Wykres 2: boxplot ceny za m2 wg miasta ---
        plt.figure(figsize=(12, 7))
        sns.boxplot(data=sub, x="pricePerSqm", y="city", order=order,
                    showfliers=False, palette="crest")
        plt.xlabel("Cena za m2 [PLN/m2]")
        plt.ylabel("Miasto")
        plt.title(f"Rozklad ceny za m2 wg miasta - {label}")
        savefig(f"06_city_ppsqm_box_{market}.png")

        # --- Wykres 3: boxplot ceny calkowitej wg miasta (skala log) ---
        plt.figure(figsize=(12, 7))
        sns.boxplot(data=sub, x="price", y="city", order=order,
                    showfliers=False, palette="flare")
        plt.xscale("log")
        plt.xlabel("Cena [PLN] (skala log)")
        plt.ylabel("Miasto")
        plt.title(f"Rozklad ceny calkowitej wg miasta - {label}")
        savefig(f"06_city_price_box_{market}.png")

    # --- Wykres 4: porownanie sprzedaz vs najem - mediana ceny za m2 ---
    both = df[(df["price"] > 0) & (df["squareMeters"] > 0)]
    pivot = both.groupby(["city", "market"])["pricePerSqm"].median().unstack()
    pivot = pivot.sort_values("sale", ascending=False)
    pivot.to_csv(os.path.join(OUT_DIR, "city_ppsqm_sale_vs_rent.csv"))

    fig, ax1 = plt.subplots(figsize=(12, 6))
    x = np.arange(len(pivot.index))
    w = 0.4
    ax1.bar(x - w / 2, pivot["sale"], width=w, label="sprzedaz [PLN/m2]", color="#2980b9")
    ax1.set_ylabel("Sprzedaz: mediana ceny za m2 [PLN/m2]", color="#2980b9")
    ax1.tick_params(axis="y", labelcolor="#2980b9")

    ax2 = ax1.twinx()
    ax2.bar(x + w / 2, pivot["rent"], width=w, label="najem [PLN/m2]", color="#e67e22")
    ax2.set_ylabel("Najem: mediana ceny za m2 [PLN/m2]", color="#e67e22")
    ax2.tick_params(axis="y", labelcolor="#e67e22")

    ax1.set_xticks(x)
    ax1.set_xticklabels(pivot.index, rotation=45, ha="right")
    ax1.set_title("Mediana ceny za m2 wg miasta: sprzedaz vs. najem")
    fig.tight_layout()
    savefig("06_city_sale_vs_rent.png")

    # --- Wskaznik rentownosci najmu: gross rental yield (przyblizony) ---
    # roczny czynsz / cena sprzedazy, oparty na medianach cen za m2
    yield_df = pivot.dropna().copy()
    yield_df["gross_yield_pct"] = (yield_df["rent"] * 12 / yield_df["sale"] * 100).round(2)
    yield_df = yield_df.sort_values("gross_yield_pct", ascending=False)
    yield_df.to_csv(os.path.join(OUT_DIR, "city_rental_yield.csv"))
    print("\nPrzyblizona stopa zwrotu z najmu (roczny czynsz / cena, wg mediany PLN/m2):")
    print(yield_df.round(2).to_string())

    plt.figure(figsize=(11, 6))
    sns.barplot(x=yield_df["gross_yield_pct"], y=yield_df.index, palette="rocket")
    plt.xlabel("Przyblizona roczna stopa zwrotu brutto [%]")
    plt.ylabel("Miasto")
    plt.title("Rentownosc najmu wg miasta (12 x czynsz / cena, mediana PLN/m2)")
    savefig("06_city_rental_yield.png")
    print("\nStatystyki miejskie -> outputs/city_*.csv")


# ------------------------------------------------------------------ #
# Main                                                               #
# ------------------------------------------------------------------ #
def main() -> None:
    t0 = datetime.now()
    ensure_out_dir()
    section("1. WCZYTANIE I SCALENIE DANYCH")
    df = load_dataset()

    profile_data(df)
    analyze_price_distribution(df)
    correlation_maps(df)
    detect_outliers(df)
    compare_cities(df)

    section("ZAKONCZONO")
    print(f"Czas wykonania: {(datetime.now() - t0).total_seconds():.1f} s")
    print(f"Wszystkie wyniki zapisano w katalogu: {os.path.relpath(OUT_DIR, BASE_DIR)}")


if __name__ == "__main__":
    main()
