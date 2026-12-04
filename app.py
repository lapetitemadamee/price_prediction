"""
Mini aplikacja: dynamiczna predykcja cen mieszkan w Polsce.

Uzywa modeli z projektu (patrz ml_pipeline.py / export_models.py):
    sprzedaz -> Gradient Boosting (HistGradientBoosting)
    najem    -> Random Forest
oraz Ridge i modelu naiwnego jako punktow odniesienia.

Uruchomienie:
    python export_models.py          # jednorazowo: zapis modeli do ./models
    streamlit run app.py
"""

from __future__ import annotations

import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import ml_pipeline as mp  # potrzebne do wczytania pipeline'ow (add_features)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
ML_OUT = os.path.join(BASE_DIR, "outputs", "ml")

CITY_LABELS = {
    "warszawa": "Warszawa", "krakow": "Kraków", "gdansk": "Gdańsk", "wroclaw": "Wrocław",
    "gdynia": "Gdynia", "poznan": "Poznań", "rzeszow": "Rzeszów", "lublin": "Lublin",
    "bialystok": "Białystok", "szczecin": "Szczecin", "lodz": "Łódź", "katowice": "Katowice",
    "bydgoszcz": "Bydgoszcz", "czestochowa": "Częstochowa", "radom": "Radom",
}
LEVEL_LABELS = {
    "blockOfFlats": "blok", "apartmentBuilding": "apartamentowiec", "tenement": "kamienica",
    "condominium": "własność (kondominium)", "cooperative": "spółdzielcze", "udział": "udział",
    "brick": "cegła", "concreteSlab": "wielka płyta", "premium": "wysoki standard", "low": "niski standard",
}
MARKET_NAME = {"sale": "Sprzedaż", "rent": "Najem"}
AMENITIES = {"hasParkingSpace": "Miejsce parkingowe", "hasBalcony": "Balkon",
             "hasElevator": "Winda", "hasSecurity": "Ochrona", "hasStorageRoom": "Komórka lokatorska"}
ADV_FIELDS = [("latitude", "Szerokość geogr."), ("longitude", "Długość geogr."),
              ("schoolDistance", "Do szkoły [km]"), ("clinicDistance", "Do przychodni [km]"),
              ("postOfficeDistance", "Do poczty [km]"), ("kindergartenDistance", "Do przedszkola [km]"),
              ("restaurantDistance", "Do restauracji [km]"), ("collegeDistance", "Do uczelni [km]"),
              ("pharmacyDistance", "Do apteki [km]")]


# ------------------------------------------------------------------ #
# Modele i logika predykcji                                          #
# ------------------------------------------------------------------ #
@st.cache_resource(show_spinner="Wczytywanie modeli...")
def load_artifacts():
    meta_path = os.path.join(MODEL_DIR, "meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    models = {}
    for market, m in meta["markets"].items():
        main = joblib.load(os.path.join(MODEL_DIR, m["main_file"]))
        if hasattr(main.named_steps["model"], "n_jobs"):
            main.named_steps["model"].set_params(n_jobs=1)   # male zapytania: bez narzutu watkow
        models[market] = {"main": main, "ridge": joblib.load(os.path.join(MODEL_DIR, m["ridge_file"]))}
    return meta, models


def build_rows(p: dict, **override) -> pd.DataFrame:
    """Buduje ramke z surowymi kolumnami modelu z parametrow uzytkownika."""
    row = {
        "squareMeters": p["squareMeters"], "rooms": p["rooms"], "floor": p["floor"],
        "floorCount": p["floorCount"], "buildYear": p["buildYear"],
        "centreDistance": p["centreDistance"], "poiCount": p["poiCount"],
        "city": p["city"], "type": p["type"], "ownership": p["ownership"],
        "buildingMaterial": p["buildingMaterial"], "condition": p["condition"],
        "period": p["period"],
    }
    for c, _ in ADV_FIELDS:
        row[c] = p[c]
    for c in AMENITIES:
        row[c] = "yes" if p[c] else "no"
    row.update(override)
    return pd.DataFrame([row])[mp.RAW_COLS]


def predict_all(market: str, X: pd.DataFrame, meta: dict, models: dict) -> pd.DataFrame:
    """Predykcje (PLN) modeli: glowny, Ridge, naiwny + przedzial 90% dla glownego."""
    mm = meta["markets"][market]
    main = np.exp(models[market]["main"].predict(X))
    ridge = np.exp(models[market]["ridge"].predict(X))
    ppsqm = X["city"].map(mm["naive_city_ppsqm"]).fillna(mm["naive_global_ppsqm"]).values
    naive = ppsqm * X["squareMeters"].values
    q = mm["resid_q"]
    return pd.DataFrame({"main": main, "ridge": ridge, "naive": naive,
                         "lo90": main * np.exp(q["q05"]), "hi90": main * np.exp(q["q95"]),
                         "lo80": main * np.exp(q["q10"]), "hi80": main * np.exp(q["q90"])})


def fmt_pln(x: float, rent: bool = False) -> str:
    s = f"{x:,.0f}".replace(",", " ")
    return f"{s} PLN/mies." if rent else f"{s} PLN"


# ------------------------------------------------------------------ #
# Panel boczny: parametry mieszkania                                 #
# ------------------------------------------------------------------ #
def sidebar_inputs(meta: dict) -> dict:
    sale = meta["markets"]["sale"]
    g = sale["global_defaults"]
    st.sidebar.header("Parametry mieszkania")
    cities = sorted(CITY_LABELS, key=lambda c: CITY_LABELS[c])
    city = st.sidebar.selectbox("Miasto", cities, index=cities.index("warszawa"),
                                format_func=lambda c: CITY_LABELS[c])
    cd = sale["city_defaults"][city]
    rent_cd = meta["markets"]["rent"]["city_defaults"][city]

    p = {"city": city}
    p["squareMeters"] = float(st.sidebar.slider("Powierzchnia [m²]", 15, 200, int(round(g["squareMeters"]))))
    p["rooms"] = float(st.sidebar.slider("Liczba pokoi", 1, 6, int(round(g["rooms"]))))
    c1, c2 = st.sidebar.columns(2)
    p["floor"] = float(c1.number_input("Piętro", 0, 40, int(g["floor"])))
    p["floorCount"] = float(c2.number_input("Pięter w budynku", 1, 50, int(g["floorCount"])))
    if p["floor"] > p["floorCount"]:
        st.sidebar.warning("Piętro jest wyższe niż liczba pięter budynku.")
    if st.sidebar.checkbox("Nie znam piętra"):
        p["floor"] = np.nan
    year_unknown = st.sidebar.checkbox("Nie znam roku budowy")
    year = st.sidebar.slider("Rok budowy", 1900, 2026, int(g["buildYear"]), disabled=year_unknown)
    p["buildYear"] = np.nan if year_unknown else float(year)
    p["centreDistance"] = float(st.sidebar.slider(
        "Odległość od centrum [km]", 0.0, 20.0, float(round(cd["centreDistance"], 1)), 0.1,
        key=f"cd_{city}"))
    p["poiCount"] = float(st.sidebar.slider("Liczba POI w okolicy", 0, 200,
                                            int(cd["poiCount"] or 0), key=f"poi_{city}"))

    st.sidebar.subheader("Budynek")
    lv = sale["levels"]
    for col, label in [("type", "Typ budynku"), ("ownership", "Forma własności"),
                       ("buildingMaterial", "Materiał"), ("condition", "Standard wykończenia")]:
        opts = ["(nie wiem)"] + lv[col]
        choice = st.sidebar.selectbox(label, opts, format_func=lambda v: LEVEL_LABELS.get(v, v))
        p[col] = np.nan if choice == "(nie wiem)" else choice
    for col, label in AMENITIES.items():
        p[col] = st.sidebar.checkbox(label, value=False)

    periods = sorted(set(sale["periods"]) | set(meta["markets"]["rent"]["periods"]))
    p["period"] = st.sidebar.selectbox("Okres ofert", periods, index=len(periods) - 1,
                                       help="Modele uczono na ofertach z miesięcy 2023-08 … 2024-06; "
                                            "okres steruje dryfem cen w czasie.")
    with st.sidebar.expander("Zaawansowane (domyślnie: mediana dla miasta)"):
        for col, label in ADV_FIELDS:
            default = cd[col] if cd[col] is not None else rent_cd[col]
            digits = 5 if col in ("latitude", "longitude") else 3
            p[col] = float(st.number_input(label, value=float(round(default, digits)),
                                           format=f"%.{digits}f", key=f"{col}_{city}"))
    return p


# ------------------------------------------------------------------ #
# Zakladki                                                           #
# ------------------------------------------------------------------ #
def tab_prediction(p: dict, meta: dict, models: dict) -> None:
    X = build_rows(p)
    res = {m: predict_all(m, X, meta, models).iloc[0] for m in ("sale", "rent")}
    area = p["squareMeters"]

    c1, c2 = st.columns(2)
    for col, market in zip((c1, c2), ("sale", "rent")):
        r, rent = res[market], market == "rent"
        with col:
            st.subheader(f"{MARKET_NAME[market]} — {meta['markets'][market]['main_model'].replace('HGB', 'Gradient Boosting').replace('RF', 'Random Forest')}")
            st.metric("Przewidywana cena", fmt_pln(r["main"], rent))
            st.caption(f"Przedział 90%: {fmt_pln(r['lo90'], rent)} – {fmt_pln(r['hi90'], rent)}")
            unit = "PLN/m²/mies." if rent else "PLN/m²"
            st.metric("Cena za m²", f"{r['main'] / area:,.0f} {unit}".replace(",", " ")
                      if not rent else f"{r['main'] / area:,.1f} {unit}")

    yield_pct = 12 * res["rent"]["main"] / res["sale"]["main"] * 100
    years = res["sale"]["main"] / (12 * res["rent"]["main"])
    st.info(f"**Szacunkowa rentowność najmu brutto: {yield_pct:.1f}% rocznie** "
            f"(zwrot z zakupu po ok. {years:.0f} latach czynszu, bez kosztów i pustostanów).")

    st.markdown("#### Porównanie modeli dla tego mieszkania")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    names = [("naive", "Naiwny\n(miasto × m²)"), ("ridge", "Ridge"), ("main", "Model główny")]
    for ax, market in zip(axes, ("sale", "rent")):
        r = res[market]
        vals = [r[k] for k, _ in names]
        bars = ax.barh([n for _, n in names], vals, color=["#bdc3c7", "#7f8c8d", "#c0392b"])
        ax.errorbar(r["main"], 2, xerr=[[r["main"] - r["lo90"]], [r["hi90"] - r["main"]]],
                    fmt="none", ecolor="black", capsize=4)
        ax.set_title(MARKET_NAME[market])
        ax.set_xlabel("PLN / mies." if market == "rent" else "PLN")
        for b, v in zip(bars, vals):
            ax.text(v, b.get_y() + b.get_height() / 2, f" {v:,.0f}".replace(",", " "),
                    va="center", fontsize=8)
        ax.set_xlim(0, max(vals + [r["hi90"]]) * 1.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Czarny wąs = przedział predykcji 90% (kwantyle reszt ln na zbiorze testowym; "
               "zakłada podobną niepewność dla każdego mieszkania). Model główny jest "
               "najdokładniejszy; Ridge i model naiwny to punkty odniesienia.")


SENS_FEATURES = {
    "squareMeters": ("Powierzchnia [m²]", np.linspace(20, 150, 40)),
    "rooms": ("Liczba pokoi", np.arange(1, 7)),
    "buildYear": ("Rok budowy", np.arange(1950, 2025, 2)),
    "centreDistance": ("Odległość od centrum [km]", np.linspace(0.2, 15, 40)),
    "floor": ("Piętro", np.arange(0, 16)),
    "poiCount": ("Liczba POI w okolicy", np.linspace(0, 150, 30)),
}


def tab_whatif(p: dict, meta: dict, models: dict) -> None:
    st.markdown("Wybierz cechę — pozostałe parametry zostają takie, jak w panelu bocznym.")
    feat = st.selectbox("Zmieniana cecha", list(SENS_FEATURES), format_func=lambda k: SENS_FEATURES[k][0])
    label, grid = SENS_FEATURES[feat]
    base = build_rows(p)
    X = pd.concat([base.assign(**{feat: v}) for v in grid], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    summary = []
    for ax, market in zip(axes, ("sale", "rent")):
        pr = predict_all(market, X, meta, models)
        ax.fill_between(grid, pr["lo90"], pr["hi90"], alpha=0.2, color="#2980b9", label="przedział 90%")
        ax.plot(grid, pr["main"], "o-", ms=3, color="#c0392b", label="model główny")
        cur = p[feat]
        if cur is not None and not (isinstance(cur, float) and np.isnan(cur)):
            cur_pred = predict_all(market, base, meta, models)["main"].iloc[0]
            ax.plot([cur], [cur_pred], "k*", ms=13, label="Twoje mieszkanie")
        ax.set_title(MARKET_NAME[market])
        ax.set_xlabel(label)
        ax.set_ylabel("PLN / mies." if market == "rent" else "PLN")
        ax.legend(fontsize=8)
        lo, hi = pr["main"].iloc[0], pr["main"].iloc[-1]
        summary.append(f"{MARKET_NAME[market]}: {lo:,.0f} → {hi:,.0f} PLN ({(hi / lo - 1) * 100:+.0f}%)".replace(",", " "))
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Zakres zmiany ceny od początku do końca osi: " + " | ".join(summary))


def tab_cities(p: dict, meta: dict, models: dict) -> None:
    st.markdown("To samo mieszkanie (metraż, standard, udogodnienia) wycenione w każdym mieście. "
                "Zmieniane są: miasto oraz współrzędne i odległości do punktów użyteczności "
                "(mediany miasta); odległość od centrum i liczba POI pozostają z panelu bocznego.")
    sale_def = meta["markets"]["sale"]["city_defaults"]
    rows = []
    for city in CITY_LABELS:
        over = {"city": city}
        for c, _ in ADV_FIELDS:
            v = sale_def[city][c]
            if v is not None:
                over[c] = v
        rows.append(build_rows(p, **over))
    X = pd.concat(rows, ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    table = pd.DataFrame({"Miasto": [CITY_LABELS[c] for c in CITY_LABELS]})
    for ax, market in zip(axes, ("sale", "rent")):
        pr = predict_all(market, X, meta, models)
        s = pd.Series(pr["main"].values, index=table["Miasto"]).sort_values()
        ax.barh(s.index, s.values, color=["#c0392b" if c == CITY_LABELS[p["city"]] else "#7f8c8d" for c in s.index])
        ax.set_title(MARKET_NAME[market])
        ax.set_xlabel("PLN / mies." if market == "rent" else "PLN")
        table[MARKET_NAME[market]] = pr["main"].round(0).values
    table["Rentowność [%]"] = (12 * table["Najem"] / table["Sprzedaż"] * 100).round(2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(table.sort_values("Sprzedaż", ascending=False).reset_index(drop=True),
                 width="stretch", hide_index=True)


def tab_models(meta: dict) -> None:
    st.markdown("Modele trenowano na 80% ogłoszeń (podział grupowy wg `id`), a metryki poniżej "
                "pochodzą z niezależnego zbioru testowego (20%).")
    rows = []
    for market, m in meta["markets"].items():
        t = m["test_metrics"]
        rows.append({"Rynek": MARKET_NAME[market],
                     "Model": "Gradient Boosting" if m["main_model"] == "HGB" else "Random Forest",
                     "R²": round(t["R2"], 3), "MAPE [%]": round(t["MAPE"], 2),
                     "MAE [PLN]": round(t["MAE"]), "RMSE [PLN]": round(t["RMSE"]),
                     "Obserwacje train/test": f"{m['n_train']:,} / {m['n_test']:,}".replace(",", " ")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    csv = os.path.join(ML_OUT, "metrics_test_all.csv")
    if os.path.exists(csv):
        st.markdown("**Wszystkie modele na zbiorze testowym**")
        d = pd.read_csv(csv)[["market", "model", "MAE", "RMSE", "R2", "MAPE"]]
        d["market"] = d["market"].map(MARKET_NAME)
        st.dataframe(d.round(3), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    for col, market in zip((c1, c2), ("sale", "rent")):
        img = os.path.join(ML_OUT, f"15_permutation_importance_{market}.png")
        if os.path.exists(img):
            col.image(img, caption=f"Ważność cech — {MARKET_NAME[market].lower()}")
    st.caption("Ograniczenia: dane to ceny ofertowe z lat 2023–2024; przedziały predykcji są "
               "przybliżone; model nie jest walidowany na przyszłych okresach.")


# ------------------------------------------------------------------ #
def main() -> None:
    st.set_page_config(page_title="Predykcja cen mieszkań", layout="wide")
    st.title("Predykcja cen mieszkań w Polsce")
    st.caption("Sprzedaż: Gradient Boosting · Najem: Random Forest · zmienna celu ln(cena)")
    art = load_artifacts()
    if art is None:
        st.error("Brak wytrenowanych modeli. Uruchom najpierw: `python export_models.py`")
        st.stop()
    meta, models = art
    p = sidebar_inputs(meta)
    t1, t2, t3, t4 = st.tabs(["Predykcja", "Co jeśli?", "Porównanie miast", "O modelach"])
    with t1:
        tab_prediction(p, meta, models)
    with t2:
        tab_whatif(p, meta, models)
    with t3:
        tab_cities(p, meta, models)
    with t4:
        tab_models(meta)


if __name__ == "__main__":
    main()
