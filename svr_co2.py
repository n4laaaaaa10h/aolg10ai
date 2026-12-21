import argparse
import json
import os
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

SEED = 42
DATA = "data/CO2_Emissions_Canada.csv"
OUT = "outputs"
TARGET = "CO2 Emissions(g/km)"
NUM = ["Fuel Consumption City (L/100 km)",
       "Fuel Consumption Hwy (L/100 km)",
       "Fuel Consumption Comb (L/100 km)"]
CAT = ["Fuel Type"]
FUEL_NAMES = {"X": "Regular gasoline", "Z": "Premium gasoline",
              "E": "Ethanol (E85)", "D": "Diesel"}

# Print-friendly, colour-blind-checked palette (validated reference slots 1-3)
C_BLUE, C_ORANGE, C_AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
})


def metrics(y, p):
    return {"R2": r2_score(y, p),
            "MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAPE_%": 100 * mean_absolute_percentage_error(y, p)}


def load_and_clean(path):
    raw = pd.read_csv(path)
    log = {"raw_rows": len(raw), "missing_values": int(raw.isna().sum().sum()),
           "duplicates": int(raw.duplicated().sum())}
    df = raw.drop_duplicates()
    log["natural_gas_rows_removed"] = int((df["Fuel Type"] == "N").sum())
    df = df[df["Fuel Type"] != "N"]          # only 1 sample: cannot be learned or tested
    # Physical sanity check: combined value should lie between city and highway
    lo = df[NUM[:2]].min(axis=1) - 0.15
    hi = df[NUM[:2]].max(axis=1) + 0.15
    bad = ~df[NUM[2]].between(lo, hi)
    log["inconsistent_rows_removed"] = int(bad.sum())
    df = df[~bad].reset_index(drop=True)
    log["clean_rows"] = len(df)
    return raw, df, log


def build_svr():
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("prep", pre), ("svr", SVR(kernel="rbf"))])


def main():
    os.makedirs(OUT, exist_ok=True)
    raw, df, log = load_and_clean(DATA)
    print("Cleaning log:", log)

    X, y = df[NUM + CAT], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=df["Fuel Type"])
    log.update(train_rows=len(X_tr), test_rows=len(X_te))

    # ---------- Hyper-parameter tuning (5-fold CV on training set only) ----------
    grid = {"svr__C": [10, 100, 1000],
            "svr__epsilon": [0.1, 0.5, 1.0],
            "svr__gamma": ["scale", 0.01, 0.1]}
    cv = KFold(5, shuffle=True, random_state=SEED)
    t0 = time.time()
    gs = GridSearchCV(build_svr(), grid, cv=cv, scoring="neg_root_mean_squared_error",
                      n_jobs=-1)
    gs.fit(X_tr, y_tr)
    tune_s = time.time() - t0
    best = gs.best_estimator_
    cv_r2 = cross_val_score(best, X_tr, y_tr, cv=cv, scoring="r2")
    cv_rmse = -cross_val_score(best, X_tr, y_tr, cv=cv,
                               scoring="neg_root_mean_squared_error")
    print("Best params:", gs.best_params_)

    # ---------- Baselines ----------
    pre_lin = ColumnTransformer([("num", "passthrough", NUM),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    models = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear Regression (fuel only)": Pipeline(
            [("p", ColumnTransformer([("n", "passthrough", [NUM[2]])])),
             ("m", LinearRegression())]),
        "Linear Regression": Pipeline([("p", pre_lin), ("m", LinearRegression())]),
        "SVR (fuel only)": Pipeline(
            [("p", ColumnTransformer([("n", StandardScaler(), [NUM[2]])])),
             ("m", SVR(kernel="rbf", C=gs.best_params_["svr__C"],
                       epsilon=gs.best_params_["svr__epsilon"],
                       gamma=gs.best_params_["svr__gamma"]))]),
    }
    results = {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        results[name] = metrics(y_te, m.predict(X_te))
    pred = best.predict(X_te)
    results["SVR (proposed)"] = metrics(y_te, pred)
    print(pd.DataFrame(results).T.round(3))

    # ---------- Fairness / subgroup error ----------
    te = X_te.copy()
    te["actual"], te["pred"] = y_te.values, pred
    te["abs_err"] = (te["actual"] - te["pred"]).abs()
    te["Vehicle Class"] = df.loc[X_te.index, "Vehicle Class"].values
    by_fuel = te.groupby("Fuel Type").apply(
        lambda g: pd.Series({"n": len(g), "MAE": g.abs_err.mean(),
                             "MAPE_%": 100 * (g.abs_err / g.actual).mean(),
                             "R2": r2_score(g.actual, g.pred) if len(g) > 2 else np.nan}),
        include_groups=False)
    by_class = te.groupby("Vehicle Class").apply(
        lambda g: pd.Series({"n": len(g), "MAE": g.abs_err.mean(),
                             "MAPE_%": 100 * (g.abs_err / g.actual).mean()}),
        include_groups=False).sort_values("MAE", ascending=False)
    print(by_fuel.round(2)); print(by_class.round(2))
    within5 = float((te.abs_err / te.actual <= 0.05).mean() * 100)
    within10g = float((te.abs_err <= 10).mean() * 100)

    # ---------- Sample predictions ----------
    sample = te.sample(8, random_state=SEED)[NUM + CAT + ["actual", "pred"]]

    # ---------- Save artefacts ----------
    joblib.dump(best, f"{OUT}/svr_co2_model.joblib")
    summary = {
        "cleaning": log, "best_params": gs.best_params_, "tuning_seconds": tune_s,
        "n_support_vectors": int(best.named_steps["svr"].support_.size),
        "cv_r2_mean": cv_r2.mean(), "cv_r2_std": cv_r2.std(),
        "cv_rmse_mean": cv_rmse.mean(), "cv_rmse_std": cv_rmse.std(),
        "test_results": results, "within_5pct": within5, "within_10g": within10g,
        "by_fuel": by_fuel.reset_index().to_dict("records"),
        "by_class": by_class.reset_index().to_dict("records"),
        "sample_predictions": sample.round(2).to_dict("records"),
        "dataset_stats": df[NUM + [TARGET]].describe().round(2).to_dict(),
        "fuel_counts": df["Fuel Type"].value_counts().to_dict(),
        "co2_per_litre_by_fuel": (df[TARGET] / df[NUM[2]] * 100 / 1000)
            .groupby(df["Fuel Type"]).mean().round(3).to_dict(),  # kg CO2 per litre
        "corr_with_target": df[NUM + [TARGET]].corr()[TARGET].round(4).to_dict(),
    }
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    # ---------- Figures (single IEEE column width = 3.5 in) ----------
    group = df["Fuel Type"].map({"X": "Gasoline (X, Z)", "Z": "Gasoline (X, Z)",
                                 "E": "Ethanol E85 (E)", "D": "Diesel (D)"})
    cols = {"Gasoline (X, Z)": C_BLUE, "Diesel (D)": C_ORANGE, "Ethanol E85 (E)": C_AQUA}

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for g, c in cols.items():
        m = group == g
        ax.scatter(df.loc[m, NUM[2]], df.loc[m, TARGET], s=9, c=c, alpha=0.7,
                   edgecolors="white", linewidths=0.3, label=f"{g}, n={m.sum()}")
    ax.set_xlabel("Combined fuel consumption (L/100 km)")
    ax.set_ylabel("CO$_2$ emissions (g/km)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_fuel_vs_co2.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    lim = [y_te.min() - 10, y_te.max() + 10]
    ax.plot(lim, lim, color=INK2, lw=1, ls="--", label="Perfect prediction")
    ax.scatter(y_te, pred, s=9, c=C_BLUE, alpha=0.7, edgecolors="white",
               linewidths=0.3, label="Test vehicles")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual CO$_2$ emissions (g/km)")
    ax.set_ylabel("Predicted CO$_2$ emissions (g/km)")
    r = results["SVR (proposed)"]
    ax.text(0.97, 0.05, f"R$^2$ = {r['R2']:.4f}\nRMSE = {r['RMSE']:.2f} g/km",
            transform=ax.transAxes, ha="right", va="bottom", color=INK, fontsize=7)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_actual_vs_pred.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    res = y_te.values - pred
    ax.hist(res, bins=50, color=C_BLUE, edgecolor="white", linewidth=0.4)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_xlabel("Residual, actual minus predicted (g/km)")
    ax.set_ylabel("Number of test vehicles")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_residuals.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    names = ["Mean baseline", "Linear Regression (fuel only)", "SVR (fuel only)",
             "Linear Regression", "SVR (proposed)"]
    vals = [results[n]["RMSE"] for n in names]
    labels = ["Mean baseline", "LR, combined\nfuel only", "SVR, combined\nfuel only",
              "LR, all\nfeatures", "SVR, all\nfeatures"]
    bars = ax.barh(labels, vals, color=[INK2 if n != "SVR (proposed)" else C_BLUE
                                        for n in names], height=0.6)
    for b, v in zip(bars, vals):
        ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center",
                fontsize=7, color=INK)
    ax.set_xlim(0, 72)
    ax.set_xlabel("Test RMSE (g/km, lower is better)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_model_comparison.png"); plt.close(fig)
    print("Done. Artefacts in", OUT)


VALID_RANGE = (4.0, 30.6)   # city / highway L/100 km seen in training data
# combined L/100 km range seen in training data for each fuel type
COMB_RANGE = {"X": (4.1, 21.2), "Z": (5.3, 22.2), "E": (10.1, 26.1), "D": (6.3, 12.1)}


def check_input(city, hwy, comb, fuel):
    """Safety guard: refuse inputs the model was never trained on (SVR with an
    RBF kernel does not extrapolate; outside the data it drifts toward the mean)."""
    if fuel not in FUEL_NAMES:
        raise ValueError(f"Fuel type must be one of {list(FUEL_NAMES)}, got '{fuel}'")
    for name, v in (("city", city), ("highway", hwy)):
        if not VALID_RANGE[0] <= v <= VALID_RANGE[1]:
            raise ValueError(f"{name} fuel consumption {v} L/100 km is outside the "
                             f"trained range {VALID_RANGE}; prediction would be unreliable")
    lo, hi = COMB_RANGE[fuel]
    if not lo <= comb <= hi:
        raise ValueError(f"combined fuel consumption {comb} L/100 km is outside the "
                         f"trained range for fuel type {fuel} ({lo}-{hi})")
    if not min(city, hwy) - 0.5 <= comb <= max(city, hwy) + 0.5:
        raise ValueError("Combined consumption should lie between city and highway values")


def predict_cli(city, hwy, comb, fuel):
    check_input(city, hwy, comb, fuel)
    model = joblib.load(f"{OUT}/svr_co2_model.joblib")
    x = pd.DataFrame([[city, hwy, comb, fuel]], columns=NUM + CAT)
    co2 = model.predict(x)[0]
    print(f"Fuel type {fuel} ({FUEL_NAMES.get(fuel, 'unknown')}), "
          f"city {city}, hwy {hwy}, comb {comb} L/100 km")
    print(f"Predicted CO2 emissions: {co2:.1f} g/km")
    print("Note: estimate for conventional light-duty vehicles; "
          "not a certified test value.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict", nargs=4, metavar=("CITY", "HWY", "COMB", "FUEL"))
    a = ap.parse_args()
    if a.predict:
        predict_cli(float(a.predict[0]), float(a.predict[1]), float(a.predict[2]),
                    a.predict[3].upper())
    else:
        main()
