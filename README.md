# Vehicle CO2 Emission Prediction Using Support Vector Regression — Instruction Manual

Predicts a vehicle's carbon dioxide emissions (g/km) from its fuel consumption
(city, highway and combined, in L/100 km) and fuel type, using an RBF-kernel
Support Vector Regression (SVR) model.

## 1. Folder contents

| File | Purpose |
|---|---|
| `svr_co2.py` | Full pipeline: cleaning, training, tuning, evaluation, figures, and a prediction command |
| `test_svr_co2.py` | 13 automatic tests (accuracy targets, physics sanity, safety guard, fairness) |
| `data/CO2_Emissions_Canada.csv` | Dataset (7,385 vehicles, Government of Canada fuel consumption ratings, compiled on Kaggle) |
| `outputs/` | Created by the training run: `svr_co2_model.joblib`, `results.json`, `fig1`–`fig4` PNG charts |
| `requirements.txt` | Python packages |

## 2. Installation

Requires Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

## 3. Train the model and reproduce every number in the report

```bash
python svr_co2.py
```

This takes about 1 minute on a laptop. It prints the cleaning log, the best
hyper-parameters and a table of test results, then writes everything into `outputs/`.
The split and cross-validation use a fixed random seed (42), so the numbers match
the report.

## 4. Predict CO2 for one vehicle

```bash
python svr_co2.py --predict CITY HWY COMB FUEL
# example: a gasoline car using 9.8 / 7.1 / 8.6 L/100 km
python svr_co2.py --predict 9.8 7.1 8.6 X
# -> Predicted CO2 emissions: 200.2 g/km
```

Fuel type codes: `X` regular gasoline, `Z` premium gasoline, `E` ethanol (E85), `D` diesel.

If your car reports fuel economy in km/L (common in Indonesia), convert first:
L/100 km = 100 / (km/L). For example 12 km/L = 8.3 L/100 km.

The program refuses inputs outside the range it was trained on (for example an
unknown fuel type, or diesel above 12.1 L/100 km), because an SVR cannot
extrapolate reliably. It is not meant for electric, hybrid-plug-in, natural-gas
vehicles, motorcycles or heavy trucks.

## 5. Run the tests

```bash
python test_svr_co2.py
# expected last line: 13 passed, 0 failed
```

## 6. Using the model from your own Python code

```python
import joblib, pandas as pd
model = joblib.load("outputs/svr_co2_model.joblib")
x = pd.DataFrame([[9.8, 7.1, 8.6, "X"]], columns=[
    "Fuel Consumption City (L/100 km)", "Fuel Consumption Hwy (L/100 km)",
    "Fuel Consumption Comb (L/100 km)", "Fuel Type"])
print(model.predict(x))
```

## 7. Data source

Natural Resources Canada, "Fuel consumption ratings", Open Government Portal,
https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64
(compiled version: D. Podder, "CO2 Emission by Vehicles", Kaggle).
