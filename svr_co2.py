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
 
