import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
TARGET = "median_house_value"
NUMERIC_FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
FEATURES = NUMERIC_FEATURES + ["ocean_proximity"]


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    preprocessor = ColumnTransformer([
        ("numbers", "passthrough", NUMERIC_FEATURES),
        ("ocean", OneHotEncoder(handle_unknown="ignore"), ["ocean_proximity"]),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    model.fit(train[FEATURES], train[TARGET])
    predictions = model.predict(test[FEATURES])
    metrics = {
        "mae": mean_absolute_error(test[TARGET], predictions),
        "rmse": mean_squared_error(test[TARGET], predictions) ** 0.5,
        "r2": r2_score(test[TARGET], predictions),
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    print("Model saved to models/model.joblib")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
