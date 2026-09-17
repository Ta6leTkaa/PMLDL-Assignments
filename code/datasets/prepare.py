from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


RAW_DATA = Path("data/raw/housing.csv")
OUTPUT_DIR = Path("data/processed")
TARGET = "median_house_value"
NUMERIC_COLUMNS = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
OUTLIER_COLUMNS = [
    "total_rooms", "total_bedrooms", "population", "households", "median_income",
]


def main():
    data = pd.read_csv(RAW_DATA)
    data = data.drop_duplicates().dropna(subset=[TARGET])
    train, test = train_test_split(data, test_size=0.2, random_state=42)

    for column in NUMERIC_COLUMNS:
        value = train[column].median()
        train[column] = train[column].fillna(value)
        test[column] = test[column].fillna(value)

    ocean_mode = train["ocean_proximity"].mode()[0]
    train["ocean_proximity"] = train["ocean_proximity"].fillna(ocean_mode)
    test["ocean_proximity"] = test["ocean_proximity"].fillna(ocean_mode)

    keep = pd.Series(True, index=train.index)
    for column in OUTLIER_COLUMNS:
        q1 = train[column].quantile(0.25)
        q3 = train[column].quantile(0.75)
        iqr = q3 - q1
        keep &= train[column].between(q1 - 3 * iqr, q3 + 3 * iqr)
    train = train[keep]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print(f"Raw rows: {len(data)}")
    print(f"Train rows: {len(train)}")
    print(f"Test rows: {len(test)}")


if __name__ == "__main__":
    main()
