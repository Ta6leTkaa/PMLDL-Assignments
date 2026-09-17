import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field


MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
model = joblib.load(MODEL_PATH)
app = FastAPI(title="California Housing API")


class HousingInput(BaseModel):
    longitude: float = Field(ge=-180, le=180)
    latitude: float = Field(ge=-90, le=90)
    housing_median_age: float = Field(ge=0)
    total_rooms: float = Field(ge=0)
    total_bedrooms: float = Field(ge=0)
    population: float = Field(ge=0)
    households: float = Field(gt=0)
    median_income: float = Field(ge=0)
    ocean_proximity: Literal[
        "<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"
    ]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: HousingInput):
    row = pd.DataFrame([data.model_dump()])
    prediction = model.predict(row)[0]
    return {"median_house_value": round(float(prediction), 2), "currency": "USD"}
