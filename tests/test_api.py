import importlib.util
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("housing_api", ROOT / "code/deployment/api/main.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ApiTests(unittest.TestCase):
    def test_prediction(self):
        row = pd.read_csv(ROOT / "data/processed/test.csv").iloc[0].drop("median_house_value").to_dict()
        with TestClient(module.app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            response = client.post("/predict", json=row)
            self.assertEqual(response.status_code, 200)
            self.assertIn("median_house_value", response.json())

    def test_invalid_input(self):
        with TestClient(module.app) as client:
            response = client.post("/predict", json={"households": 0})
            self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
