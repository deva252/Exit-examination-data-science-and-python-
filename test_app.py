import tempfile
import unittest
from pathlib import Path

from app import EXPECTED_FEATURES, create_app


class FakeModel:
    feature_names_in_ = EXPECTED_FEATURES
    classes_ = ("Employed", "Unemployed")

    def __init__(self):
        self.received = None
        self.predict_calls = 0

    def predict(self, frame):
        self.received = frame.copy()
        self.predict_calls += 1
        return ["Unemployed"]

    def predict_proba(self, frame):
        return [[0.2, 0.8]]


class EmploymentAppTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.app = create_app(
            model=self.model,
            test_config={"TESTING": True},
        )
        self.client = self.app.test_client()

    def test_pages_load(self):
        for path in ("/", "/prediction", "/insights", "/about"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn(b"Educational demonstration only", response.data)

    def test_valid_submission_uses_only_model_features(self):
        response = self.client.post(
            "/prediction",
            data={
                "Age Group": "25-34",
                "Education": "bachelor's",
                "Industry": "technology",
                "Location": "urban",
                "AI Risk": "medium",
                "Years of Experience": "5",
                "Monthly Salary (INR)": "99999",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Predicted class:", response.data)
        self.assertIn(b"Unemployed", response.data)
        self.assertIn(b"Uncalibrated model scores", response.data)
        self.assertEqual(list(self.model.received.columns), list(EXPECTED_FEATURES))
        self.assertNotIn("Monthly Salary (INR)", self.model.received.columns)
        self.assertEqual(self.model.received.iloc[0]["AI Risk"], "medium")

    def test_invalid_input_is_explained_without_calling_model(self):
        response = self.client.post(
            "/prediction",
            data={"Years of Experience": "31"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Enter a value between 0 and 30 years", response.data)
        self.assertEqual(self.model.predict_calls, 0)

    def test_missing_model_is_reported_and_pages_remain_available(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = Path(temp_dir) / "missing.pkl"
            app = create_app(
                model_path=missing_path,
                test_config={"TESTING": True},
            )
            client = app.test_client()

            self.assertIn("Model file not found", app.config["MODEL_ERROR"])
            self.assertEqual(client.get("/").status_code, 200)
            response = client.get("/prediction")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Prediction model unavailable", response.data)
        self.assertIn(b"Model file not found", response.data)


if __name__ == "__main__":
    unittest.main()
