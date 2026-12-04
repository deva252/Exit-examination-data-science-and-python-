import math
import os
import pickle
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from flask import Flask, render_template, request
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "extra_trees_model.pkl"
EXPECTED_SKLEARN_VERSION = "1.6.1"
EXPECTED_FEATURES = (
    "Age Group",
    "Education",
    "Industry",
    "Location",
    "AI Risk",
    "Years of Experience",
)

FORM_FIELDS = (
    {
        "name": "Age Group",
        "type": "select",
        "options": (
            ("18-24", "18-24"),
            ("25-34", "25-34"),
            ("35-44", "35-44"),
            ("45-54", "45-54"),
            ("55+", "55+"),
        ),
        "help": "Choose a group represented in the saved model.",
    },
    {
        "name": "Education",
        "type": "select",
        "options": (
            ("bachelor's", "Bachelor's"),
            ("diploma", "Diploma"),
            ("high school", "High school"),
            ("masters", "Master's"),
            ("phd", "PhD"),
        ),
        "help": "Options match the categories stored in the model.",
    },
    {
        "name": "Industry",
        "type": "select",
        "options": (
            ("education", "Education"),
            ("finance", "Finance"),
            ("fintech", "Fintech"),
            ("healthcare", "Healthcare"),
            ("retail", "Retail"),
            ("technology", "Technology"),
        ),
        "help": "Options match the categories stored in the model.",
    },
    {
        "name": "Location",
        "type": "select",
        "options": (
            ("bangalore", "Bangalore"),
            ("delhi", "Delhi"),
            ("hyderabad", "Hyderabad"),
            ("mumbai", "Mumbai"),
            ("rural", "Rural"),
            ("suburban", "Suburban"),
            ("urban", "Urban"),
        ),
        "help": "Options match the categories stored in the model.",
    },
    {
        "name": "AI Risk",
        "type": "select",
        "options": (("high", "High"), ("low", "Low"), ("medium", "Medium")),
        "help": "'Medium' is the category name used by this saved model.",
    },
    {
        "name": "Years of Experience",
        "type": "number",
        "min": "0",
        "max": "30",
        "step": "any",
        "help": "Optional; the dataset values ranged from 0 to 30 years.",
    },
)


class ModelLoadError(RuntimeError):
    """Raised when the saved model cannot be used by this application."""


def load_model(model_path):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise ModelLoadError(
            f"Model file not found at {model_path}. Place the trusted model at "
            "the configured default path or set the MODEL_PATH environment variable."
        )

    if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:
        raise ModelLoadError(
            "This model was saved with scikit-learn "
            f"{EXPECTED_SKLEARN_VERSION}; the active version is {sklearn.__version__}. "
            f"Install scikit-learn=={EXPECTED_SKLEARN_VERSION} to load it safely."
        )

    try:
        model = joblib.load(model_path)
    except (
        AttributeError,
        EOFError,
        ImportError,
        OSError,
        pickle.UnpicklingError,
        TypeError,
        ValueError,
    ) as exc:
        raise ModelLoadError(
            f"Could not load the model at {model_path}: {exc}. Check that it is the "
            f"trusted project model and that scikit-learn=={EXPECTED_SKLEARN_VERSION} "
            "is installed."
        ) from exc

    if not isinstance(model, Pipeline):
        raise ModelLoadError("The saved model is not a scikit-learn Pipeline.")

    actual_features = tuple(getattr(model, "feature_names_in_", ()))
    if actual_features != EXPECTED_FEATURES:
        raise ModelLoadError(
            "The saved model's input columns do not match this app. Expected "
            f"{EXPECTED_FEATURES!r}; found {actual_features!r}."
        )

    return model


def parse_form(form):
    values = {}
    errors = {}
    categorical_options = {
        field["name"]: {value for value, _label in field["options"]}
        for field in FORM_FIELDS
        if field["type"] == "select"
    }

    for field in FORM_FIELDS:
        name = field["name"]
        raw_value = form.get(name, "").strip()

        if field["type"] == "select":
            if raw_value and raw_value not in categorical_options[name]:
                errors[name] = "Choose one of the listed options."
                continue
            values[name] = raw_value if raw_value else float("nan")
            continue

        if not raw_value:
            values[name] = float("nan")
            continue

        try:
            number = float(raw_value)
        except ValueError:
            errors[name] = "Enter a valid number of years, or leave this blank."
            continue

        if not math.isfinite(number):
            errors[name] = "Enter a finite number of years, or leave this blank."
        elif not 0 <= number <= 30:
            errors[name] = "Enter a value between 0 and 30 years."
        else:
            values[name] = number

    return values, errors


def create_app(model=None, model_path=None, test_config=None):
    app = Flask(__name__)
    app.config.from_mapping(
        MODEL_PATH=os.environ.get(
            "MODEL_PATH", str(DEFAULT_MODEL_PATH)
        ),
        PREDICTION_MODEL=None,
        MODEL_ERROR=None,
    )
    if test_config:
        app.config.update(test_config)

    configured_model_path = Path(
        model_path if model_path is not None else app.config["MODEL_PATH"]
    )
    if model is None:
        try:
            model = load_model(configured_model_path)
        except ModelLoadError as exc:
            app.config["MODEL_ERROR"] = str(exc)
            app.logger.error("%s", exc)
    app.config["PREDICTION_MODEL"] = model

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.route("/prediction", methods=["GET", "POST"])
    def prediction():
        form_values = {}
        field_errors = {}
        form_error = None
        result = None
        model_error = app.config["MODEL_ERROR"]

        if request.method == "POST":
            form_values = {
                field["name"]: request.form.get(field["name"], "").strip()
                for field in FORM_FIELDS
            }

            if model_error:
                form_error = model_error
            else:
                values, field_errors = parse_form(request.form)
                if not field_errors:
                    input_frame = pd.DataFrame([values], columns=EXPECTED_FEATURES)
                    prediction_model = app.config["PREDICTION_MODEL"]
                    try:
                        predicted_class = str(prediction_model.predict(input_frame)[0])
                    except (TypeError, ValueError):
                        form_error = (
                            "The loaded model could not evaluate these inputs. "
                            "Check the model file and its scikit-learn version."
                        )
                    else:
                        scores = None
                        predict_proba = getattr(prediction_model, "predict_proba", None)
                        if callable(predict_proba):
                            class_labels = prediction_model.classes_
                            score_values = predict_proba(input_frame)[0]
                            scores = [
                                {"label": str(label), "value": float(score)}
                                for label, score in zip(class_labels, score_values)
                            ]
                        result = {"predicted_class": predicted_class, "scores": scores}

        return render_template(
            "prediction.html",
            fields=FORM_FIELDS,
            form_values=form_values,
            field_errors=field_errors,
            form_error=form_error,
            model_error=model_error,
            result=result,
        )

    @app.get("/insights")
    def insights():
        return render_template("insights.html")

    @app.get("/about")
    def about():
        return render_template("about.html")

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "").strip().lower() in {"1", "true", "yes"}
    app.run(host="127.0.0.1", port=port, debug=debug)
