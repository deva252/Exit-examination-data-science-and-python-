# Employment Status Lab

A Flask-based educational demonstration for the supplied employment-status
classifier. The app uses the saved scikit-learn Pipeline and its original
preprocessing; it does not train or replace a model.

## Important use restriction

This model performed weakly in the notebook's reported evaluation. Predictions
are experimental and must **not** be used for hiring, employment, financial, or
other decisions about people. Do not enter identifying information.

The app does not intentionally store submitted form values in files, logs, or a
database. The provided model is a pickle-based artifact: only load it if you
trust its source. Pickle/joblib files can execute code when loaded.

## Requirements

- Python 3.9 or newer
- The trusted `extra_trees_model.pkl` file

The saved artifact records scikit-learn version 1.6.1. The app checks for that
version and the expected input columns before enabling predictions.

## Setup on Windows in VS Code

1. Open this folder in VS Code.
2. Open **Terminal > New Terminal** and create/activate a virtual environment:

   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run `.\.venv\Scripts\python.exe` directly
   instead of activating the environment.

3. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

4. The default model path is `models\extra_trees_model.pkl`. The supplied model
   is ignored by Git because model artifacts should not be committed by default.
   If the file is stored elsewhere, set `MODEL_PATH` to its path in the terminal:

   ```powershell
   $env:MODEL_PATH = "C:\path\to\trusted\extra_trees_model.pkl"
   ```

5. Start the app:

   ```powershell
   python app.py
   ```

6. Open <http://127.0.0.1:5000> in a browser. Stop the local server with
   **Ctrl+C** in the terminal.

If the model is missing or incompatible, the home and information pages remain
available, while the prediction page shows an actionable error.

## Run tests and syntax checks

With the virtual environment active:

```powershell
python -m unittest discover -s tests -v
python -m compileall -q app.py tests
```

The tests use a mock model and do not require the real model file.

## Model inputs

The saved Pipeline expects these columns, in order:

1. `Age Group`
2. `Education`
3. `Industry`
4. `Location`
5. `AI Risk`
6. `Years of Experience`

Blank values are imputed by the saved Pipeline. Monthly Salary (INR) is not an
input to this model and is intentionally omitted. Salary may be unavailable for
unemployed people and could introduce target leakage or selection bias.

When available, `predict_proba` values are displayed only as **uncalibrated model
scores**, not as probabilities or confidence estimates.

## Verified analysis summary

The inspected notebook (`exit_exam_.ipynb`, not bundled with this web app)
reports the Extra Trees model's held-out test accuracy as 0.467 and balanced
accuracy as 0.466; five-fold cross-validation balanced accuracy is 0.531 +/- 0.034.
The notebook also compares Logistic Regression, XGBoost, and Random Forest.
These are notebook-reported outputs and have not been independently reproduced
by this web app.
