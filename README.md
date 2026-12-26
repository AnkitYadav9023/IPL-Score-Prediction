# IPL Score Forecaster

A Streamlit dashboard for the updated IPL_Score_Prediction_Simple (1) notebook. It uses the actual exported Random Forest model and the same preprocessing and feature engineering. The dataset is not included and is not needed to run inference.

## Run locally (Python 3.11 or 3.12)

Extract the ZIP. Open a terminal inside the extracted `IPL_Streamlit_Dashboard` folder and run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address shown in the terminal (usually http://localhost:8501). No training or dataset download is required for the dashboard.

## Project files

- `app.py`: Prediction logic, input controls, forecast visualizations and model evaluation.
- `ipl_score_model.pkl`: Trusted trained Random Forest, encoder/scaler and interval radii exported from the simplified notebook. Do not load untrusted pickle files.
- `requirements.txt`: Tested package versions.
- `metrics.json`: Regenerated model comparison and test metrics.
- `.streamlit/config.toml`: Dashboard theme.

## Deploy to Streamlit Community Cloud

Create a GitHub repository and upload the contents of the extracted folder, including the model, requirements and app.py. Choose app.py as the entry point when creating an app in your Streamlit account. A public URL is not included in this package.

**Data loading note:** Updated CSV parsing uses QUOTE_NONE and on_bad_lines=skip, so 19,242 rows containing quoted commas are omitted compared to standard CSV parsing. The model was retrained on 453 cleaned matches and 6,761 snapshots to reproduce the uploaded notebook. Six venue categories disappear from the raw data under this parsing. To retain them in future, fix CSV quoting and retrain.
