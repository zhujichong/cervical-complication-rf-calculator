# Random Forest Postoperative Complication Risk Calculator

This is a Streamlit web calculator for predicting any postoperative complication after cervical spine surgery.

## Files

- `app.py`: Streamlit web application.
- `random_forest_model.joblib`: trained Random Forest model.
- `random_forest_isotonic_calibrated_model.joblib`: probability-calibrated Random Forest model.
- `model_metadata.json`: model variables, validation metrics and threshold.
- `sample_input.csv`: example input format for batch prediction.
- `requirements.txt`: Python package requirements.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Current model summary

- Training cohort: 3290 patients, 283 events.
- Validation cohort: 1377 patients, 111 events.
- Number of variables: 28.
- Raw Random Forest validation AUC: 0.970.
- Isotonic-calibrated Random Forest validation AUC: 0.968.
- Training Youden threshold: 0.525.

## Notes

This tool is for research demonstration. Before clinical use, the model version, preprocessing pipeline, probability calibration, and external/prospective validation should be locked and approved.


## GitHub upload note

This GitHub-ready version stores model files as compressed `.joblib.gz` files so that each file is smaller than GitHub's browser upload limit.

Upload these files to the root directory of your GitHub repository:

- `app.py`
- `requirements.txt`
- `model_metadata.json`
- `sample_input.csv`
- `README.md`
- `random_forest_model.joblib.gz`
- `random_forest_isotonic_calibrated_model.joblib.gz`

Then deploy the repository on Streamlit Community Cloud with:

- Main file path: `app.py`
