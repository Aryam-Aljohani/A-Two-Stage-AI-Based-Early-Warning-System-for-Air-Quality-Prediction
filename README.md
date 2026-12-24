# A Two-Stage AI-Based Early Warning System for Air Quality Prediction

## Overview

This project develops a two-stage early warning system for PM2.5 air pollution.

1. **Stage 1 — Regression:** Forecasts PM2.5 concentration 12 hours ahead.
2. **Stage 2 — Classification:** Uses the forecast to predict whether a Red Alert should be issued.

The system also assigns Green, Amber, and Red alert levels.

## Dataset

The study uses hourly air-quality data from 12 monitoring stations in Beijing.

- **Study period:** March 2013 to February 2017
- **Records:** 420,336 hourly observations
- **Predictors:** 48 features derived from pollutant and weather measurements

## Alert Definitions

- **Green:** PM2.5 below 75 µg/m³
- **Amber:** PM2.5 from 75 to 150 µg/m³
- **Red:** PM2.5 above 150 µg/m³ for three consecutive forecast hours: t+10, t+11, and t+12

## Models and Validation

- **Best regression model:** XGBoost
- **Best Red Alert classifier:** Logistic Regression
- **Validation method:** Walk-forward validation using half-year folds
- **Test observations:** 210,384 hours

## Results

### Stage 1 — PM2.5 Forecasting

| Metric | XGBoost | No-change baseline |
|---|---:|---:|
| MAE (µg/m³) | 36.82 | 42.36 |
| RMSE (µg/m³) | 59.34 | 71.45 |
| R² | 0.476 | 0.240 |

### Stage 2 — Red Alert Classification

| Metric | Logistic Regression | Persistence baseline |
|---|---:|---:|
| Accuracy | 91.5% | 90.4% |
| Recall | 69.1% | 57.1% |
| F1-score | 64.6% | 57.1% |
| AUC | 93.0% | 89.7% |
| MCC | 0.600 | 0.517 |
## Conclusion

The results show that a two-stage system can forecast PM2.5 concentrations and use those forecasts to support early Red Alert detection. XGBoost performed best in the regression stage, while Logistic Regression performed best in the classification stage. Future work should improve performance across seasons, include weather forecasts, and evaluate the system using local air-quality data from Saudi Arabia.

python assets.py data/features.pkl results outputs
python importance.py data/features.pkl results outputs "Logistic Regression"
```

Update the input and output paths to match your local project folders.
