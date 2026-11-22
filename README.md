# FOML - Cloud VM Resource Forecasting

## Objective
Multivariate time-series forecasting of cloud virtual
machine resource utilisation.

## Dataset
Bitbrains GWA-T-12 - FastStorage.

## Models
1. Persistence baseline
2. XGBoost
3. LSTM Encoder-Decoder
4. iTransformer

## Prediction targets
- CPU utilisation
- Memory utilisation

## Forecast horizons
- 15 minutes
- 30 minutes
- 60 minutes

## Evaluation
MAE, RMSE, MASE, R2, training time and inference time.
