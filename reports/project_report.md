
# Project Report (90%)
## Objective
Forecast the target series using deep learning (LSTM/Transformer) and provide explainability using SHAP.

## Data
- Multivariate synthetic dataset provided in data/sample_multivariate.csv (date, target, 3 exogenous features).

## Methods implemented
- data_prep.py: scaling, sliding-window sequence creation, train/val/test split
- model.py: LSTM and simple Transformer
- train.py: training routine with checkpointing and metadata saving
- evaluate.py: inverse scaling, metrics per-horizon
- explainability_shap.py: SHAP explanation (DeepExplainer, Kernel fallback)

## Results
- Placeholder: run the training script to populate outputs and figures.

## Next steps to reach 100%
- Add hyperparameter search (Optuna), experiment tracking (WandB/MLflow), better Transformer architecture, Dockerize, CI.
