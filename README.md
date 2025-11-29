# Advanced Time Series Forecasting with Deep Learning and Explainability (90%)
This repository is a near-complete project scaffold (≈90% ready) that includes:
- data preprocessing, sequence creation for multi-step forecasting
- LSTM and simple Transformer model implementations
- training script with checkpointing and basic logging
- evaluation with proper inverse-scaling and diagnostic plots
- SHAP explainability script with fallback to KernelExplainer
- sample multivariate time-series dataset (synthetic) for demonstration
- notebook script and a project report skeleton

## Quick start
1. Create venv and install requirements: `pip install -r requirements.txt`
2. Inspect data: `data/sample_multivariate.csv`
3. Preprocess: `python src/data_prep.py --data data/sample_multivariate.csv --out data/processed.npz --seq_len 30 --horizon 7 --parse_dates`
4. Train: `python src/train.py --data data/processed.npz --out outputs/model.h5 --model lstm --epochs 30`
5. Evaluate: `python src/evaluate.py --model outputs/model.h5 --data data/processed.npz`
6. Explain: `python src/explainability_shap.py --model outputs/model.h5 --data data/processed.npz`

Notes:
- This is 90% complete: core functionality implemented and runnable. You may tune hyperparameters, add experiment tracking, and expand transformer architecture for production use.
