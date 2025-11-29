
"""Data preparation: scaling, sequence creation for multi-step forecasting.
Produces a compressed npz file with train/val/test splits and saves scalers.
Usage: python src/data_prep.py --data data/sample_multivariate.csv --out data/processed.npz --seq_len 30 --horizon 7
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

def create_sequences(X, y, seq_len, horizon):
    Xs, ys = [], []
    for i in range(len(X) - seq_len - horizon + 1):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len:i+seq_len+horizon])
    return np.array(Xs), np.array(ys)

def main(args):
    df = pd.read_csv(args.data, parse_dates=['date']) if args.parse_dates else pd.read_csv(args.data)
    df = df.sort_values('date').reset_index(drop=True) if 'date' in df.columns else df
    if 'target' not in df.columns:
        raise ValueError('CSV must contain a target column named "target"')

    features = df.drop(columns=['date','target'], errors='ignore').fillna(method='ffill').fillna(method='bfill')
    target = df['target'].values.reshape(-1,1)

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(features) if features.shape[1] > 0 else np.zeros((len(df),0))
    y_scaled = scaler_y.fit_transform(target)

    seq_len = args.seq_len
    horizon = args.horizon
    if X_scaled.shape[1] == 0:
        # use past target values as features if no exogenous features
        full = y_scaled.flatten()
        X_seq, y_seq = create_sequences(full.reshape(-1,1), full.reshape(-1,1), seq_len, horizon)
    else:
        X_seq, y_seq = create_sequences(X_scaled, y_scaled, seq_len, horizon)

    # split
    n = len(X_seq)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    X_train, y_train = X_seq[:train_end], y_seq[:train_end]
    X_val, y_val = X_seq[train_end:val_end], y_seq[train_end:val_end]
    X_test, y_test = X_seq[val_end:], y_seq[val_end:]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test)
    joblib.dump(scaler_X, args.out + '.scaler_X.joblib')
    joblib.dump(scaler_y, args.out + '.scaler_y.joblib')
    print('Saved processed data to', args.out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', default='data/processed.npz')
    parser.add_argument('--seq_len', type=int, default=30)
    parser.add_argument('--horizon', type=int, default=7)
    parser.add_argument('--parse_dates', action='store_true')
    args = parser.parse_args()
    main(args)
