
import argparse, os, numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from src.model import build_lstm, build_simple_transformer
import json

def main(args):
    npz = np.load(args.data, allow_pickle=True)
    X_train, y_train = npz['X_train'], npz['y_train']
    X_val, y_val = npz['X_val'], npz['y_val']
    seq_len = X_train.shape[1]
    n_features = X_train.shape[2]
    horizon = y_train.shape[1]

    if args.model == 'lstm':
        model = build_lstm(seq_len, n_features, horizon=horizon, units=args.units)
    else:
        model = build_simple_transformer(seq_len, n_features, horizon=horizon, d_model=args.d_model, n_heads=args.n_heads)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cb = [ModelCheckpoint(args.out, save_best_only=True, monitor='val_loss'), EarlyStopping(patience=10, restore_best_weights=True)]
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs, batch_size=args.batch_size, callbacks=cb)
    print('Saved best model to', args.out)
    meta = {'seq_len': seq_len, 'horizon': horizon, 'n_features': n_features, 'model_type': args.model}
    with open(args.out + '.meta.json','w') as f:
        json.dump(meta, f)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/processed.npz')
    parser.add_argument('--out', default='outputs/model.h5')
    parser.add_argument('--model', choices=['lstm','transformer'], default='lstm')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--units', type=int, default=128)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--n_heads', type=int, default=4)
    args = parser.parse_args()
    main(args)
