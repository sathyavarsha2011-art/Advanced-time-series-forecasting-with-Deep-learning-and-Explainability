
import argparse, os, numpy as np, joblib
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

def main(args):
    npz = np.load(args.data, allow_pickle=True)
    X_test, y_test = npz['X_test'], npz['y_test']
    model = load_model(args.model)
    preds = model.predict(X_test)
    scaler_y_path = args.data + '.scaler_y.joblib'
    if os.path.exists(scaler_y_path):
        scaler_y = joblib.load(scaler_y_path)
        y_test_inv = scaler_y.inverse_transform(y_test.reshape(-1, y_test.shape[-1])).reshape(y_test.shape)
        preds_inv = scaler_y.inverse_transform(preds.reshape(-1, preds.shape[-1])).reshape(preds.shape)
    else:
        y_test_inv, preds_inv = y_test, preds

    for h in range(y_test_inv.shape[1]):
        mse = mean_squared_error(y_test_inv[:,h], preds_inv[:,h])
        mae = mean_absolute_error(y_test_inv[:,h], preds_inv[:,h])
        print(f'Horizon step {h+1}: MSE={mse:.4f}, MAE={mae:.4f}')

    plt.figure(figsize=(10,4))
    plt.plot(y_test_inv[:100,0], label='true_step1')
    plt.plot(preds_inv[:100,0], label='pred_step1')
    plt.legend()
    os.makedirs('assets/figures', exist_ok=True)
    plt.savefig('assets/figures/test_pred_step1.png')
    print('Saved assets/figures/test_pred_step1.png')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', default='data/processed.npz')
    args = parser.parse_args()
    main(args)
