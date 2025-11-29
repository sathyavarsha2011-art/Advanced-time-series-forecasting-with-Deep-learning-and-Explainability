
import argparse, os, numpy as np
from tensorflow.keras.models import load_model
import shap, joblib
import matplotlib.pyplot as plt

def main(args):
    npz = np.load(args.data, allow_pickle=True)
    X_test = npz['X_test']
    model = load_model(args.model)
    background = X_test[:100] if len(X_test)>100 else X_test[:10]
    test_subset = X_test[100:200] if len(X_test)>200 else X_test[:min(50,len(X_test))]
    try:
        explainer = shap.DeepExplainer(model, background)
        shap_values = explainer.shap_values(test_subset)
    except Exception as e:
        print('DeepExplainer failed, fallback to KernelExplainer:', e)
        explainer = shap.KernelExplainer(lambda x: model.predict(x), background.reshape(background.shape[0], -1))
        shap_values = explainer.shap_values(test_subset.reshape(test_subset.shape[0], -1), nsamples=100)
    plt.figure()
    try:
        shap.summary_plot(shap_values, test_subset, show=False)
        plt.savefig('assets/figures/shap_summary.png')
        print('Saved assets/figures/shap_summary.png')
    except Exception as e:
        print('Could not create standard summary plot:', e)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', default='data/processed.npz')
    args = parser.parse_args()
    main(args)
