
# Notebook-style script: EDA, simple baseline, and quick model run
import pandas as pd, numpy as np, matplotlib.pyplot as plt
df = pd.read_csv('data/sample_multivariate.csv', parse_dates=['date'])
print(df.head())
df['target'].plot(title='Target series (sample)')
plt.savefig('assets/figures/target_series.png')
# Persistence baseline
vals = df['target'].values
pred = vals[:-1]
true = vals[1:]
from sklearn.metrics import mean_absolute_error
print('Persistence MAE:', mean_absolute_error(true, pred))
