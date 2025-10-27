# run_all.py
# Orchestrate aggregation and model training scripts
import subprocess, sys, os
BASE = os.path.dirname(os.path.dirname(__file__))
data_csv = os.path.join(BASE, 'data', 'retail_sales_dataset.csv')
ts_csv = os.path.join(BASE, 'data', 'ts', 'daily_revenue.csv')

steps = [
    [sys.executable, os.path.join(BASE, 'scripts', 'aggregate_data.py'), data_csv, ts_csv],
    [sys.executable, os.path.join(BASE, 'scripts', 'train_statsmodels_sarimax.py'), ts_csv],
    [sys.executable, os.path.join(BASE, 'scripts', 'train_prophet.py'), ts_csv],
    # LSTM can be heavy; run optionally
    # [sys.executable, os.path.join(BASE, 'scripts', 'train_lstm.py'), ts_csv],
]

for cmd in steps:
    print('Running:', cmd)
    subprocess.check_call(cmd)
print('All steps finished.')
