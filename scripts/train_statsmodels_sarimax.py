# train_statsmodels_sarimax.py
# Train a SARIMAX model using statsmodels
import pandas as pd
import sys
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

def train(ts_csv, model_out='../models/sarimax_model.pkl', plot_out='../reports/sarimax_forecast.png'):
    df = pd.read_csv(ts_csv, parse_dates=['ds'])
    df.set_index('ds', inplace=True)
    ts = df['y'].asfreq('D').fillna(0)

    # Simple SARIMAX order (p,d,q) x (P,D,Q,s)
    order = (1,1,1)
    seasonal_order = (1,1,1,7)  # weekly seasonality
    model = SARIMAX(ts, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    print(res.summary())

    # Forecast next 30 days
    pred = res.get_forecast(steps=30)
    pred_ci = pred.conf_int()

    Path(plot_out).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10,6))
    ts.plot(label='Observed')
    pred.predicted_mean.plot(label='Forecast')
    plt.fill_between(pred_ci.index, pred_ci.iloc[:,0], pred_ci.iloc[:,1], color='k', alpha=0.15)
    plt.legend()
    plt.title('SARIMAX Forecast')
    plt.savefig(plot_out)
    print(f'Forecast plot saved to {plot_out}')
    # save model
    import pickle
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    with open(model_out, 'wb') as f:
        pickle.dump(res, f)
    print(f'Model saved to {model_out}')

if __name__ == '__main__':
    ts_csv = sys.argv[1] if len(sys.argv)>1 else '../data/ts/daily_revenue.csv'
    train(ts_csv)
