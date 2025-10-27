# train_prophet.py
# Train a Prophet model (from prophet package)
import pandas as pd
import sys
import matplotlib.pyplot as plt
from prophet import Prophet
from pathlib import Path
import pickle

def train(ts_csv, model_out='../models/prophet_model.pkl', plot_out='reports/prophet_forecast.png'):
    df = pd.read_csv(ts_csv, parse_dates=['ds'])
    m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
    m.fit(df)
    future = m.make_future_dataframe(periods=30)
    forecast = m.predict(future)

    Path(plot_out).parent.mkdir(parents=True, exist_ok=True)
    fig = m.plot(forecast)
    fig.savefig(plot_out)
    print(f'Prophet forecast plot saved to {plot_out}')

    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    with open(model_out, 'wb') as f:
        pickle.dump(m, f)
    print(f'Prophet model saved to {model_out}')


if __name__ == '__main__':
    ts_csv = sys.argv[1] if len(sys.argv)>1 else '../data/ts/daily_revenue.csv'
    train(ts_csv)
