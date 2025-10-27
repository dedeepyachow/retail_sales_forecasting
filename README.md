    # Retail Sales Forecasting (Expert Data Science)

    This project aggregates retail transaction data into a daily time series and demonstrates multiple forecasting approaches:

- SARIMAX (statsmodels)
- Prophet (fbprophet / prophet)
- LSTM (TensorFlow)

## Structure
- `data/` contains the raw transactions and the aggregated time series (`data/ts/daily_revenue.csv`).
- `scripts/` contains reusable scripts to aggregate data and train models.
- `notebooks/` contains a Jupyter notebook for exploration and visualization.

## How to run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the pipeline (this will aggregate data and run SARIMAX/Prophet):
   ```bash
   python scripts/run_all.py
   ```

Notes:
- Prophet package can be installation-sensitive; ensure you have pystan/build tools if needed.
- LSTM uses TensorFlow and can be heavy; it's optional.

Author: Dedeepya Chowdary
