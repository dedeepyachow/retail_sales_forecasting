# aggregate_data.py
# Aggregate raw transaction-level data into daily time series for forecasting
import pandas as pd
import sys
from pathlib import Path

def aggregate(input_csv, out_csv, group_by='date'):
    df = pd.read_csv(input_csv, parse_dates=['date'])
    # Ensure date only (no time)
    df['date'] = pd.to_datetime(df['date']).dt.date
    # Aggregate total daily revenue
    agg = df.groupby('date').agg({
        'total_amount': 'sum',
        'quantity_sold': 'sum'
    }).reset_index().rename(columns={'date':'ds', 'total_amount':'y'})
    # Save aggregated series
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_path, index=False)
    print(f"Wrote aggregated time series to: {out_path}")


if __name__ == '__main__':
    input_csv = sys.argv[1] if len(sys.argv)>1 else '../data/retail_sales_dataset.csv'
    out_csv = sys.argv[2] if len(sys.argv)>2 else '../data/ts/daily_revenue.csv'
    aggregate(input_csv, out_csv)
