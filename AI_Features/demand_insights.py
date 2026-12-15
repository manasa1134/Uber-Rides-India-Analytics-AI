from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "outputs"
forecast = pd.read_csv(OUT / "demand_forecast_next_7_days.csv")
evaluation = pd.read_csv(OUT / "model_evaluation.csv")
city = forecast.groupby("city")["predicted_rides"].sum().sort_values(ascending=False)
daily = forecast.groupby("forecast_date")["predicted_rides"].sum().sort_index()
trend = "Increasing" if daily.iloc[-1] > daily.iloc[0] else "Decreasing" if daily.iloc[-1] < daily.iloc[0] else "Stable"
report = f'''# Demand Forecast Business Insights

- Forecast horizon: {forecast['forecast_date'].nunique()} days
- Total predicted completed rides: {forecast['predicted_rides'].sum():,}
- Highest forecast city: {city.index[0]} ({city.iloc[0]:,.0f} rides)
- Lowest forecast city: {city.index[-1]} ({city.iloc[-1]:,.0f} rides)
- First-to-last forecast trend: {trend}
- Average city MAE over the 30-day holdout: {evaluation['MAE'].mean():.2f} rides per day

## City-wise predicted rides
{city.to_string()}

## Recommendations
1. Plan driver availability using the city-wise forecast, then monitor actual demand daily.
2. Review high-MAE cities before making staffing decisions because their predictions are less precise.
3. Re-train the model when new ride history becomes available.

Note: Forecasts are model estimates, not guaranteed ride volumes.
'''
(OUT / "demand_business_insights.txt").write_text(report, encoding="utf-8")
print(report)
