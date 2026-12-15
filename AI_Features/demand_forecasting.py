from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "uber_rides_india_v2.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def make_features(series):
    frame = series.rename("rides").to_frame()
    frame["date"] = frame.index
    frame["day"] = frame.index.day
    frame["day_of_week"] = frame.index.dayofweek
    frame["month"] = frame.index.month
    frame["day_of_year"] = frame.index.dayofyear
    for lag in (1, 7, 14, 28):
        frame[f"lag_{lag}"] = frame["rides"].shift(lag)
    frame["rolling_7"] = frame["rides"].shift(1).rolling(7).mean()
    return frame.dropna()


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")
    raw = pd.read_csv(DATA_FILE)
    raw["pickup_datetime"] = pd.to_datetime(raw["pickup_datetime"], format="%d-%m-%Y %H:%M", errors="coerce")
    raw = raw.dropna(subset=["pickup_datetime", "city", "status"])
    raw = raw[raw["pickup_datetime"].dt.year == 2024]
    rides = raw[raw["status"].astype(str).str.strip().str.lower() == "completed"].copy()
    rides["date"] = rides["pickup_datetime"].dt.normalize()
    forecast_rows, evaluation_rows = [], []
    features = ["day", "day_of_week", "month", "day_of_year", "lag_1", "lag_7", "lag_14", "lag_28", "rolling_7"]

    for city in sorted(rides["city"].dropna().unique()):
        daily = rides.loc[rides["city"] == city].groupby("date").size()
        full_index = pd.date_range("2024-01-01", "2024-12-31", freq="D")
        daily = daily.reindex(full_index, fill_value=0).astype(float)
        frame = make_features(daily)
        if len(frame) < 60:
            continue
        train, test = frame.iloc[:-30], frame.iloc[-30:]
        model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
        model.fit(train[features], train["rides"])
        predicted = np.maximum(0, model.predict(test[features]))
        evaluation_rows.append({
            "city": city,
            "MAE": round(mean_absolute_error(test["rides"], predicted), 2),
            "RMSE": round(mean_squared_error(test["rides"], predicted) ** 0.5, 2),
            "test_days": len(test),
        })
        final_model = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42, n_jobs=-1)
        final_model.fit(frame[features], frame["rides"])
        history = daily.copy()
        for step in range(1, 8):
            date = history.index[-1] + pd.Timedelta(days=1)
            row = {
                "day": date.day, "day_of_week": date.dayofweek, "month": date.month,
                "day_of_year": date.dayofyear,
                "lag_1": history.iloc[-1], "lag_7": history.iloc[-7],
                "lag_14": history.iloc[-14], "lag_28": history.iloc[-28],
                "rolling_7": history.iloc[-7:].mean(),
            }
            value = max(0, int(round(final_model.predict(pd.DataFrame([row])[features])[0])))
            forecast_rows.append({"city": city, "forecast_date": date.date().isoformat(), "predicted_rides": value})
            history.loc[date] = value

    pd.DataFrame(forecast_rows).to_csv(OUTPUT_DIR / "demand_forecast_next_7_days.csv", index=False)
    pd.DataFrame(evaluation_rows).to_csv(OUTPUT_DIR / "model_evaluation.csv", index=False)
    print(f"Forecast rows: {len(forecast_rows)}")
    print(f"Evaluation cities: {len(evaluation_rows)}")
    print(f"Outputs saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
