
from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "uber_rides_india_v2.csv"
OUTPUT_DIR = BASE_DIR / "AI_Features" / "outputs"

FORECAST_FILE = OUTPUT_DIR / "demand_forecast_next_7_days.csv"
EVALUATION_FILE = OUTPUT_DIR / "model_evaluation.csv"
BUSINESS_FILE = OUTPUT_DIR / "demand_business_insights.txt"
GEMINI_FILE = OUTPUT_DIR / "gemini_ai_insights.txt"


st.set_page_config(
    page_title="Uber Rides India Analytics",
    page_icon="🚕",
    layout="wide"
)


@st.cache_data
def load_data():

    if not DATA_FILE.exists():
        return pd.DataFrame(), 0, 0

    raw = pd.read_csv(DATA_FILE)
    original_rows = len(raw)

    raw["pickup_datetime"] = pd.to_datetime(
        raw["pickup_datetime"],
        format="%d-%m-%Y %H:%M",
        errors="coerce"
    )

    invalid_dates = int(raw["pickup_datetime"].isna().sum())

    data = raw.dropna(subset=["pickup_datetime"]).copy()
    data = data[data["pickup_datetime"].dt.year == 2024].copy()

    numeric_columns = [
        "fare_amount", "hour", "surge_multiplier",
        "distance_km", "duration_min", "customer_rating",
        "Ubers Commission", "Tips"
    ]

    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column], errors="coerce"
            )

    for column in data.select_dtypes(include="object").columns:
        data[column] = data[column].astype("string").str.strip()

    return data, original_rows, invalid_dates


@st.cache_data
def load_outputs():

    forecast = (
        pd.read_csv(FORECAST_FILE)
        if FORECAST_FILE.exists()
        else pd.DataFrame()
    )

    evaluation = (
        pd.read_csv(EVALUATION_FILE)
        if EVALUATION_FILE.exists()
        else pd.DataFrame()
    )

    if not forecast.empty and "forecast_date" in forecast.columns:
        forecast["forecast_date"] = pd.to_datetime(
            forecast["forecast_date"], errors="coerce"
        )

    for column in ["predicted_rides", "MAE"]:

        if column in forecast.columns:
            forecast[column] = pd.to_numeric(
                forecast[column], errors="coerce"
            )

        if column in evaluation.columns:
            evaluation[column] = pd.to_numeric(
                evaluation[column], errors="coerce"
            )

    return forecast, evaluation


def money(value):
    return f"₹{value:,.0f}"


def main():

    st.title("🚕 Uber Rides India Analytics Dashboard")

    st.caption(
        "Ride operations, revenue, demand patterns, "
        "customer experience and AI-based forecasting."
    )

    data, original_rows, invalid_dates = load_data()

    if data.empty:
        st.error(
            "Dataset not found or no valid 2024 records. "
            "Keep uber_rides_india_v2.csv in the same folder as app.py."
        )
        st.stop()

    required_columns = [
        "ride_id", "pickup_datetime", "city",
        "ride_type", "status", "fare_amount", "payment_method"
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        st.stop()

    forecast, evaluation = load_outputs()

    st.sidebar.header("Dashboard Filters")

    cities = sorted(data["city"].dropna().astype(str).unique())

    selected_cities = st.sidebar.multiselect(
        "Select City", cities, default=cities
    )

    statuses = sorted(data["status"].dropna().astype(str).unique())

    selected_statuses = st.sidebar.multiselect(
        "Ride Status", statuses, default=statuses
    )

    ride_types = sorted(data["ride_type"].dropna().astype(str).unique())

    selected_types = st.sidebar.multiselect(
        "Ride Type", ride_types, default=ride_types
    )

    min_date = data["pickup_datetime"].min().date()
    max_date = data["pickup_datetime"].max().date()

    selected_dates = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    filtered = data.copy()

    if selected_cities:
        filtered = filtered[
            filtered["city"].astype(str).isin(selected_cities)
        ]
    else:
        filtered = filtered.iloc[0:0]

    if selected_statuses:
        filtered = filtered[
            filtered["status"].astype(str).isin(selected_statuses)
        ]
    else:
        filtered = filtered.iloc[0:0]

    if selected_types:
        filtered = filtered[
            filtered["ride_type"].astype(str).isin(selected_types)
        ]
    else:
        filtered = filtered.iloc[0:0]

    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:

        start_date, end_date = selected_dates

        filtered = filtered[
            filtered["pickup_datetime"].dt.date.between(
                start_date, end_date
            )
        ]

    if filtered.empty:
        st.warning("No rides found for the selected filters.")
        st.stop()

    total_rides = len(filtered)

    completed = int(
        filtered["status"].astype(str).str.lower()
        .eq("completed").sum()
    )

    cancelled = int(
        filtered["status"].astype(str).str.lower()
        .str.contains("cancel").sum()
    )

    no_driver = int(
        filtered["status"].astype(str).str.lower()
        .str.contains("driver").sum()
    )

    total_revenue = filtered["fare_amount"].fillna(0).sum()
    avg_fare = filtered["fare_amount"].mean()

    completion_rate = (
        completed / total_rides * 100
        if total_rides else 0
    )

    commission = (
        filtered["Ubers Commission"].fillna(0).sum()
        if "Ubers Commission" in filtered.columns else 0
    )

    st.subheader("1. Executive Summary")

    cols = st.columns(4)

    cols[0].metric("Total Rides", f"{total_rides:,}")
    cols[1].metric("Completed Rides", f"{completed:,}")
    cols[2].metric("Fare Revenue", money(total_revenue))
    cols[3].metric("Completion Rate", f"{completion_rate:.1f}%")

    cols = st.columns(4)

    cols[0].metric("Cancelled Rides", f"{cancelled:,}")
    cols[1].metric("No Driver Assigned", f"{no_driver:,}")
    cols[2].metric(
        "Average Fare",
        money(avg_fare if pd.notna(avg_fare) else 0)
    )
    cols[3].metric("Uber Commission", money(commission))

    st.divider()

    st.subheader("2. Data Overview and Quality")

    cols = st.columns(4)

    cols[0].metric("Original Rows", f"{original_rows:,}")
    cols[1].metric("Cleaned Rows", f"{len(data):,}")
    cols[2].metric("Invalid Dates", f"{invalid_dates:,}")
    cols[3].metric("Total Columns", len(data.columns))

    st.caption("Analysis includes valid 2024 pickup dates.")

    with st.expander("View Dataset Sample"):
        st.dataframe(filtered.head(20), use_container_width=True)

    st.divider()

    st.subheader("3. Ride Status and City Operations")

    left, right = st.columns(2)

    status_counts = (
        filtered["status"].value_counts()
        .rename_axis("status")
        .reset_index(name="rides")
    )

    with left:

        fig = px.pie(
            status_counts,
            names="status",
            values="rides",
            hole=0.45,
            title="Ride Status Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    city_rides = (
        filtered.groupby("city", as_index=False)
        .agg(total_rides=("ride_id", "count"))
        .sort_values("total_rides", ascending=False)
    )

    with right:

        fig = px.bar(
            city_rides,
            x="city",
            y="total_rides",
            title="Ride Volume by City",
            text_auto=True
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("4. Revenue Analysis")

    left, right = st.columns(2)

    city_revenue = (
        filtered.groupby("city", as_index=False)
        .agg(revenue=("fare_amount", "sum"))
        .sort_values("revenue", ascending=False)
    )

    with left:

        fig = px.bar(
            city_revenue,
            x="city",
            y="revenue",
            title="Fare Revenue by City",
            text_auto=".2s"
        )

        st.plotly_chart(fig, use_container_width=True)

    type_revenue = (
        filtered.groupby("ride_type", as_index=False)
        .agg(
            revenue=("fare_amount", "sum"),
            rides=("ride_id", "count")
        )
        .sort_values("revenue", ascending=False)
    )

    with right:

        fig = px.bar(
            type_revenue,
            x="ride_type",
            y="revenue",
            title="Revenue by Ride Type",
            text_auto=".2s"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(type_revenue, use_container_width=True)

    gender_column = next(
        (
            column for column in filtered.columns
            if str(column).strip().lower() in [
                "gender",
                "customer_gender",
                "rider_gender",
                "passenger_gender"
            ]
        ),
        None
    )

    if gender_column:

        gender_revenue = (
            filtered.groupby(gender_column, as_index=False)
            .agg(
                revenue=("fare_amount", "sum"),
                total_rides=("ride_id", "count")
            )
            .sort_values("revenue", ascending=False)
        )

        fig = px.bar(
            gender_revenue,
            x=gender_column,
            y="revenue",
            color=gender_column,
            text_auto=".2s",
            title="Gender-wise Fare Revenue"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            gender_revenue,
            use_container_width=True
        )

    else:
        st.warning(
            "Gender-wise revenue cannot be calculated because "
            "the dataset does not contain a gender column."
        )

    st.divider()

    st.subheader("5. Time, Demand and Payment Analysis")

    time_data = filtered.copy()

    time_data["pickup_hour"] = time_data["pickup_datetime"].dt.hour
    time_data["weekday"] = time_data["pickup_datetime"].dt.day_name()

    time_data["week_start"] = (
        time_data["pickup_datetime"]
        .dt.to_period("W")
        .apply(lambda value: value.start_time)
    )

    hourly = (
        time_data.groupby("pickup_hour", as_index=False)
        .agg(rides=("ride_id", "count"))
    )

    weekly = (
        time_data.groupby("week_start", as_index=False)
        .agg(rides=("ride_id", "count"))
    )

    weekday_order = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    weekday = (
        time_data.groupby("weekday", as_index=False)
        .agg(rides=("ride_id", "count"))
    )

    weekday["weekday"] = pd.Categorical(
        weekday["weekday"],
        categories=weekday_order,
        ordered=True
    )

    weekday = weekday.sort_values("weekday")

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            hourly,
            x="pickup_hour",
            y="rides",
            title="Ride Demand by Hour",
            labels={
                "pickup_hour": "Hour of Day",
                "rides": "Number of Rides"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        fig = px.bar(
            weekly,
            x="week_start",
            y="rides",
            title="Weekly Ride Volume",
            labels={
                "week_start": "Week",
                "rides": "Number of Rides"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            weekday,
            x="weekday",
            y="rides",
            title="Demand by Day of Week"
        )

        st.plotly_chart(fig, use_container_width=True)

    payment = (
        filtered.groupby("payment_method", as_index=False)
        .agg(rides=("ride_id", "count"))
        .sort_values("rides", ascending=False)
    )

    with right:

        fig = px.bar(
            payment,
            x="payment_method",
            y="rides",
            title="Rides by Payment Method",
            text_auto=True
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("6. Customer Experience and Surge Analysis")

    left, right = st.columns(2)

    if "surge_multiplier" in filtered.columns:

        surge = (
            filtered.groupby("surge_multiplier", as_index=False)
            .agg(
                average_fare=("fare_amount", "mean"),
                rides=("ride_id", "count")
            )
            .sort_values("surge_multiplier")
        )

        with left:

            fig = px.bar(
                surge,
                x="surge_multiplier",
                y="average_fare",
                title="Average Fare by Surge Multiplier"
            )

            st.plotly_chart(fig, use_container_width=True)

    if "customer_rating" in filtered.columns:

        ratings = filtered.dropna(subset=["customer_rating"])

        with right:

            if not ratings.empty:

                fig = px.histogram(
                    ratings,
                    x="customer_rating",
                    nbins=10,
                    title="Customer Rating Distribution"
                )

                st.plotly_chart(fig, use_container_width=True)

            else:
                st.info("No customer ratings available.")

    cols = st.columns(3)

    if "customer_rating" in filtered.columns:

        average_rating = filtered["customer_rating"].mean()

        cols[0].metric(
            "Average Customer Rating",
            f"{average_rating:.2f}"
            if pd.notna(average_rating) else "N/A"
        )

    if "is_complaint" in filtered.columns:

        complaints = filtered["is_complaint"].astype(str).str.lower().isin(
            ["true", "1", "yes"]
        ).sum()

        cols[1].metric("Complaints", f"{complaints:,}")

    if "Tips" in filtered.columns:

        cols[2].metric(
            "Total Tips",
            money(filtered["Tips"].fillna(0).sum())
        )

    st.divider()

    st.subheader("7. AI / ML Demand Forecast")

    if forecast.empty:

        st.warning(
            "Forecast file not found. Run "
            "python AI_Features/demand_forecasting.py first."
        )

    elif {
        "city", "forecast_date", "predicted_rides"
    }.issubset(forecast.columns):

        forecast_view = forecast.copy()

        if selected_cities:

            forecast_view = forecast_view[
                forecast_view["city"].astype(str).isin(selected_cities)
            ]

        if not forecast_view.empty:

            predicted_total = forecast_view["predicted_rides"].sum()

            st.metric(
                "Predicted Rides in Forecast Period",
                f"{predicted_total:,.0f}"
            )

            daily_forecast = (
                forecast_view.groupby("forecast_date", as_index=False)
                .agg(predicted_rides=("predicted_rides", "sum"))
            )

            city_forecast = (
                forecast_view.groupby("city", as_index=False)
                .agg(predicted_rides=("predicted_rides", "sum"))
                .sort_values("predicted_rides", ascending=False)
            )

            left, right = st.columns(2)

            with left:

                fig = px.bar(
                    daily_forecast,
                    x="forecast_date",
                    y="predicted_rides",
                    title="Predicted Daily Ride Demand",
                    text_auto=".0f"
                )

                st.plotly_chart(fig, use_container_width=True)

            with right:

                fig = px.bar(
                    city_forecast,
                    x="city",
                    y="predicted_rides",
                    title="Predicted Rides by City",
                    text_auto=".0f"
                )

                st.plotly_chart(fig, use_container_width=True)

            with st.expander("View Forecast Data"):
                st.dataframe(forecast_view, use_container_width=True)

        else:
            st.info("No forecast data for selected cities.")

    else:
        st.warning("Forecast file has unexpected column names.")

    if not evaluation.empty:

        st.markdown("Model Evaluation")

        if {"city", "MAE"}.issubset(evaluation.columns):

            evaluation_view = evaluation.sort_values(
                "MAE", ascending=True
            )

            fig = px.bar(
                evaluation_view,
                x="MAE",
                y="city",
                orientation="h",
                title="Model Error (MAE) by City",
                text_auto=".2f"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                evaluation_view,
                use_container_width=True
            )

        else:
            st.warning("Evaluation file needs city and MAE columns.")

    st.divider()

    st.subheader("8. Business Insights and Gemini AI Analyst")

    if BUSINESS_FILE.exists():

        st.markdown("Saved Business Insights")

        st.text(
            BUSINESS_FILE.read_text(
                encoding="utf-8",
                errors="ignore"
            )
        )

    else:
        st.caption("Saved business insights file not found.")

    st.markdown("Live Gemini Analysis")

    st.write(
        "Click the button to generate a fresh AI report "
        "using the currently filtered dashboard data."
    )

    if st.button("Generate Live Gemini Insights", type="primary"):

        try:

            from google import genai

            try:
                GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
                GEMINI_MODEL = st.secrets.get("GEMINI_MODEL", "gemini-2.5-flash")
            except Exception:
                GEMINI_API_KEY = ""
                GEMINI_MODEL = "gemini-2.5-flash"

            GEMINI_API_KEY = GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", "")
            GEMINI_MODEL = os.getenv("GEMINI_MODEL", GEMINI_MODEL)

            if not GEMINI_API_KEY:

                st.error("Add GEMINI_API_KEY in Streamlit Cloud Settings → Secrets, or set it as an environment variable.")

            else:

                summary = {
                    "total_rides": int(total_rides),
                    "completed_rides": int(completed),
                    "cancelled_rides": int(cancelled),
                    "no_driver_found_rides": int(no_driver),
                    "ride_status_breakdown": status_counts.to_dict(
                        orient="records"
                    ),
                    "completion_rate_percent": round(
                        completion_rate, 2
                    ),
                    "total_fare_revenue_inr": round(
                        float(total_revenue), 2
                    ),
                    "average_fare_inr": (
                        round(float(avg_fare), 2)
                        if pd.notna(avg_fare) else 0
                    ),
                    "uber_commission_inr": round(
                        float(commission), 2
                    ),
                    "rides_by_city": city_rides.to_dict(
                        orient="records"
                    ),
                    "revenue_by_ride_type_inr": type_revenue.to_dict(
                        orient="records"
                    ),
                    "rides_by_payment": payment.to_dict(
                        orient="records"
                    )
                }

                prompt = """
You are a professional business data analyst analyzing Uber Rides India data.

Prepare a detailed report with these sections:

1. Executive Summary
2. Key Findings
3. Business Reasons
4. Operational Recommendations
5. Data Limitations

STRICT CURRENCY RULES:
- This is an Indian dataset.
- Use Indian Rupees (₹) for every monetary value.
- Never use $, USD, dollars or foreign currency.
- Example: ₹11,260,504.03 and ₹130.77.
- Do not convert or change the original values.
- Apply ₹ to revenue, average fare, commission and ride-type revenue.

RIDE STATUS RULES:
- Completed, Cancelled and No Driver Found are separate statuses.
- Use the exact counts from the supplied data.
- Never describe No Driver Found rides as ongoing, pending or unmatched.
- Do not invent missing ride counts.
- Pickup timestamps are available in the dashboard dataset.

ACCURACY RULES:
- Analyze only the supplied filtered dashboard data.
- Do not invent numbers, percentages or facts.
- Never call revenue profit.
- Do not claim profitability without expense data.
- Do not present possible business reasons as confirmed facts.
- Do not make unsupported claims about traffic or customer behaviour.
- Use the actual city, ride type and payment figures supplied.
- If information is insufficient, clearly mention the limitation.

FORMATTING RULES:
- Use simple professional English.
- Use plain text without Markdown.
- Do not use #, **, *, backticks or Markdown bullet symbols.
- Use numbered headings.
- Write clear paragraphs.
- Avoid repeating findings.

Analyze the following dashboard data:

""" + json.dumps(summary, indent=2, default=str)

                client = genai.Client(api_key=GEMINI_API_KEY)

                with st.spinner(
                    "Gemini is analyzing the filtered ride data..."
                ):

                    response = client.models.generate_content(
                        model=GEMINI_MODEL,
                        contents=prompt
                    )

                report = response.text or (
                    "Gemini returned an empty response."
                )

                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

                GEMINI_FILE.write_text(
                    report.strip(),
                    encoding="utf-8"
                )

                st.session_state["live_gemini_report"] = report.strip()

                st.success(
                    "Live Gemini analysis generated successfully."
                )

        except ImportError:
            st.error("Install google-genai: pip install google-genai")

        except Exception as error:
            st.error(f"Gemini analysis failed: {error}")

    if "live_gemini_report" in st.session_state:

        st.markdown("Latest Live Gemini Report")

        st.text(st.session_state["live_gemini_report"])

    elif GEMINI_FILE.exists():

        st.markdown("Previously Saved Gemini Report")

        st.info(
            "This is a saved AI-generated report. It is not a live "
            "Gemini response from this dashboard. Click the button "
            "above to generate a fresh response."
        )

        st.text(
            GEMINI_FILE.read_text(
                encoding="utf-8",
                errors="ignore"
            )
        )

    st.divider()

    st.subheader("9. Recommendations and Downloads")

    recommendations = []

    if completion_rate < 85:

        recommendations.append(
            "Review cancellation and driver allocation patterns "
            "to improve ride completion."
        )

    if cancelled > 0:

        recommendations.append(
            "Study cancellation patterns by city, hour and ride type."
        )

    if not city_rides.empty:

        top_city = city_rides.iloc[0]["city"]

        recommendations.append(
            f"{top_city} has the highest ride volume in the "
            "current filtered data. Check driver availability "
            "during its peak hours."
        )

    if not recommendations:

        recommendations.append(
            "Continue monitoring ride completion, demand patterns "
            "and customer ratings."
        )

    for item in recommendations:
        st.write(item)

    st.download_button(
        "Download Filtered Ride Data",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="uber_filtered_rides.csv",
        mime="text/csv"
    )

    if not forecast.empty:

        st.download_button(
            "Download Demand Forecast",
            data=forecast.to_csv(index=False).encode("utf-8"),
            file_name="demand_forecast.csv",
            mime="text/csv"
        )

    if GEMINI_FILE.exists():

        st.download_button(
            "Download Gemini Report",
            data=GEMINI_FILE.read_text(
                encoding="utf-8",
                errors="ignore"
            ),
            file_name="gemini_ai_insights.txt",
            mime="text/plain"
        )

    st.caption(
        "Uber Rides India Analytics | Streamlit Data Analytics Project"
    )


if __name__ == "__main__":
    main()
