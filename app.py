
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Bike Demand Prediction",
    page_icon="🚲",
    layout="wide"
)

st.title("🚲 Smart City Bike Demand Prediction")
st.subheader("Advanced LSTM Based Forecasting System")

st.write(
    "This application predicts the next hour's bike rental demand "
    "using the previous 24 hours of data."
)

# --------------------------------
# 2. Load Model and Scalers
# --------------------------------

@st.cache_resource
def load_model_files():
    model = tf.keras.models.load_model("bike_demand_lstm.keras")
    x_scaler = joblib.load("x_scaler.pkl")
    y_scaler = joblib.load("y_scaler.pkl")
    return model, x_scaler, y_scaler


try:
    model, x_scaler, y_scaler = load_model_files()
except Exception as e:
    st.error(f"Model files load nahi hui: {e}")
    st.stop()


# --------------------------------
# 3. Load Dataset
# --------------------------------

@st.cache_data
def load_dataset():
    data = pd.read_csv("hour.csv")

    data["dteday"] = pd.to_datetime(data["dteday"])
    data = data.sort_values(
        ["dteday", "hr"]
    ).reset_index(drop=True)

    return data


try:
    df = load_dataset()
except Exception as e:
    st.error(f"hour.csv load nahi hui: {e}")
    st.stop()


# --------------------------------
# 4. Feature Engineering
# --------------------------------

df["hour_sin"] = np.sin(2 * np.pi * df["hr"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hr"] / 24)

df["month_sin"] = np.sin(2 * np.pi * df["mnth"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["mnth"] / 12)

df["weekday_sin"] = np.sin(2 * np.pi * df["weekday"] / 7)
df["weekday_cos"] = np.cos(2 * np.pi * df["weekday"] / 7)


features = [
    "season", "yr", "holiday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed",
    "hour_sin", "hour_cos",
    "month_sin", "month_cos",
    "weekday_sin", "weekday_cos"
]


# --------------------------------
# 5. Dashboard Information
# --------------------------------

st.divider()

col1, col2, col3 = st.columns(3)

col1.metric("Total Records", f"{len(df):,}")
col2.metric("Total Bike Rentals", f"{int(df['cnt'].sum()):,}")
col3.metric("Average Hourly Demand", f"{df['cnt'].mean():.0f}")

st.divider()

# --------------------------------
# 6. Historical Data
# --------------------------------

st.header("📊 Historical Bike Rental Data")

st.write("Dataset ke last 24 hours ka rental pattern:")

last_24_data = df.tail(24)

st.line_chart(
    last_24_data.set_index(
        last_24_data["dteday"].dt.strftime("%d-%m-%Y")
        + " "
        + last_24_data["hr"].astype(str) + ":00"
    )["cnt"]
)

with st.expander("View Dataset"):
    st.dataframe(df.tail(20), use_container_width=True)


# --------------------------------
# 7. Next Hour Prediction
# --------------------------------

st.divider()
st.header("🔮 Next Hour Bike Demand Prediction")

if st.button("Predict Next Hour Demand", type="primary"):

    if len(df) < 24:
        st.error("Prediction ke liye minimum 24 records chahiye.")

    else:
        # Last 24 hours ke features
        last_24_features = df[features].tail(24).values

        # Scaling
        scaled_data = x_scaler.transform(last_24_features)

        # LSTM input shape
        input_data = np.expand_dims(scaled_data, axis=0)

        # Prediction
        prediction_scaled = model.predict(
            input_data,
            verbose=0
        )

        # Original scale mein convert karna
        prediction = y_scaler.inverse_transform(
            prediction_scaled
        )

        predicted_demand = max(
            0, int(round(float(prediction[0][0])))
        )

        # Last available date and hour
        last_date = df.iloc[-1]["dteday"]
        last_hour = int(df.iloc[-1]["hr"])

        next_hour = (last_hour + 1) % 24

        if last_hour == 23:
            next_date = last_date + pd.Timedelta(days=1)
        else:
            next_date = last_date

        st.success("Prediction Generated Successfully!")

        st.metric(
            label="Predicted Bike Rentals",
            value=f"{predicted_demand:,} bikes"
        )

        st.info(
            f"Forecast time: {next_date.strftime('%d-%m-%Y')} "
            f"at {next_hour:02d}:00"
        )

        st.caption(
            "Prediction previous 24 hours ke data par based hai. "
            "Ye estimated demand hai, actual rental count nahi."
        )


# --------------------------------
# 8. About Project
# --------------------------------

st.divider()

st.header("ℹ️ About This Project")

st.write("""
This project uses a stacked standard LSTM deep learning model
to predict hourly bike rental demand.

The model uses:
- Previous 24 hours of historical data
- Weather conditions
- Temperature and humidity
- Seasonal and time-related features

The objective is to support better bike availability
planning in smart city bike-sharing systems.
""")

st.caption("Developed using Python, TensorFlow, Keras and Streamlit.")
