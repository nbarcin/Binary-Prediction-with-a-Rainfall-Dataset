import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Rainfall Prediction",
    page_icon="🌧️",
    layout="centered"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "final_model_rainfall.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "model_features_rainfall.pkl")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, features


def build_features(
    day,
    pressure,
    maxtemp,
    temparature,
    mintemp,
    dewpoint,
    humidity,
    cloud,
    sunshine,
    winddirection,
    windspeed,
    windspeed_median=10.0
):
    df = pd.DataFrame([{
        "day": day,
        "pressure": pressure,
        "maxtemp": maxtemp,
        "temparature": temparature,
        "mintemp": mintemp,
        "dewpoint": dewpoint,
        "humidity": humidity,
        "cloud": cloud,
        "sunshine": sunshine,
        "winddirection": winddirection,
        "windspeed": windspeed
    }])

    # Same feature engineering used in training
    df["temp_range"] = df["maxtemp"] - df["mintemp"]
    df["temp_mean"] = (df["maxtemp"] + df["mintemp"]) / 2
    df["dew_temp_diff"] = df["temparature"] - df["dewpoint"]

    df["humidity_cloud"] = df["humidity"] * df["cloud"]
    df["humidity_gap"] = df["humidity"] - df["dewpoint"]
    df["cloud_sun_interaction"] = df["cloud"] * df["sunshine"]
    df["sunshine_ratio"] = df["sunshine"] / (df["cloud"] + 1)
    df["cloud_humidity_ratio"] = df["cloud"] / (df["humidity"] + 1)

    df["sunshine_per_temp"] = df["sunshine"] / (df["temparature"] + 1)
    df["temp_pressure_ratio"] = df["temparature"] / (df["pressure"] + 1)

    df["wind_power"] = df["windspeed"] ** 2
    df["wind_energy"] = df["windspeed"] * df["winddirection"]
    df["wind_sin"] = np.sin(np.radians(df["winddirection"]))
    df["wind_cos"] = np.cos(np.radians(df["winddirection"]))

    df["pressure_temp"] = df["pressure"] * df["temparature"]
    df["pressure_humidity"] = df["pressure"] * df["humidity"]

    df["day_sin"] = np.sin(2 * np.pi * df["day"] / 365)
    df["day_cos"] = np.cos(2 * np.pi * df["day"] / 365)

    df["is_humid"] = (df["humidity"] > 70).astype(int)
    df["is_cloudy"] = (df["cloud"] > 60).astype(int)
    df["is_windy"] = (df["windspeed"] > windspeed_median).astype(int)

    return df


def main():
    st.title("🌧️ Rainfall Prediction")
    st.write(
        "This app predicts whether rainfall is likely based on weather conditions "
        "such as temperature, humidity, cloud cover, sunshine, and wind."
    )

    try:
        model, feature_names = load_artifacts()
    except FileNotFoundError as e:
        st.error(f"Model file not found: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Failed to load model artifacts: {e}")
        st.stop()

    with st.sidebar:
        st.header("Weather Inputs")

        day = st.slider("Day of Year", 1, 365, 180)
        pressure = st.number_input("Pressure", min_value=900.0, max_value=1100.0, value=1013.0, step=0.1)
        maxtemp = st.number_input("Max Temperature", min_value=-20.0, max_value=60.0, value=30.0, step=0.1)
        temparature = st.number_input("Temperature", min_value=-20.0, max_value=60.0, value=25.0, step=0.1)
        mintemp = st.number_input("Min Temperature", min_value=-30.0, max_value=50.0, value=20.0, step=0.1)
        dewpoint = st.number_input("Dew Point", min_value=-30.0, max_value=40.0, value=18.0, step=0.1)
        humidity = st.slider("Humidity", 0.0, 100.0, 70.0, 1.0)
        cloud = st.slider("Cloud Cover", 0.0, 100.0, 50.0, 1.0)
        sunshine = st.number_input("Sunshine", min_value=0.0, max_value=24.0, value=6.0, step=0.1)
        winddirection = st.slider("Wind Direction", 0.0, 360.0, 180.0, 1.0)
        windspeed = st.number_input("Wind Speed", min_value=0.0, max_value=100.0, value=10.0, step=0.1)

    # use training median if present in feature list metadata? fallback to 10.0
    input_df = build_features(
        day=day,
        pressure=pressure,
        maxtemp=maxtemp,
        temparature=temparature,
        mintemp=mintemp,
        dewpoint=dewpoint,
        humidity=humidity,
        cloud=cloud,
        sunshine=sunshine,
        winddirection=winddirection,
        windspeed=windspeed,
        windspeed_median=10.0
    )

    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    st.subheader("Prepared Model Input")
    st.dataframe(input_df)

    if st.button("Predict"):
        try:
            if hasattr(model, "predict_proba"):
                probability = float(model.predict_proba(input_df)[0][1])
                prediction = int(probability >= 0.5)
            else:
                prediction = int(model.predict(input_df)[0])
                probability = None
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Prediction: Rainfall")
        else:
            st.info("Prediction: No Rainfall")

        if probability is not None:
            st.metric("Rainfall Probability", f"{probability:.2%}")
            st.metric("No Rainfall Probability", f"{1 - probability:.2%}")


if __name__ == "__main__":
    main()