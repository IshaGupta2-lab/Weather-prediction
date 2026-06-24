import streamlit as st
import joblib
import numpy as np



model = joblib.load(
    "weather_model.pkl"
)



st.title(
    "🌦️ Weather Prediction System"
)



st.write(
    "Predict temperature using weather conditions"
)



humidity = st.number_input(
    "Humidity (%)"
)


pressure = st.number_input(
    "Pressure"
)


wind_speed = st.number_input(
    "Wind Speed"
)


rainfall = st.number_input(
    "Rainfall"
)



if st.button("Predict Temperature"):


    input_data = np.array(
        [
            humidity,
            pressure,
            wind_speed,
            rainfall
        ]
    ).reshape(1,-1)



    prediction = model.predict(
        input_data
    )



    st.success(
        f"Predicted Temperature: {prediction[0]:.2f} °C"
    )