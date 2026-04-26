import streamlit as st
import requests

API_URL = "http://localhost:8000/predict"

st.title("Weekly Sales Prediction")
st.write("Enter input values and click Predict to get weekly sales forecast.")

store = st.number_input("Store", min_value=1, step=1, value=1)
date = st.date_input("Date")
holiday_flag = st.selectbox("Holiday Flag", options=[0, 1], index=0)
temperature = st.number_input("Temperature", value=70.0)
fuel_price = st.number_input("Fuel Price", value=3.0)
cpi = st.number_input("CPI", value=200.0)
unemployment = st.number_input("Unemployment", value=5.0)

if st.button("Predict"):
    payload = {
        "Store": int(store),
        "Date": date.strftime("%Y-%m-%d"),
        "Holiday_Flag": int(holiday_flag),
        "Temperature": float(temperature),
        "Fuel_Price": float(fuel_price),
        "CPI": float(cpi),
        "Unemployment": float(unemployment),
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.success(f"Predicted Weekly Sales: {result.get('prediction'):.3f}")
    except requests.exceptions.RequestException as err:
        st.error(f"API request failed: {err}")
    except ValueError:
        st.error("Invalid response from API.")

# To run this Streamlit app, save it as UI_StreamLit.py and run the command:
# streamlit run UI_StreamLit.py