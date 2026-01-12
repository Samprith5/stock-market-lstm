import streamlit as st
from tensorflow.keras.models import load_model
from data import load_data, prepare
from forecast import forecast

model = load_model("lstm_model.h5")
df = load_data()
_,_,_,_,scaler = prepare(df)

st.title("Stock Price Predictor")

if st.button("Predict next 7 days"):
    last = df[-60:].values
    preds = forecast(model, last)
    st.write(preds)
