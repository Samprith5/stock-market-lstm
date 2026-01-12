Stock Market Prediction using LSTM and Sentiment Analysis

This project aims to predict future stock prices by learning patterns from historical market data and enhancing those predictions using news based sentiment. Traditional price only models miss important signals that come from public and financial news, so this system was designed to combine both numerical time series data and textual market sentiment.

The core of the project is a Long Short Term Memory neural network trained on historical stock prices downloaded from Yahoo Finance. The data is cleaned, scaled, and converted into rolling time windows so the model can learn long term trends and short term movements. Moving averages are added to provide additional context about market momentum.

The model is evaluated using Root Mean Squared Error and tested through rolling multi day forecasts, which simulate how the model would perform when predicting future prices. A seven day forecasting module is included to visualize both predictions and uncertainty. The project is built so that a RoBERTa based sentiment model and a Streamlit web interface can be integrated for real time use.
