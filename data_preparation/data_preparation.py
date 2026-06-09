import pandas as pd
import numpy as np
import os
import json
from PyPDF2 import PdfReader
import yfinance as yf
from ta.momentum import RSIIndicator
from ta.trend import MACD
import matplotlib.pyplot as plt

def get_news_data(stock_path):
    data = []

    # Iterate through all files in the directory
    for file_name in os.listdir(stock_path):
        file_path = os.path.join(stock_path, file_name)
        with open(file_path, 'r', encoding='utf-8') as file:
            lines = file.readlines()

            for line in lines:
                # Parse the line as JSON
                record = json.loads(line.strip())
                # Extract the 'text' feature and join the words into a single string
                text = " ".join(record["text"])
                # Add the extracted text to the list
                data.append({'date': file_name, 'text': text})

    data = pd.DataFrame(data)

    return data

def add_fed_data(data, fed_path):
    fed = pd.read_csv(fed_path)
    fed.rename(columns={'DATE': 'date', 'FEDFUNDS': 'fed_funds_rate'}, inplace=True)

    fed['date'] = pd.to_datetime(fed['date'])
    date_range = pd.date_range(start=fed['date'].min(), end=fed['date'].max(), freq='D')
    daily_fed = pd.DataFrame({'date': date_range})
    daily_fed = pd.merge(daily_fed, fed, on='date', how='left')
    daily_fed['fed_funds_rate'] = daily_fed['fed_funds_rate'].ffill()

    data['date'] = pd.to_datetime(data['date'])
    data = data.merge(daily_fed, on='date', how='left')

    return data

def add_circulating_dollar_data(data, dollar_path):
    dollar_amount = pd.read_csv(dollar_path)
    dollar_amount.rename(columns={'DATE': 'date', 'CURRCIR': 'circulating_dollar_amount'}, inplace=True)

    dollar_amount['date'] = pd.to_datetime(dollar_amount['date'])
    date_range = pd.date_range(start=dollar_amount['date'].min(), end=dollar_amount['date'].max(), freq='D')
    daily_dollar = pd.DataFrame({'date': date_range})
    daily_dollar = pd.merge(daily_dollar, dollar_amount, on='date', how='left')
    daily_dollar['circulating_dollar_amount'] = daily_dollar['circulating_dollar_amount'].ffill()

    data = data.merge(daily_dollar, on='date', how='left')

    return data

def add_price_and_metrics(data, ticker, start_date, end_date):
    price_data = yf.download(ticker, start=start_date, end=end_date)
    if not isinstance(price_data, pd.DataFrame):
        raise ValueError("Failed to fetch data")
    
    price_data = price_data.iloc[1:].reset_index()

    # Rename the columns correctly
    price_data.columns = ['Date', 'Close', 'High', 'Low', 'Open', 'Volume']

    rsi_indicator = RSIIndicator(close=price_data['Close'], window=14)
    price_data['RSI'] = rsi_indicator.rsi()

    macd = MACD(close=price_data['Close'], window_slow=26, window_fast=12, window_sign=9)
    price_data['MACD'] = macd.macd()
    price_data['MACD_Signal'] = macd.macd_signal()

    price_data = price_data[["Date", "Close", "Volume", "RSI", "MACD", "MACD_Signal"]].reset_index()

    price_data.rename(columns={'Date': 'date', 'Close':'price', 'Volume':'volume_of_stock'}, inplace=True)

    price_data['date'] = pd.to_datetime(price_data['date'])
    data = data.merge(price_data, on='date', how='left')

    return data

if __name__ == '__main__':
    stock = "ORCL"
    stock_path = f"./stocknet-dataset-master/tweet/preprocessed/{stock}/"

    fed_path = "./FEDFUNDS.csv"

    dollar_path = "./CURRCIR.csv"

    ticker = stock
    start_date = "2000-01-01"
    end_date = "2024-12-01"

    data = get_news_data(stock_path)
    data = add_fed_data(data, fed_path)
    data = add_circulating_dollar_data(data, dollar_path)
    data = add_price_and_metrics(data, ticker, start_date, end_date)

    data.to_csv(f"./{stock}_data.csv", index=False)

    print(data.head())