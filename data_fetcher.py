"""
Stock Market Data Fetcher using Yahoo Finance API
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class StockDataFetcher:
    def __init__(self):
        self.data = None
        self.symbol = None
        
    def fetch_stock_data(self, symbol, period="1y", interval="1d"):
        """
        Fetch stock data from Yahoo Finance
        
        Args:
            symbol (str): Stock symbol (e.g., 'AAPL', 'GOOGL', 'MSFT')
            period (str): Data period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            interval (str): Data interval ('1m', '2m', '5m', '15m', '30m', '60m', '90m', '1h', '1d', '5d', '1wk', '1mo', '3mo')
        
        Returns:
            pandas.DataFrame: Stock data with OHLCV information
        """
        try:
            self.symbol = symbol.upper()
            ticker = yf.Ticker(self.symbol)
            
            # Fetch historical data
            self.data = ticker.history(period=period, interval=interval)
            
            if self.data.empty:
                raise ValueError(f"No data found for symbol: {symbol}")
            
            # Add additional technical indicators
            self._add_technical_indicators()
            
            print(f"Successfully fetched {len(self.data)} records for {self.symbol}")
            return self.data
            
        except Exception as e:
            print(f"Error fetching data for {symbol}: {str(e)}")
            return None
    
    def _add_technical_indicators(self):
        """Add technical indicators to the data"""
        if self.data is None or self.data.empty:
            return
        
        # Moving Averages
        self.data['MA_5'] = self.data['Close'].rolling(window=5).mean()
        self.data['MA_10'] = self.data['Close'].rolling(window=10).mean()
        self.data['MA_20'] = self.data['Close'].rolling(window=20).mean()
        self.data['MA_50'] = self.data['Close'].rolling(window=50).mean()
        self.data['MA_200'] = self.data['Close'].rolling(window=200).mean()
        
        # Exponential Moving Averages
        self.data['EMA_12'] = self.data['Close'].ewm(span=12).mean()
        self.data['EMA_26'] = self.data['Close'].ewm(span=26).mean()
        
        # MACD
        self.data['MACD'] = self.data['EMA_12'] - self.data['EMA_26']
        self.data['MACD_Signal'] = self.data['MACD'].ewm(span=9).mean()
        self.data['MACD_Histogram'] = self.data['MACD'] - self.data['MACD_Signal']
        
        # RSI (Relative Strength Index)
        self.data['RSI'] = self._calculate_rsi(self.data['Close'])
        
        # Bollinger Bands
        self.data['BB_Middle'] = self.data['Close'].rolling(window=20).mean()
        bb_std = self.data['Close'].rolling(window=20).std()
        self.data['BB_Upper'] = self.data['BB_Middle'] + (bb_std * 2)
        self.data['BB_Lower'] = self.data['BB_Middle'] - (bb_std * 2)
        
        # Volume indicators
        self.data['Volume_MA'] = self.data['Volume'].rolling(window=20).mean()
        
        # Price change indicators
        self.data['Price_Change'] = self.data['Close'].pct_change()
        self.data['Price_Change_5d'] = self.data['Close'].pct_change(periods=5)
        self.data['Price_Change_20d'] = self.data['Close'].pct_change(periods=20)
        
        # Volatility
        self.data['Volatility'] = self.data['Price_Change'].rolling(window=20).std()
        
    def _calculate_rsi(self, prices, period=14):
        """Calculate RSI (Relative Strength Index)"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def get_company_info(self):
        """Get company information"""
        if self.symbol is None:
            return None
        
        try:
            ticker = yf.Ticker(self.symbol)
            info = ticker.info
            return {
                'name': info.get('longName', 'N/A'),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A'),
                'market_cap': info.get('marketCap', 'N/A'),
                'pe_ratio': info.get('trailingPE', 'N/A'),
                'dividend_yield': info.get('dividendYield', 'N/A'),
                'description': info.get('longBusinessSummary', 'N/A')
            }
        except Exception as e:
            print(f"Error fetching company info: {str(e)}")
            return None
    
    def save_data(self, filename=None):
        """Save data to CSV file"""
        if self.data is None or self.data.empty:
            print("No data to save")
            return False
        
        if filename is None:
            filename = f"{self.symbol}_stock_data.csv"
        
        try:
            self.data.to_csv(filename)
            print(f"Data saved to {filename}")
            return True
        except Exception as e:
            print(f"Error saving data: {str(e)}")
            return False

def main():
    """Example usage"""
    fetcher = StockDataFetcher()
    
    # Fetch data for Apple Inc.
    data = fetcher.fetch_stock_data('AAPL', period='2y')
    
    if data is not None:
        print(f"\nData shape: {data.shape}")
        print(f"\nColumns: {list(data.columns)}")
        print(f"\nFirst few rows:")
        print(data.head())
        
        # Get company info
        info = fetcher.get_company_info()
        if info:
            print(f"\nCompany Info:")
            for key, value in info.items():
                print(f"{key}: {value}")
        
        # Save data
        fetcher.save_data()

if __name__ == "__main__":
    main()
