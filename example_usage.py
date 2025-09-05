"""
Example Usage of Stock Market Analysis Tool
"""

from data_fetcher import StockDataFetcher
from trend_analysis import TrendAnalyzer
from arima_model import ARIMAPredictor
from lstm_model import LSTMPredictor
from random_forest_model import RandomForestPredictor

def example_basic_analysis():
    """Example: Basic stock analysis"""
    print("=== Basic Stock Analysis Example ===")
    
    # Initialize data fetcher
    fetcher = StockDataFetcher()
    
    # Fetch data for Apple
    data = fetcher.fetch_stock_data('AAPL', period='1y')
    
    if data is not None:
        print(f"Data shape: {data.shape}")
        print(f"Columns: {list(data.columns)}")
        print(f"Date range: {data.index[0]} to {data.index[-1]}")
        
        # Get company info
        info = fetcher.get_company_info()
        if info:
            print(f"Company: {info['name']}")
            print(f"Sector: {info['sector']}")
            print(f"Industry: {info['industry']}")

def example_trend_analysis():
    """Example: Trend analysis"""
    print("\n=== Trend Analysis Example ===")
    
    # Fetch data
    fetcher = StockDataFetcher()
    data = fetcher.fetch_stock_data('GOOGL', period='6mo')
    
    if data is not None:
        # Perform trend analysis
        analyzer = TrendAnalyzer(data)
        analysis = analyzer.analyze_trends('GOOGL')
        
        print(f"Current Price: ${analysis['current_price']:.2f}")
        print(f"1 Day Change: {analysis['price_change_1d']:+.2f}%")
        print(f"5 Day Change: {analysis['price_change_5d']:+.2f}%")
        print(f"Volume Trend: {analysis['volume_trend']}")
        print(f"RSI Signal: {analysis['rsi_signals']}")

def example_arima_prediction():
    """Example: ARIMA prediction"""
    print("\n=== ARIMA Prediction Example ===")
    
    # Fetch data
    fetcher = StockDataFetcher()
    data = fetcher.fetch_stock_data('MSFT', period='2y')
    
    if data is not None:
        # Create ARIMA predictor
        arima_predictor = ARIMAPredictor(data)
        arima_predictor.prepare_data('MSFT')
        
        # Fit model
        if arima_predictor.fit_model():
            # Make predictions
            predictions, conf_int = arima_predictor.predict(steps=10)
            
            if predictions is not None:
                print(f"Next 5 day predictions:")
                for i in range(min(5, len(predictions))):
                    print(f"Day {i+1}: ${predictions.iloc[i]:.2f}")

def example_lstm_prediction():
    """Example: LSTM prediction (simplified)"""
    print("\n=== LSTM Prediction Example ===")
    
    # Fetch data
    fetcher = StockDataFetcher()
    data = fetcher.fetch_stock_data('TSLA', period='1y')
    
    if data is not None:
        # Create LSTM predictor
        lstm_predictor = LSTMPredictor(data)
        lstm_predictor.prepare_data('TSLA', sequence_length=30)
        lstm_predictor.build_model(lstm_units=[25, 25], dropout_rate=0.2)
        
        # Train model (with fewer epochs for demo)
        if lstm_predictor.train_model(epochs=10, batch_size=16):
            # Make predictions
            predictions = lstm_predictor.predict(steps=5)
            
            if predictions is not None:
                print(f"Next 5 day predictions:")
                for i in range(min(5, len(predictions))):
                    print(f"Day {i+1}: ${predictions[i]:.2f}")

def example_random_forest_prediction():
    """Example: Random Forest prediction"""
    print("\n=== Random Forest Prediction Example ===")
    
    # Fetch data
    fetcher = StockDataFetcher()
    data = fetcher.fetch_stock_data('AMZN', period='1y')
    
    if data is not None:
        # Create Random Forest predictor
        rf_predictor = RandomForestPredictor(data)
        rf_predictor.prepare_data('AMZN', prediction_horizon=1)
        rf_predictor.build_model(n_estimators=50, max_depth=10)
        
        # Train model
        if rf_predictor.train_model(use_feature_selection=True, k=10):
            # Make predictions
            predictions = rf_predictor.predict(steps=5)
            
            if predictions is not None:
                print(f"Next 5 day predictions:")
                for i in range(min(5, len(predictions))):
                    print(f"Day {i+1}: ${predictions[i]:.2f}")
                
                # Show feature importance
                print(f"\nTop 5 important features:")
                for i, (_, row) in enumerate(rf_predictor.feature_importance.head(5).iterrows()):
                    print(f"{i+1}. {row['feature']}: {row['importance']:.4f}")

def example_comprehensive_analysis():
    """Example: Comprehensive analysis using main.py"""
    print("\n=== Comprehensive Analysis Example ===")
    print("This would run the full analysis pipeline...")
    print("Run: python main.py --symbol AAPL --period 1y")
    print("Or: python main.py --dashboard")

def main():
    """Run all examples"""
    print("Stock Market Analysis - Example Usage")
    print("=" * 50)
    
    try:
        # Run examples
        example_basic_analysis()
        example_trend_analysis()
        example_arima_prediction()
        example_lstm_prediction()
        example_random_forest_prediction()
        example_comprehensive_analysis()
        
        print("\n" + "=" * 50)
        print("All examples completed successfully!")
        print("For more advanced usage, see README.md")
        
    except Exception as e:
        print(f"Error running examples: {str(e)}")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")

if __name__ == "__main__":
    main()
