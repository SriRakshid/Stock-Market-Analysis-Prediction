"""
Main Stock Market Analysis Application
"""

import sys
import os
import argparse
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data_fetcher import StockDataFetcher
from trend_analysis import TrendAnalyzer
from arima_model import ARIMAPredictor
from lstm_model import LSTMPredictor
from random_forest_model import RandomForestPredictor

class StockMarketAnalyzer:
    def __init__(self):
        self.data = None
        self.symbol = None
        self.fetcher = StockDataFetcher()
        self.trend_analyzer = None
        self.arima_predictor = None
        self.lstm_predictor = None
        self.rf_predictor = None
        
    def analyze_stock(self, symbol, period="2y", run_models=True, save_results=True):
        """
        Perform comprehensive stock analysis
        
        Args:
            symbol (str): Stock symbol
            period (str): Data period
            run_models (bool): Whether to run ML models
            save_results (bool): Whether to save results
        """
        print(f"\n{'='*60}")
        print(f"STOCK MARKET ANALYSIS - {symbol.upper()}")
        print(f"{'='*60}")
        print(f"Analysis started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        try:
            # Step 1: Fetch data
            print(f"\n1. Fetching data for {symbol.upper()}...")
            self.data = self.fetcher.fetch_stock_data(symbol.upper(), period=period)
            
            if self.data is None or self.data.empty:
                print(f"❌ Error: No data found for symbol {symbol}")
                return False
            
            self.symbol = symbol.upper()
            print(f"✅ Data fetched successfully: {len(self.data)} records")
            
            # Step 2: Trend Analysis
            print(f"\n2. Performing trend analysis...")
            self.trend_analyzer = TrendAnalyzer(self.data)
            trend_analysis = self.trend_analyzer.analyze_trends(self.symbol)
            
            # Print trend analysis report
            trend_report = self.trend_analyzer.generate_trend_report(self.symbol)
            print(trend_report)
            
            if save_results:
                # Save trend analysis plot
                self.trend_analyzer.plot_trend_analysis()
            
            # Step 3: Run ML Models (if requested)
            if run_models:
                print(f"\n3. Running Machine Learning Models...")
                
                # ARIMA Model
                print(f"\n3.1. ARIMA Model...")
                try:
                    self.arima_predictor = ARIMAPredictor(self.data)
                    self.arima_predictor.prepare_data(self.symbol)
                    
                    if self.arima_predictor.fit_model():
                        self.arima_predictor.predict(steps=30)
                        arima_report = self.arima_predictor.generate_prediction_report()
                        print(arima_report)
                        
                        if save_results:
                            self.arima_predictor.plot_predictions()
                            self.arima_predictor.plot_diagnostics()
                    else:
                        print("❌ ARIMA model failed to fit")
                except Exception as e:
                    print(f"❌ ARIMA model error: {str(e)}")
                
                # LSTM Model
                print(f"\n3.2. LSTM Model...")
                try:
                    self.lstm_predictor = LSTMPredictor(self.data)
                    self.lstm_predictor.prepare_data(self.symbol, sequence_length=60)
                    self.lstm_predictor.build_model(lstm_units=[50, 50], dropout_rate=0.2)
                    
                    if self.lstm_predictor.train_model(epochs=50, batch_size=32):
                        self.lstm_predictor.predict(steps=30)
                        lstm_report = self.lstm_predictor.generate_prediction_report()
                        print(lstm_report)
                        
                        if save_results:
                            self.lstm_predictor.plot_training_history()
                            self.lstm_predictor.plot_predictions()
                            self.lstm_predictor.plot_test_predictions()
                            self.lstm_predictor.save_model()
                    else:
                        print("❌ LSTM model failed to train")
                except Exception as e:
                    print(f"❌ LSTM model error: {str(e)}")
                
                # Random Forest Model
                print(f"\n3.3. Random Forest Model...")
                try:
                    self.rf_predictor = RandomForestPredictor(self.data)
                    self.rf_predictor.prepare_data(self.symbol, prediction_horizon=1)
                    self.rf_predictor.build_model(n_estimators=100, max_depth=20)
                    
                    if self.rf_predictor.train_model(use_feature_selection=True, k=20):
                        self.rf_predictor.predict(steps=30)
                        rf_report = self.rf_predictor.generate_prediction_report()
                        print(rf_report)
                        
                        if save_results:
                            self.rf_predictor.plot_feature_importance()
                            self.rf_predictor.plot_predictions()
                            self.rf_predictor.plot_test_predictions()
                            self.rf_predictor.save_model()
                    else:
                        print("❌ Random Forest model failed to train")
                except Exception as e:
                    print(f"❌ Random Forest model error: {str(e)}")
            
            # Step 4: Save data
            if save_results:
                print(f"\n4. Saving results...")
                self.fetcher.save_data(f"{self.symbol}_stock_data.csv")
                print(f"✅ Data saved to {self.symbol}_stock_data.csv")
            
            print(f"\n{'='*60}")
            print(f"ANALYSIS COMPLETED SUCCESSFULLY!")
            print(f"Analysis finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"{'='*60}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error during analysis: {str(e)}")
            return False
    
    def run_dashboard(self, port=8050):
        """Run the interactive dashboard"""
        try:
            from dashboard import StockMarketDashboard
            dashboard = StockMarketDashboard()
            dashboard.run(debug=False, port=port)
        except Exception as e:
            print(f"❌ Error running dashboard: {str(e)}")
            print("Make sure all dependencies are installed: pip install -r requirements.txt")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Stock Market Analysis & Prediction Tool")
    parser.add_argument("--symbol", "-s", type=str, default="AAPL", 
                       help="Stock symbol to analyze (default: AAPL)")
    parser.add_argument("--period", "-p", type=str, default="2y", 
                       choices=["1y", "2y", "5y", "max"],
                       help="Data period (default: 2y)")
    parser.add_argument("--no-models", action="store_true", 
                       help="Skip ML model training (faster analysis)")
    parser.add_argument("--no-save", action="store_true", 
                       help="Don't save results to files")
    parser.add_argument("--dashboard", "-d", action="store_true", 
                       help="Run interactive dashboard")
    parser.add_argument("--port", type=int, default=8050, 
                       help="Dashboard port (default: 8050)")
    
    args = parser.parse_args()
    
    analyzer = StockMarketAnalyzer()
    
    if args.dashboard:
        print("🚀 Starting Interactive Dashboard...")
        print(f"Dashboard will be available at: http://localhost:{args.port}")
        analyzer.run_dashboard(port=args.port)
    else:
        # Run analysis
        success = analyzer.analyze_stock(
            symbol=args.symbol,
            period=args.period,
            run_models=not args.no_models,
            save_results=not args.no_save
        )
        
        if success:
            print(f"\n🎉 Analysis completed successfully!")
            print(f"Check the generated HTML files and CSV data for detailed results.")
        else:
            print(f"\n❌ Analysis failed. Please check the error messages above.")
            sys.exit(1)

if __name__ == "__main__":
    main()
