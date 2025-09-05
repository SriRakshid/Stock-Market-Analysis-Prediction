"""
Test script to verify the Stock Market Analysis setup
"""

import sys
import importlib

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing imports...")
    
    required_modules = [
        'yfinance',
        'pandas',
        'numpy',
        'matplotlib',
        'seaborn',
        'plotly',
        'sklearn',
        'tensorflow',
        'statsmodels',
        'dash',
        'dash_bootstrap_components'
    ]
    
    failed_imports = []
    
    for module in required_modules:
        try:
            importlib.import_module(module)
            print(f"✅ {module}")
        except ImportError as e:
            print(f"❌ {module}: {str(e)}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        print("Please install missing dependencies: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All required modules imported successfully!")
        return True

def test_custom_modules():
    """Test if custom modules can be imported"""
    print("\nTesting custom modules...")
    
    custom_modules = [
        'data_fetcher',
        'trend_analysis',
        'arima_model',
        'lstm_model',
        'random_forest_model',
        'dashboard',
        'main'
    ]
    
    failed_imports = []
    
    for module in custom_modules:
        try:
            importlib.import_module(module)
            print(f"✅ {module}")
        except ImportError as e:
            print(f"❌ {module}: {str(e)}")
            failed_imports.append(module)
    
    if failed_imports:
        print(f"\n❌ Failed to import custom modules: {', '.join(failed_imports)}")
        return False
    else:
        print("\n✅ All custom modules imported successfully!")
        return True

def test_data_fetching():
    """Test basic data fetching functionality"""
    print("\nTesting data fetching...")
    
    try:
        from data_fetcher import StockDataFetcher
        
        fetcher = StockDataFetcher()
        data = fetcher.fetch_stock_data('AAPL', period='5d')
        
        if data is not None and not data.empty:
            print(f"✅ Data fetched successfully: {len(data)} records")
            print(f"   Date range: {data.index[0]} to {data.index[-1]}")
            print(f"   Columns: {list(data.columns)}")
            return True
        else:
            print("❌ No data fetched")
            return False
            
    except Exception as e:
        print(f"❌ Data fetching failed: {str(e)}")
        return False

def test_trend_analysis():
    """Test trend analysis functionality"""
    print("\nTesting trend analysis...")
    
    try:
        from data_fetcher import StockDataFetcher
        from trend_analysis import TrendAnalyzer
        
        fetcher = StockDataFetcher()
        data = fetcher.fetch_stock_data('AAPL', period='1mo')
        
        if data is not None:
            analyzer = TrendAnalyzer(data)
            analysis = analyzer.analyze_trends('AAPL')
            
            print(f"✅ Trend analysis completed")
            print(f"   Current price: ${analysis['current_price']:.2f}")
            print(f"   1-day change: {analysis['price_change_1d']:+.2f}%")
            return True
        else:
            print("❌ No data for trend analysis")
            return False
            
    except Exception as e:
        print(f"❌ Trend analysis failed: {str(e)}")
        return False

def main():
    """Run all tests"""
    print("Stock Market Analysis - Setup Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_custom_modules,
        test_data_fetching,
        test_trend_analysis
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test failed with exception: {str(e)}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The setup is working correctly.")
        print("\nYou can now run:")
        print("  python main.py --symbol AAPL")
        print("  python main.py --dashboard")
    else:
        print("❌ Some tests failed. Please check the error messages above.")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")
        sys.exit(1)

if __name__ == "__main__":
    main()
