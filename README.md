# Stock Market Analysis & Prediction

A comprehensive stock market analysis tool that fetches real-time data from Yahoo Finance and applies multiple machine learning models for price prediction and trend analysis.

## 🚀 Features

### Data Fetching
- **Yahoo Finance Integration**: Real-time stock data using `yfinance`
- **Technical Indicators**: Moving averages, RSI, MACD, Bollinger Bands
- **Multiple Timeframes**: 1 year, 2 years, 5 years, or maximum available data
- **Company Information**: Market cap, P/E ratio, sector, industry details

### Technical Analysis
- **Trend Analysis**: Price movements, volatility, volume trends
- **Moving Averages**: 5, 10, 20, 50, 200-day moving averages
- **Technical Indicators**: RSI, MACD, Bollinger Bands
- **Support & Resistance**: Automatic detection of key price levels
- **Volume Analysis**: Volume trends and patterns

### Machine Learning Models
- **ARIMA**: Time series forecasting with automatic parameter optimization
- **LSTM**: Deep learning neural network for sequence prediction
- **Random Forest**: Ensemble learning with feature importance analysis

### Interactive Dashboard
- **Real-time Visualization**: Interactive charts with Plotly
- **Model Comparison**: Side-by-side performance metrics
- **Technical Indicators**: Comprehensive technical analysis charts
- **Responsive Design**: Bootstrap-based modern UI

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup
1. **Clone or download the project**:
   ```bash
   cd C:\Users\srira\OneDrive\Desktop\stock-market-analysis
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python main.py --help
   ```

## 🎯 Quick Start

### Command Line Interface

#### Basic Analysis
```bash
# Analyze Apple stock with default settings
python main.py --symbol AAPL

# Analyze Google stock for 1 year
python main.py --symbol GOOGL --period 1y

# Quick analysis without ML models
python main.py --symbol MSFT --no-models
```

#### Interactive Dashboard
```bash
# Launch the web dashboard
python main.py --dashboard

# Custom port
python main.py --dashboard --port 8080
```

### Python API Usage

```python
from main import StockMarketAnalyzer

# Initialize analyzer
analyzer = StockMarketAnalyzer()

# Analyze a stock
analyzer.analyze_stock(
    symbol="AAPL",
    period="2y",
    run_models=True,
    save_results=True
)

# Run dashboard
analyzer.run_dashboard(port=8050)
```

## 📊 Output Files

The analysis generates several output files:

### Data Files
- `{SYMBOL}_stock_data.csv`: Complete historical data with technical indicators

### Visualization Files
- `{SYMBOL}_trend_analysis.html`: Comprehensive trend analysis charts
- `{SYMBOL}_arima_predictions.html`: ARIMA model predictions
- `{SYMBOL}_arima_diagnostics.html`: ARIMA model diagnostics
- `{SYMBOL}_lstm_predictions.html`: LSTM model predictions
- `{SYMBOL}_lstm_training_history.html`: LSTM training progress
- `{SYMBOL}_lstm_test_predictions.html`: LSTM test set performance
- `{SYMBOL}_rf_predictions.html`: Random Forest predictions
- `{SYMBOL}_rf_feature_importance.html`: Feature importance analysis
- `{SYMBOL}_rf_test_predictions.html`: Random Forest test performance

### Model Files
- `{SYMBOL}_lstm_model.h5`: Trained LSTM model
- `{SYMBOL}_random_forest_model.joblib`: Trained Random Forest model

## 🔧 Configuration

### Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--symbol`, `-s` | Stock symbol to analyze | AAPL |
| `--period`, `-p` | Data period (1y, 2y, 5y, max) | 2y |
| `--no-models` | Skip ML model training | False |
| `--no-save` | Don't save results to files | False |
| `--dashboard`, `-d` | Run interactive dashboard | False |
| `--port` | Dashboard port number | 8050 |

### Model Parameters

#### ARIMA Model
- Automatic parameter optimization using AIC
- Stationarity testing with Augmented Dickey-Fuller test
- Automatic differencing for non-stationary series

#### LSTM Model
- Sequence length: 60 days
- Architecture: 2 LSTM layers (50 units each)
- Dropout rate: 0.2
- Training epochs: 50 (with early stopping)

#### Random Forest Model
- Number of trees: 100
- Maximum depth: 20
- Feature selection: Top 20 most important features
- Cross-validation: 5-fold

## 📈 Technical Indicators

### Moving Averages
- **MA_5**: 5-day simple moving average
- **MA_10**: 10-day simple moving average
- **MA_20**: 20-day simple moving average
- **MA_50**: 50-day simple moving average
- **MA_200**: 200-day simple moving average
- **EMA_12**: 12-day exponential moving average
- **EMA_26**: 26-day exponential moving average

### Oscillators
- **RSI**: Relative Strength Index (14-period)
- **MACD**: Moving Average Convergence Divergence
- **MACD_Signal**: MACD signal line
- **MACD_Histogram**: MACD histogram

### Volatility
- **Bollinger Bands**: 20-period with 2 standard deviations
- **Volatility**: 20-day rolling standard deviation

### Volume
- **Volume_MA**: 20-day volume moving average
- **Volume_ratio**: Current volume vs. average volume

## 🎨 Dashboard Features

### Main Dashboard
- **Stock Selection**: Enter any stock symbol
- **Time Period**: Choose data range
- **Real-time Analysis**: Instant results

### Analysis Sections
1. **Company Information**: Basic company details
2. **Current Status**: Price changes and key metrics
3. **Price Chart**: Candlestick chart with moving averages
4. **Technical Analysis**: MACD, RSI, and volume charts
5. **Model Predictions**: ML model results
6. **Performance Comparison**: Model metrics comparison

## 🔍 Model Performance Metrics

### Evaluation Metrics
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error
- **R²**: Coefficient of Determination
- **AIC/BIC**: Information criteria (ARIMA)

### Cross-Validation
- **5-fold CV**: For Random Forest model
- **Train/Test Split**: 80/20 for LSTM model
- **Walk-forward validation**: For ARIMA model

## 🚨 Important Notes

### Data Limitations
- **Market Hours**: Data is only available during market hours
- **Delayed Data**: Some data may be delayed by 15-20 minutes
- **Holidays**: No data on market holidays

### Model Limitations
- **Past Performance**: Models are based on historical data
- **Market Volatility**: Extreme market conditions may affect accuracy
- **Overfitting**: Models may perform well on training data but poorly on new data

### Risk Disclaimer
⚠️ **This tool is for educational and research purposes only. It should not be used as the sole basis for investment decisions. Always consult with financial professionals before making investment choices.**

## 🛠️ Troubleshooting

### Common Issues

#### Installation Problems
```bash
# If you encounter dependency conflicts
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

#### Memory Issues
```bash
# For large datasets, reduce the period
python main.py --symbol AAPL --period 1y
```

#### Model Training Errors
```bash
# Skip ML models for faster analysis
python main.py --symbol AAPL --no-models
```

### Performance Tips
- Use `--no-models` for quick analysis
- Reduce data period for faster processing
- Close other applications to free up memory

## 📚 Dependencies

### Core Libraries
- **yfinance**: Yahoo Finance data fetching
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **matplotlib**: Basic plotting
- **seaborn**: Statistical visualization

### Machine Learning
- **scikit-learn**: Traditional ML algorithms
- **tensorflow**: Deep learning framework
- **statsmodels**: Statistical models (ARIMA)

### Visualization
- **plotly**: Interactive charts
- **dash**: Web dashboard framework
- **dash-bootstrap-components**: UI components

### Development
- **jupyter**: Interactive notebooks
- **notebook**: Jupyter notebook server

## 🤝 Contributing

### Development Setup
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

### Code Style
- Follow PEP 8 guidelines
- Add docstrings to functions
- Include type hints where possible
- Write comprehensive tests

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Yahoo Finance**: For providing free stock data
- **Plotly**: For interactive visualization capabilities
- **TensorFlow**: For deep learning framework
- **scikit-learn**: For machine learning algorithms

## 📞 Support

For questions, issues, or contributions:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the documentation

---

**Happy Trading! 📈**
