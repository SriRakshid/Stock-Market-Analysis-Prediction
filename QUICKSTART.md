# Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Your First Analysis
```bash
# Analyze Apple stock
python main.py --symbol AAPL

# Or launch the interactive dashboard
python main.py --dashboard
```

### Step 3: View Results
- Open the generated HTML files in your browser
- Check the CSV file for raw data
- Use the dashboard for interactive analysis

## 📊 Example Commands

### Basic Analysis
```bash
# Apple stock analysis
python main.py --symbol AAPL

# Google stock for 1 year
python main.py --symbol GOOGL --period 1y

# Microsoft stock without ML models (faster)
python main.py --symbol MSFT --no-models
```

### Interactive Dashboard
```bash
# Launch dashboard on default port (8050)
python main.py --dashboard

# Launch on custom port
python main.py --dashboard --port 8080
```

### Advanced Usage
```bash
# Analyze multiple stocks (run separately)
python main.py --symbol AAPL --period 2y
python main.py --symbol GOOGL --period 2y
python main.py --symbol MSFT --period 2y
```

## 🎯 What You'll Get

### Files Generated
- `AAPL_stock_data.csv` - Complete historical data
- `AAPL_trend_analysis.html` - Interactive trend charts
- `AAPL_arima_predictions.html` - ARIMA forecasts
- `AAPL_lstm_predictions.html` - LSTM predictions
- `AAPL_rf_predictions.html` - Random Forest forecasts

### Dashboard Features
- Real-time stock data
- Technical indicators
- Model predictions
- Performance comparison

## ⚡ Quick Tips

1. **First Run**: Use `--no-models` for faster initial analysis
2. **Dashboard**: Best for interactive exploration
3. **Multiple Stocks**: Run separate commands for each stock
4. **Data Period**: Use `1y` for faster processing, `max` for comprehensive analysis

## 🔧 Troubleshooting

### Common Issues
- **Import Error**: Make sure all dependencies are installed
- **Memory Error**: Use shorter time periods or `--no-models`
- **Slow Performance**: Close other applications

### Need Help?
- Check the full README.md for detailed documentation
- Review error messages for specific issues
- Try the dashboard for easier interaction

---

**Ready to analyze stocks? Run your first command now! 🚀**
