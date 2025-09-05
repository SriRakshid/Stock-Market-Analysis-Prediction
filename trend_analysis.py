"""
Stock Market Trend Analysis and Moving Averages
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class TrendAnalyzer:
    def __init__(self, data):
        self.data = data.copy()
        self.symbol = None
        
    def analyze_trends(self, symbol=None):
        """
        Perform comprehensive trend analysis
        
        Args:
            symbol (str): Stock symbol for labeling
            
        Returns:
            dict: Analysis results
        """
        self.symbol = symbol or "Stock"
        
        # Calculate trend indicators
        trend_analysis = {
            'current_price': self.data['Close'].iloc[-1],
            'price_change_1d': self.data['Price_Change'].iloc[-1] * 100,
            'price_change_5d': self.data['Price_Change_5d'].iloc[-1] * 100,
            'price_change_20d': self.data['Price_Change_20d'].iloc[-1] * 100,
            'volatility': self.data['Volatility'].iloc[-1] * 100,
            'volume_trend': self._analyze_volume_trend(),
            'moving_average_signals': self._analyze_moving_averages(),
            'macd_signals': self._analyze_macd(),
            'rsi_signals': self._analyze_rsi(),
            'bollinger_signals': self._analyze_bollinger_bands(),
            'support_resistance': self._find_support_resistance()
        }
        
        return trend_analysis
    
    def _analyze_volume_trend(self):
        """Analyze volume trends"""
        recent_volume = self.data['Volume'].tail(5).mean()
        avg_volume = self.data['Volume_MA'].iloc[-1]
        
        volume_ratio = recent_volume / avg_volume if avg_volume > 0 else 1
        
        if volume_ratio > 1.5:
            return "High volume - Strong interest"
        elif volume_ratio > 1.2:
            return "Above average volume"
        elif volume_ratio < 0.8:
            return "Low volume - Weak interest"
        else:
            return "Normal volume"
    
    def _analyze_moving_averages(self):
        """Analyze moving average signals"""
        current_price = self.data['Close'].iloc[-1]
        signals = {}
        
        # Check MA positions
        ma_columns = ['MA_5', 'MA_10', 'MA_20', 'MA_50', 'MA_200']
        for ma in ma_columns:
            if ma in self.data.columns:
                ma_value = self.data[ma].iloc[-1]
                if not pd.isna(ma_value):
                    signals[ma] = "Bullish" if current_price > ma_value else "Bearish"
        
        # Check MA crossovers
        crossover_signals = []
        if 'MA_5' in self.data.columns and 'MA_20' in self.data.columns:
            if (self.data['MA_5'].iloc[-1] > self.data['MA_20'].iloc[-1] and 
                self.data['MA_5'].iloc[-2] <= self.data['MA_20'].iloc[-2]):
                crossover_signals.append("Golden Cross (MA5 > MA20)")
            elif (self.data['MA_5'].iloc[-1] < self.data['MA_20'].iloc[-1] and 
                  self.data['MA_5'].iloc[-2] >= self.data['MA_20'].iloc[-2]):
                crossover_signals.append("Death Cross (MA5 < MA20)")
        
        return {
            'ma_positions': signals,
            'crossover_signals': crossover_signals
        }
    
    def _analyze_macd(self):
        """Analyze MACD signals"""
        if 'MACD' not in self.data.columns or 'MACD_Signal' not in self.data.columns:
            return "MACD data not available"
        
        macd = self.data['MACD'].iloc[-1]
        signal = self.data['MACD_Signal'].iloc[-1]
        histogram = self.data['MACD_Histogram'].iloc[-1]
        
        signals = []
        
        if macd > signal:
            signals.append("MACD above signal line - Bullish")
        else:
            signals.append("MACD below signal line - Bearish")
        
        if histogram > 0:
            signals.append("MACD histogram positive - Momentum building")
        else:
            signals.append("MACD histogram negative - Momentum weakening")
        
        # Check for crossovers
        if (macd > signal and self.data['MACD'].iloc[-2] <= self.data['MACD_Signal'].iloc[-2]):
            signals.append("MACD bullish crossover")
        elif (macd < signal and self.data['MACD'].iloc[-2] >= self.data['MACD_Signal'].iloc[-2]):
            signals.append("MACD bearish crossover")
        
        return signals
    
    def _analyze_rsi(self):
        """Analyze RSI signals"""
        if 'RSI' not in self.data.columns:
            return "RSI data not available"
        
        rsi = self.data['RSI'].iloc[-1]
        
        if pd.isna(rsi):
            return "RSI not available"
        
        if rsi > 70:
            return f"RSI {rsi:.1f} - Overbought (Potential sell signal)"
        elif rsi < 30:
            return f"RSI {rsi:.1f} - Oversold (Potential buy signal)"
        elif rsi > 50:
            return f"RSI {rsi:.1f} - Bullish momentum"
        else:
            return f"RSI {rsi:.1f} - Bearish momentum"
    
    def _analyze_bollinger_bands(self):
        """Analyze Bollinger Bands signals"""
        if 'BB_Upper' not in self.data.columns or 'BB_Lower' not in self.data.columns:
            return "Bollinger Bands data not available"
        
        current_price = self.data['Close'].iloc[-1]
        bb_upper = self.data['BB_Upper'].iloc[-1]
        bb_lower = self.data['BB_Lower'].iloc[-1]
        bb_middle = self.data['BB_Middle'].iloc[-1]
        
        if pd.isna(bb_upper) or pd.isna(bb_lower):
            return "Bollinger Bands not available"
        
        signals = []
        
        if current_price > bb_upper:
            signals.append("Price above upper Bollinger Band - Overbought")
        elif current_price < bb_lower:
            signals.append("Price below lower Bollinger Band - Oversold")
        elif current_price > bb_middle:
            signals.append("Price above middle Bollinger Band - Bullish")
        else:
            signals.append("Price below middle Bollinger Band - Bearish")
        
        # Check for squeeze
        bb_width = (bb_upper - bb_lower) / bb_middle
        if bb_width < 0.1:  # 10% width threshold
            signals.append("Bollinger Band squeeze - Low volatility, potential breakout")
        
        return signals
    
    def _find_support_resistance(self):
        """Find support and resistance levels"""
        # Simple support/resistance using recent highs and lows
        recent_data = self.data.tail(50)  # Last 50 days
        
        # Find local maxima and minima
        highs = recent_data['High'].rolling(window=5, center=True).max() == recent_data['High']
        lows = recent_data['Low'].rolling(window=5, center=True).min() == recent_data['Low']
        
        resistance_levels = recent_data[highs]['High'].values
        support_levels = recent_data[lows]['Low'].values
        
        current_price = self.data['Close'].iloc[-1]
        
        # Find nearest support and resistance
        nearest_resistance = min([r for r in resistance_levels if r > current_price], default=None)
        nearest_support = max([s for s in support_levels if s < current_price], default=None)
        
        return {
            'nearest_resistance': nearest_resistance,
            'nearest_support': nearest_support,
            'resistance_levels': resistance_levels.tolist(),
            'support_levels': support_levels.tolist()
        }
    
    def plot_trend_analysis(self, save_plot=True):
        """Create comprehensive trend analysis plots"""
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=[
                f'{self.symbol} Price & Moving Averages',
                'MACD',
                'RSI',
                'Volume'
            ],
            vertical_spacing=0.08,
            row_heights=[0.4, 0.2, 0.2, 0.2]
        )
        
        # Price and Moving Averages
        fig.add_trace(
            go.Scatter(x=self.data.index, y=self.data['Close'], 
                      name='Close Price', line=dict(color='black', width=2)),
            row=1, col=1
        )
        
        ma_colors = {'MA_5': 'red', 'MA_10': 'orange', 'MA_20': 'blue', 'MA_50': 'green', 'MA_200': 'purple'}
        for ma, color in ma_colors.items():
            if ma in self.data.columns:
                fig.add_trace(
                    go.Scatter(x=self.data.index, y=self.data[ma], 
                              name=ma, line=dict(color=color, width=1)),
                    row=1, col=1
                )
        
        # Bollinger Bands
        if 'BB_Upper' in self.data.columns and 'BB_Lower' in self.data.columns:
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['BB_Upper'], 
                          name='BB Upper', line=dict(color='gray', dash='dash')),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['BB_Lower'], 
                          name='BB Lower', line=dict(color='gray', dash='dash')),
                row=1, col=1
            )
        
        # MACD
        if 'MACD' in self.data.columns:
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['MACD'], 
                          name='MACD', line=dict(color='blue')),
                row=2, col=1
            )
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['MACD_Signal'], 
                          name='MACD Signal', line=dict(color='red')),
                row=2, col=1
            )
            fig.add_trace(
                go.Bar(x=self.data.index, y=self.data['MACD_Histogram'], 
                      name='MACD Histogram', marker_color='gray'),
                row=2, col=1
            )
        
        # RSI
        if 'RSI' in self.data.columns:
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['RSI'], 
                          name='RSI', line=dict(color='purple')),
                row=3, col=1
            )
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
            fig.add_hline(y=50, line_dash="dot", line_color="gray", row=3, col=1)
        
        # Volume
        fig.add_trace(
            go.Bar(x=self.data.index, y=self.data['Volume'], 
                  name='Volume', marker_color='lightblue'),
            row=4, col=1
        )
        if 'Volume_MA' in self.data.columns:
            fig.add_trace(
                go.Scatter(x=self.data.index, y=self.data['Volume_MA'], 
                          name='Volume MA', line=dict(color='red')),
                row=4, col=1
            )
        
        fig.update_layout(
            title=f'{self.symbol} - Comprehensive Trend Analysis',
            height=1200,
            showlegend=True,
            template='plotly_white'
        )
        
        if save_plot:
            fig.write_html(f'{self.symbol}_trend_analysis.html')
            print(f"Trend analysis plot saved as {self.symbol}_trend_analysis.html")
        
        return fig
    
    def generate_trend_report(self, symbol=None):
        """Generate a comprehensive trend analysis report"""
        if symbol:
            self.symbol = symbol
        
        analysis = self.analyze_trends(symbol)
        
        report = f"""
        ============================================
        STOCK TREND ANALYSIS REPORT - {self.symbol}
        ============================================
        
        CURRENT PRICE: ${analysis['current_price']:.2f}
        
        PRICE CHANGES:
        - 1 Day: {analysis['price_change_1d']:.2f}%
        - 5 Days: {analysis['price_change_5d']:.2f}%
        - 20 Days: {analysis['price_change_20d']:.2f}%
        
        VOLATILITY: {analysis['volatility']:.2f}%
        VOLUME TREND: {analysis['volume_trend']}
        
        MOVING AVERAGE SIGNALS:
        """
        
        for ma, signal in analysis['moving_average_signals']['ma_positions'].items():
            report += f"- {ma}: {signal}\n"
        
        if analysis['moving_average_signals']['crossover_signals']:
            report += "\nCROSSOVER SIGNALS:\n"
            for signal in analysis['moving_average_signals']['crossover_signals']:
                report += f"- {signal}\n"
        
        report += f"\nMACD SIGNALS:\n"
        for signal in analysis['macd_signals']:
            report += f"- {signal}\n"
        
        report += f"\nRSI SIGNAL: {analysis['rsi_signals']}\n"
        
        report += f"\nBOLLINGER BANDS SIGNALS:\n"
        for signal in analysis['bollinger_signals']:
            report += f"- {signal}\n"
        
        support_resistance = analysis['support_resistance']
        if support_resistance['nearest_support']:
            report += f"\nNEAREST SUPPORT: ${support_resistance['nearest_support']:.2f}\n"
        if support_resistance['nearest_resistance']:
            report += f"NEAREST RESISTANCE: ${support_resistance['nearest_resistance']:.2f}\n"
        
        return report

def main():
    """Example usage"""
    from data_fetcher import StockDataFetcher
    
    # Fetch data
    fetcher = StockDataFetcher()
    data = fetcher.fetch_stock_data('AAPL', period='1y')
    
    if data is not None:
        # Analyze trends
        analyzer = TrendAnalyzer(data)
        report = analyzer.generate_trend_report('AAPL')
        print(report)
        
        # Create plots
        analyzer.plot_trend_analysis()

if __name__ == "__main__":
    main()
