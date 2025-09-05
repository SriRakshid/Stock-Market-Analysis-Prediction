"""
Interactive Stock Market Analysis Dashboard
"""

import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from data_fetcher import StockDataFetcher
from trend_analysis import TrendAnalyzer
from arima_model import ARIMAPredictor
from lstm_model import LSTMPredictor
from random_forest_model import RandomForestPredictor

class StockMarketDashboard:
    def __init__(self):
        self.app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
        self.data = None
        self.symbol = None
        self.fetcher = StockDataFetcher()
        self.trend_analyzer = None
        self.arima_predictor = None
        self.lstm_predictor = None
        self.rf_predictor = None
        
        self.setup_layout()
        self.setup_callbacks()
    
    def setup_layout(self):
        """Setup the dashboard layout"""
        self.app.layout = dbc.Container([
            # Header
            dbc.Row([
                dbc.Col([
                    html.H1("Stock Market Analysis & Prediction Dashboard", 
                           className="text-center text-primary mb-4"),
                    html.P("Comprehensive stock analysis using ARIMA, LSTM, and Random Forest models",
                          className="text-center text-muted")
                ])
            ]),
            
            # Input Controls
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5("Stock Selection", className="card-title"),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Label("Stock Symbol:"),
                                    dbc.Input(
                                        id="symbol-input",
                                        type="text",
                                        placeholder="e.g., AAPL, GOOGL, MSFT",
                                        value="AAPL"
                                    )
                                ], width=6),
                                dbc.Col([
                                    dbc.Label("Time Period:"),
                                    dcc.Dropdown(
                                        id="period-dropdown",
                                        options=[
                                            {"label": "1 Year", "value": "1y"},
                                            {"label": "2 Years", "value": "2y"},
                                            {"label": "5 Years", "value": "5y"},
                                            {"label": "Max", "value": "max"}
                                        ],
                                        value="2y"
                                    )
                                ], width=6)
                            ]),
                            dbc.Row([
                                dbc.Col([
                                    dbc.Button(
                                        "Analyze Stock",
                                        id="analyze-button",
                                        color="primary",
                                        className="mt-3",
                                        n_clicks=0
                                    )
                                ], width=12)
                            ])
                        ])
                    ])
                ], width=12)
            ], className="mb-4"),
            
            # Loading indicator
            dcc.Loading(
                id="loading",
                type="default",
                children=html.Div(id="loading-output")
            ),
            
            # Main Content
            html.Div(id="main-content"),
            
            # Footer
            dbc.Row([
                dbc.Col([
                    html.Hr(),
                    html.P("Stock Market Analysis Dashboard - Built with Dash and Plotly",
                          className="text-center text-muted")
                ])
            ])
        ], fluid=True)
    
    def setup_callbacks(self):
        """Setup dashboard callbacks"""
        
        @self.app.callback(
            [Output("main-content", "children"),
             Output("loading-output", "children")],
            [Input("analyze-button", "n_clicks")],
            [dash.dependencies.State("symbol-input", "value"),
             dash.dependencies.State("period-dropdown", "value")]
        )
        def update_dashboard(n_clicks, symbol, period):
            if n_clicks == 0:
                return self.get_welcome_content(), ""
            
            if not symbol:
                return self.get_error_content("Please enter a stock symbol"), ""
            
            try:
                # Fetch data
                self.data = self.fetcher.fetch_stock_data(symbol.upper(), period=period)
                if self.data is None or self.data.empty:
                    return self.get_error_content(f"No data found for symbol: {symbol}"), ""
                
                self.symbol = symbol.upper()
                
                # Perform analysis
                content = self.perform_analysis()
                return content, ""
                
            except Exception as e:
                return self.get_error_content(f"Error analyzing stock: {str(e)}"), ""
    
    def get_welcome_content(self):
        """Get welcome content"""
        return dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H4("Welcome to Stock Market Analysis Dashboard", className="card-title"),
                        html.P("""
                        This dashboard provides comprehensive stock market analysis including:
                        """, className="card-text"),
                        html.Ul([
                            html.Li("Real-time stock data from Yahoo Finance"),
                            html.Li("Technical analysis with moving averages, RSI, MACD, and Bollinger Bands"),
                            html.Li("ARIMA time series forecasting"),
                            html.Li("LSTM neural network predictions"),
                            html.Li("Random Forest machine learning model"),
                            html.Li("Interactive visualizations and trend analysis")
                        ]),
                        html.P("Enter a stock symbol above and click 'Analyze Stock' to get started!",
                              className="text-muted mt-3")
                    ])
                ])
            ], width=12)
        ])
    
    def get_error_content(self, error_message):
        """Get error content"""
        return dbc.Row([
            dbc.Col([
                dbc.Alert(error_message, color="danger")
            ], width=12)
        ])
    
    def perform_analysis(self):
        """Perform comprehensive stock analysis"""
        try:
            # Initialize analyzers
            self.trend_analyzer = TrendAnalyzer(self.data)
            self.arima_predictor = ARIMAPredictor(self.data)
            self.lstm_predictor = LSTMPredictor(self.data)
            self.rf_predictor = RandomForestPredictor(self.data)
            
            # Perform trend analysis
            trend_analysis = self.trend_analyzer.analyze_trends(self.symbol)
            
            # Prepare models (this might take some time)
            self.arima_predictor.prepare_data(self.symbol)
            self.lstm_predictor.prepare_data(self.symbol, sequence_length=60)
            self.rf_predictor.prepare_data(self.symbol, prediction_horizon=1)
            
            # Create dashboard content
            content = [
                # Company Info
                self.get_company_info_section(),
                
                # Current Status
                self.get_current_status_section(trend_analysis),
                
                # Price Chart
                self.get_price_chart_section(),
                
                # Technical Analysis
                self.get_technical_analysis_section(),
                
                # Model Predictions
                self.get_predictions_section(),
                
                # Model Comparison
                self.get_model_comparison_section()
            ]
            
            return content
            
        except Exception as e:
            return self.get_error_content(f"Error during analysis: {str(e)}")
    
    def get_company_info_section(self):
        """Get company information section"""
        company_info = self.fetcher.get_company_info()
        
        if company_info:
            return dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(f"{company_info['name']} ({self.symbol})", className="card-title"),
                            dbc.Row([
                                dbc.Col([
                                    html.P(f"<strong>Sector:</strong> {company_info['sector']}"),
                                    html.P(f"<strong>Industry:</strong> {company_info['industry']}")
                                ], width=6),
                                dbc.Col([
                                    html.P(f"<strong>Market Cap:</strong> ${company_info['market_cap']:,}" if company_info['market_cap'] != 'N/A' else "Market Cap: N/A"),
                                    html.P(f"<strong>P/E Ratio:</strong> {company_info['pe_ratio']}" if company_info['pe_ratio'] != 'N/A' else "P/E Ratio: N/A")
                                ], width=6)
                            ])
                        ])
                    ])
                ], width=12)
            ], className="mb-4")
        else:
            return dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H4(f"{self.symbol} Stock Analysis", className="card-title")
                        ])
                    ])
                ], width=12)
            ], className="mb-4")
    
    def get_current_status_section(self, trend_analysis):
        """Get current status section"""
        return dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Current Status", className="card-title"),
                        dbc.Row([
                            dbc.Col([
                                html.H3(f"${trend_analysis['current_price']:.2f}", className="text-primary"),
                                html.P(f"1 Day: {trend_analysis['price_change_1d']:+.2f}%", 
                                      className="text-success" if trend_analysis['price_change_1d'] > 0 else "text-danger")
                            ], width=3),
                            dbc.Col([
                                html.P(f"5 Days: {trend_analysis['price_change_5d']:+.2f}%", 
                                      className="text-success" if trend_analysis['price_change_5d'] > 0 else "text-danger"),
                                html.P(f"20 Days: {trend_analysis['price_change_20d']:+.2f}%", 
                                      className="text-success" if trend_analysis['price_change_20d'] > 0 else "text-danger")
                            ], width=3),
                            dbc.Col([
                                html.P(f"Volatility: {trend_analysis['volatility']:.2f}%"),
                                html.P(f"Volume: {trend_analysis['volume_trend']}")
                            ], width=3),
                            dbc.Col([
                                html.P(f"RSI: {trend_analysis['rsi_signals']}"),
                                html.P(f"MACD: {trend_analysis['macd_signals'][0] if trend_analysis['macd_signals'] else 'N/A'}")
                            ], width=3)
                        ])
                    ])
                ])
            ], width=12)
        ], className="mb-4")
    
    def get_price_chart_section(self):
        """Get price chart section"""
        fig = go.Figure()
        
        # Add candlestick chart
        fig.add_trace(go.Candlestick(
            x=self.data.index,
            open=self.data['Open'],
            high=self.data['High'],
            low=self.data['Low'],
            close=self.data['Close'],
            name="Price"
        ))
        
        # Add moving averages
        if 'MA_20' in self.data.columns:
            fig.add_trace(go.Scatter(
                x=self.data.index,
                y=self.data['MA_20'],
                mode='lines',
                name='MA 20',
                line=dict(color='orange', width=1)
            ))
        
        if 'MA_50' in self.data.columns:
            fig.add_trace(go.Scatter(
                x=self.data.index,
                y=self.data['MA_50'],
                mode='lines',
                name='MA 50',
                line=dict(color='blue', width=1)
            ))
        
        fig.update_layout(
            title=f"{self.symbol} - Price Chart with Moving Averages",
            xaxis_title="Date",
            yaxis_title="Price ($)",
            template="plotly_white",
            height=500
        )
        
        return dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Graph(figure=fig)
                    ])
                ])
            ], width=12)
        ], className="mb-4")
    
    def get_technical_analysis_section(self):
        """Get technical analysis section"""
        # Create subplots for technical indicators
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=['MACD', 'RSI', 'Volume'],
            vertical_spacing=0.08,
            row_heights=[0.4, 0.3, 0.3]
        )
        
        # MACD
        if 'MACD' in self.data.columns:
            fig.add_trace(go.Scatter(
                x=self.data.index,
                y=self.data['MACD'],
                mode='lines',
                name='MACD',
                line=dict(color='blue')
            ), row=1, col=1)
            
            fig.add_trace(go.Scatter(
                x=self.data.index,
                y=self.data['MACD_Signal'],
                mode='lines',
                name='Signal',
                line=dict(color='red')
            ), row=1, col=1)
        
        # RSI
        if 'RSI' in self.data.columns:
            fig.add_trace(go.Scatter(
                x=self.data.index,
                y=self.data['RSI'],
                mode='lines',
                name='RSI',
                line=dict(color='purple')
            ), row=2, col=1)
            
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
        
        # Volume
        fig.add_trace(go.Bar(
            x=self.data.index,
            y=self.data['Volume'],
            name='Volume',
            marker_color='lightblue'
        ), row=3, col=1)
        
        fig.update_layout(
            title=f"{self.symbol} - Technical Indicators",
            height=800,
            template="plotly_white",
            showlegend=True
        )
        
        return dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dcc.Graph(figure=fig)
                    ])
                ])
            ], width=12)
        ], className="mb-4")
    
    def get_predictions_section(self):
        """Get predictions section"""
        return dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Model Predictions", className="card-title"),
                        html.P("Note: Model training and predictions may take a few minutes. This is a simplified view.",
                              className="text-muted"),
                        dbc.Row([
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardBody([
                                        html.H6("ARIMA Model", className="card-title"),
                                        html.P("Time series forecasting using ARIMA"),
                                        dbc.Button("Train & Predict", color="primary", size="sm")
                                    ])
                                ])
                            ], width=4),
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardBody([
                                        html.H6("LSTM Model", className="card-title"),
                                        html.P("Neural network deep learning model"),
                                        dbc.Button("Train & Predict", color="success", size="sm")
                                    ])
                                ])
                            ], width=4),
                            dbc.Col([
                                dbc.Card([
                                    dbc.CardBody([
                                        html.H6("Random Forest", className="card-title"),
                                        html.P("Ensemble machine learning model"),
                                        dbc.Button("Train & Predict", color="info", size="sm")
                                    ])
                                ])
                            ], width=4)
                        ])
                    ])
                ])
            ], width=12)
        ], className="mb-4")
    
    def get_model_comparison_section(self):
        """Get model comparison section"""
        return dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H5("Model Performance Comparison", className="card-title"),
                        html.P("Compare the performance of different prediction models",
                              className="text-muted"),
                        dbc.Table([
                            html.Thead([
                                html.Tr([
                                    html.Th("Model"),
                                    html.Th("RMSE"),
                                    html.Th("MAE"),
                                    html.Th("MAPE"),
                                    html.Th("R²")
                                ])
                            ]),
                            html.Tbody([
                                html.Tr([
                                    html.Td("ARIMA"),
                                    html.Td("N/A"),
                                    html.Td("N/A"),
                                    html.Td("N/A"),
                                    html.Td("N/A")
                                ]),
                                html.Tr([
                                    html.Td("LSTM"),
                                    html.Td("N/A"),
                                    html.Td("N/A"),
                                    html.Td("N/A"),
                                    html.Td("N/A")
                                ]),
                                html.Tr([
                                    html.Td("Random Forest"),
                                    html.Td("N/A"),
                                    html.Td("N/A"),
                                    html.Td("N/A"),
                                    html.Td("N/A")
                                ])
                            ])
                        ], bordered=True, hover=True, responsive=True)
                    ])
                ])
            ], width=12)
        ], className="mb-4")
    
    def run(self, debug=True, port=8050):
        """Run the dashboard"""
        print(f"Starting dashboard on http://localhost:{port}")
        self.app.run_server(debug=debug, port=port)

def main():
    """Main function to run the dashboard"""
    dashboard = StockMarketDashboard()
    dashboard.run()

if __name__ == "__main__":
    main()
