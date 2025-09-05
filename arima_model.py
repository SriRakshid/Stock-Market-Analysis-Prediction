"""
ARIMA Model for Stock Price Prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings
warnings.filterwarnings('ignore')

class ARIMAPredictor:
    def __init__(self, data):
        self.data = data.copy()
        self.model = None
        self.fitted_model = None
        self.predictions = None
        self.confidence_intervals = None
        self.symbol = None
        
    def prepare_data(self, symbol=None, target_column='Close'):
        """
        Prepare data for ARIMA modeling
        
        Args:
            symbol (str): Stock symbol
            target_column (str): Column to predict
        """
        self.symbol = symbol or "Stock"
        
        # Use only the target column and ensure it's numeric
        self.data = self.data[target_column].dropna()
        
        # Check for stationarity
        self._check_stationarity()
        
        # Make data stationary if needed
        self._make_stationary()
        
        print(f"Data prepared for ARIMA modeling. Shape: {self.data.shape}")
        
    def _check_stationarity(self):
        """Check if the time series is stationary using Augmented Dickey-Fuller test"""
        result = adfuller(self.data)
        
        print("Augmented Dickey-Fuller Test Results:")
        print(f"ADF Statistic: {result[0]:.6f}")
        print(f"p-value: {result[1]:.6f}")
        print(f"Critical Values:")
        for key, value in result[4].items():
            print(f"\t{key}: {value:.3f}")
        
        if result[1] <= 0.05:
            print("Series is stationary (p-value <= 0.05)")
            self.is_stationary = True
        else:
            print("Series is not stationary (p-value > 0.05)")
            self.is_stationary = False
    
    def _make_stationary(self):
        """Make the time series stationary using differencing"""
        if not self.is_stationary:
            # Try first difference
            self.data_diff = self.data.diff().dropna()
            
            # Check stationarity again
            result = adfuller(self.data_diff)
            if result[1] <= 0.05:
                print("Series is stationary after first differencing")
                self.data = self.data_diff
                self.differencing_order = 1
            else:
                # Try second difference
                self.data_diff2 = self.data_diff.diff().dropna()
                result2 = adfuller(self.data_diff2)
                if result2[1] <= 0.05:
                    print("Series is stationary after second differencing")
                    self.data = self.data_diff2
                    self.differencing_order = 2
                else:
                    print("Warning: Series may not be fully stationary")
                    self.differencing_order = 2
        else:
            self.differencing_order = 0
    
    def find_optimal_parameters(self, max_p=5, max_q=5):
        """
        Find optimal ARIMA parameters using AIC
        
        Args:
            max_p (int): Maximum AR order
            max_q (int): Maximum MA order
            
        Returns:
            tuple: (p, d, q) parameters
        """
        best_aic = float('inf')
        best_params = None
        
        print("Searching for optimal ARIMA parameters...")
        
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                try:
                    model = ARIMA(self.data, order=(p, self.differencing_order, q))
                    fitted_model = model.fit()
                    
                    if fitted_model.aic < best_aic:
                        best_aic = fitted_model.aic
                        best_params = (p, self.differencing_order, q)
                        
                except:
                    continue
        
        print(f"Best parameters: ARIMA{best_params} with AIC: {best_aic:.2f}")
        return best_params
    
    def fit_model(self, order=None):
        """
        Fit ARIMA model
        
        Args:
            order (tuple): (p, d, q) parameters. If None, will find optimal parameters
        """
        if order is None:
            order = self.find_optimal_parameters()
        
        try:
            self.model = ARIMA(self.data, order=order)
            self.fitted_model = self.model.fit()
            
            print(f"ARIMA{order} model fitted successfully")
            print(f"AIC: {self.fitted_model.aic:.2f}")
            print(f"BIC: {self.fitted_model.bic:.2f}")
            
            # Print model summary
            print("\nModel Summary:")
            print(self.fitted_model.summary())
            
        except Exception as e:
            print(f"Error fitting ARIMA model: {str(e)}")
            return False
        
        return True
    
    def predict(self, steps=30, confidence_level=0.95):
        """
        Make predictions using the fitted ARIMA model
        
        Args:
            steps (int): Number of steps to predict
            confidence_level (float): Confidence level for prediction intervals
            
        Returns:
            tuple: (predictions, confidence_intervals)
        """
        if self.fitted_model is None:
            print("Model not fitted. Please fit the model first.")
            return None, None
        
        try:
            # Make predictions
            forecast = self.fitted_model.forecast(steps=steps)
            
            # Get confidence intervals
            conf_int = self.fitted_model.get_forecast(steps=steps).conf_int(alpha=1-confidence_level)
            
            self.predictions = forecast
            self.confidence_intervals = conf_int
            
            print(f"Predictions generated for {steps} steps ahead")
            
            return forecast, conf_int
            
        except Exception as e:
            print(f"Error making predictions: {str(e)}")
            return None, None
    
    def plot_predictions(self, save_plot=True):
        """Plot the original data and predictions"""
        if self.predictions is None:
            print("No predictions available. Please run predict() first.")
            return None
        
        # Create date range for predictions
        last_date = self.data.index[-1]
        prediction_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), 
                                       periods=len(self.predictions), 
                                       freq='D')
        
        fig = go.Figure()
        
        # Plot historical data
        fig.add_trace(go.Scatter(
            x=self.data.index,
            y=self.data.values,
            mode='lines',
            name='Historical Data',
            line=dict(color='blue', width=2)
        ))
        
        # Plot predictions
        fig.add_trace(go.Scatter(
            x=prediction_dates,
            y=self.predictions,
            mode='lines',
            name='ARIMA Predictions',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        # Plot confidence intervals
        if self.confidence_intervals is not None:
            fig.add_trace(go.Scatter(
                x=prediction_dates,
                y=self.confidence_intervals.iloc[:, 1],
                mode='lines',
                line=dict(width=0),
                showlegend=False
            ))
            
            fig.add_trace(go.Scatter(
                x=prediction_dates,
                y=self.confidence_intervals.iloc[:, 0],
                mode='lines',
                line=dict(width=0),
                fill='tonexty',
                fillcolor='rgba(255,0,0,0.2)',
                name='Confidence Interval',
                showlegend=True
            ))
        
        fig.update_layout(
            title=f'{self.symbol} - ARIMA Predictions',
            xaxis_title='Date',
            yaxis_title='Price',
            template='plotly_white',
            height=600
        )
        
        if save_plot:
            fig.write_html(f'{self.symbol}_arima_predictions.html')
            print(f"ARIMA predictions plot saved as {self.symbol}_arima_predictions.html")
        
        return fig
    
    def plot_diagnostics(self, save_plot=True):
        """Plot ARIMA model diagnostics"""
        if self.fitted_model is None:
            print("Model not fitted. Please fit the model first.")
            return None
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Residuals',
                'Q-Q Plot',
                'ACF of Residuals',
                'PACF of Residuals'
            ]
        )
        
        # Residuals
        residuals = self.fitted_model.resid
        fig.add_trace(
            go.Scatter(x=residuals.index, y=residuals.values, 
                      mode='lines', name='Residuals'),
            row=1, col=1
        )
        
        # Q-Q Plot (simplified)
        from scipy import stats
        qq_data = stats.probplot(residuals, dist="norm")
        fig.add_trace(
            go.Scatter(x=qq_data[0][0], y=qq_data[0][1], 
                      mode='markers', name='Q-Q Plot'),
            row=1, col=2
        )
        
        # ACF of residuals
        from statsmodels.tsa.stattools import acf
        acf_values = acf(residuals, nlags=20)
        fig.add_trace(
            go.Bar(x=list(range(len(acf_values))), y=acf_values, 
                  name='ACF'),
            row=2, col=1
        )
        
        # PACF of residuals
        from statsmodels.tsa.stattools import pacf
        pacf_values = pacf(residuals, nlags=20)
        fig.add_trace(
            go.Bar(x=list(range(len(pacf_values))), y=pacf_values, 
                  name='PACF'),
            row=2, col=2
        )
        
        fig.update_layout(
            title=f'{self.symbol} - ARIMA Model Diagnostics',
            height=800,
            template='plotly_white'
        )
        
        if save_plot:
            fig.write_html(f'{self.symbol}_arima_diagnostics.html')
            print(f"ARIMA diagnostics plot saved as {self.symbol}_arima_diagnostics.html")
        
        return fig
    
    def evaluate_model(self):
        """Evaluate the ARIMA model performance"""
        if self.fitted_model is None:
            print("Model not fitted. Please fit the model first.")
            return None
        
        # Get fitted values
        fitted_values = self.fitted_model.fittedvalues
        
        # Calculate metrics
        mse = np.mean((self.data - fitted_values) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(self.data - fitted_values))
        mape = np.mean(np.abs((self.data - fitted_values) / self.data)) * 100
        
        evaluation = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'AIC': self.fitted_model.aic,
            'BIC': self.fitted_model.bic
        }
        
        print("ARIMA Model Evaluation:")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"MAPE: {mape:.2f}%")
        print(f"AIC: {self.fitted_model.aic:.2f}")
        print(f"BIC: {self.fitted_model.bic:.2f}")
        
        return evaluation
    
    def generate_prediction_report(self, steps=30):
        """Generate a comprehensive prediction report"""
        if self.fitted_model is None:
            print("Model not fitted. Please fit the model first.")
            return None
        
        # Make predictions
        predictions, conf_int = self.predict(steps=steps)
        
        if predictions is None:
            return None
        
        # Get evaluation metrics
        evaluation = self.evaluate_model()
        
        # Generate report
        report = f"""
        ============================================
        ARIMA PREDICTION REPORT - {self.symbol}
        ============================================
        
        MODEL PARAMETERS:
        - Order: ARIMA{self.fitted_model.model.order}
        - AIC: {self.fitted_model.aic:.2f}
        - BIC: {self.fitted_model.bic:.2f}
        
        MODEL PERFORMANCE:
        - RMSE: {evaluation['RMSE']:.4f}
        - MAE: {evaluation['MAE']:.4f}
        - MAPE: {evaluation['MAPE']:.2f}%
        
        PREDICTIONS ({steps} days ahead):
        - Next Day: ${predictions.iloc[0]:.2f}
        - 1 Week: ${predictions.iloc[6]:.2f}
        - 2 Weeks: ${predictions.iloc[13]:.2f}
        - 1 Month: ${predictions.iloc[-1]:.2f}
        
        CONFIDENCE INTERVALS (95%):
        - Next Day: ${conf_int.iloc[0, 0]:.2f} - ${conf_int.iloc[0, 1]:.2f}
        - 1 Month: ${conf_int.iloc[-1, 0]:.2f} - ${conf_int.iloc[-1, 1]:.2f}
        """
        
        return report

def main():
    """Example usage"""
    from data_fetcher import StockDataFetcher
    
    # Fetch data
    fetcher = StockDataFetcher()
    data = fetcher.fetch_stock_data('AAPL', period='2y')
    
    if data is not None:
        # Create ARIMA predictor
        arima_predictor = ARIMAPredictor(data)
        
        # Prepare data
        arima_predictor.prepare_data('AAPL')
        
        # Fit model
        if arima_predictor.fit_model():
            # Make predictions
            arima_predictor.predict(steps=30)
            
            # Generate report
            report = arima_predictor.generate_prediction_report()
            print(report)
            
            # Create plots
            arima_predictor.plot_predictions()
            arima_predictor.plot_diagnostics()

if __name__ == "__main__":
    main()
