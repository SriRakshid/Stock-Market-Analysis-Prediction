"""
Random Forest Model for Stock Price Prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression
import joblib
import warnings
warnings.filterwarnings('ignore')

class RandomForestPredictor:
    def __init__(self, data):
        self.data = data.copy()
        self.model = None
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.predictions = None
        self.feature_importance = None
        self.symbol = None
        
    def prepare_data(self, symbol=None, target_column='Close', test_size=0.2, 
                    prediction_horizon=1, feature_lags=[1, 2, 3, 5, 10, 20]):
        """
        Prepare data for Random Forest modeling
        
        Args:
            symbol (str): Stock symbol
            target_column (str): Column to predict
            test_size (float): Proportion of data for testing
            prediction_horizon (int): Days ahead to predict
            feature_lags (list): List of lag periods for features
        """
        self.symbol = symbol or "Stock"
        self.prediction_horizon = prediction_horizon
        
        # Create features
        self._create_features(feature_lags)
        
        # Create target variable (future price)
        self.data[f'Target_{prediction_horizon}d'] = self.data[target_column].shift(-prediction_horizon)
        
        # Remove rows with NaN values
        self.data = self.data.dropna()
        
        # Separate features and target
        feature_columns = [col for col in self.data.columns if col.startswith(('Close', 'Volume', 'MA_', 'EMA_', 'RSI', 'MACD', 'BB_', 'Price_Change', 'Volatility'))]
        self.X = self.data[feature_columns]
        self.y = self.data[f'Target_{prediction_horizon}d']
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=42, shuffle=False
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Data prepared for Random Forest modeling.")
        print(f"Features: {len(feature_columns)}")
        print(f"Training samples: {len(self.X_train)}")
        print(f"Test samples: {len(self.X_test)}")
        
    def _create_features(self, feature_lags):
        """Create additional features for the model"""
        # Price-based features
        for lag in feature_lags:
            self.data[f'Close_lag_{lag}'] = self.data['Close'].shift(lag)
            self.data[f'Volume_lag_{lag}'] = self.data['Volume'].shift(lag)
        
        # Technical indicator lags
        if 'RSI' in self.data.columns:
            for lag in [1, 2, 3, 5]:
                self.data[f'RSI_lag_{lag}'] = self.data['RSI'].shift(lag)
        
        if 'MACD' in self.data.columns:
            for lag in [1, 2, 3, 5]:
                self.data[f'MACD_lag_{lag}'] = self.data['MACD'].shift(lag)
        
        # Price ratios
        if 'MA_20' in self.data.columns:
            self.data['Price_to_MA20'] = self.data['Close'] / self.data['MA_20']
        if 'MA_50' in self.data.columns:
            self.data['Price_to_MA50'] = self.data['Close'] / self.data['MA_50']
        
        # Volatility features
        self.data['Volatility_5d'] = self.data['Close'].rolling(5).std()
        self.data['Volatility_20d'] = self.data['Close'].rolling(20).std()
        
        # Volume features
        self.data['Volume_ratio'] = self.data['Volume'] / self.data['Volume'].rolling(20).mean()
        
        # Price momentum
        self.data['Momentum_5d'] = self.data['Close'] / self.data['Close'].shift(5) - 1
        self.data['Momentum_10d'] = self.data['Close'] / self.data['Close'].shift(10) - 1
        
        # Bollinger Band position
        if 'BB_Upper' in self.data.columns and 'BB_Lower' in self.data.columns:
            self.data['BB_Position'] = (self.data['Close'] - self.data['BB_Lower']) / (self.data['BB_Upper'] - self.data['BB_Lower'])
        
        # Day of week and month (for seasonality)
        self.data['DayOfWeek'] = self.data.index.dayofweek
        self.data['Month'] = self.data.index.month
        
    def select_features(self, k=20):
        """Select the most important features"""
        self.feature_selector = SelectKBest(score_func=f_regression, k=k)
        self.X_train_selected = self.feature_selector.fit_transform(self.X_train_scaled, self.y_train)
        self.X_test_selected = self.feature_selector.transform(self.X_test_scaled)
        
        # Get selected feature names
        selected_features = self.feature_selector.get_support(indices=True)
        self.selected_feature_names = [self.X.columns[i] for i in selected_features]
        
        print(f"Selected {len(self.selected_feature_names)} most important features")
        
    def build_model(self, n_estimators=100, max_depth=None, min_samples_split=2, 
                   min_samples_leaf=1, random_state=42):
        """
        Build Random Forest model
        
        Args:
            n_estimators (int): Number of trees
            max_depth (int): Maximum depth of trees
            min_samples_split (int): Minimum samples to split
            min_samples_leaf (int): Minimum samples per leaf
            random_state (int): Random state for reproducibility
        """
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1
        )
        
        print("Random Forest model built successfully")
        
    def optimize_hyperparameters(self, cv=5):
        """Optimize hyperparameters using GridSearchCV"""
        if self.model is None:
            print("Model not built. Please build the model first.")
            return False
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        print("Optimizing hyperparameters...")
        
        # Use selected features if available
        X_train_data = self.X_train_selected if hasattr(self, 'X_train_selected') else self.X_train_scaled
        X_test_data = self.X_test_selected if hasattr(self, 'X_test_selected') else self.X_test_scaled
        
        # Grid search
        grid_search = GridSearchCV(
            self.model, param_grid, cv=cv, scoring='neg_mean_squared_error',
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train_data, self.y_train)
        
        # Update model with best parameters
        self.model = grid_search.best_estimator_
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {-grid_search.best_score_:.4f}")
        
        return True
    
    def train_model(self, use_feature_selection=True, k=20):
        """
        Train the Random Forest model
        
        Args:
            use_feature_selection (bool): Whether to use feature selection
            k (int): Number of features to select
        """
        if self.model is None:
            print("Model not built. Please build the model first.")
            return False
        
        # Feature selection
        if use_feature_selection:
            self.select_features(k=k)
            X_train_data = self.X_train_selected
            X_test_data = self.X_test_selected
        else:
            X_train_data = self.X_train_scaled
            X_test_data = self.X_test_scaled
        
        # Train model
        self.model.fit(X_train_data, self.y_train)
        
        # Get feature importance
        if use_feature_selection:
            self.feature_importance = pd.DataFrame({
                'feature': self.selected_feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
        else:
            self.feature_importance = pd.DataFrame({
                'feature': self.X.columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
        
        print("Model training completed")
        return True
    
    def predict(self, steps=30):
        """
        Make predictions using the trained Random Forest model
        
        Args:
            steps (int): Number of steps to predict ahead
            
        Returns:
            numpy.array: Predictions
        """
        if self.model is None:
            print("Model not trained. Please train the model first.")
            return None
        
        # Use the last available data point to predict future values
        last_features = self.X.iloc[-1:].copy()
        predictions = []
        
        for step in range(steps):
            # Scale features
            last_features_scaled = self.scaler.transform(last_features)
            
            # Select features if feature selection was used
            if hasattr(self, 'feature_selector'):
                last_features_selected = self.feature_selector.transform(last_features_scaled)
            else:
                last_features_selected = last_features_scaled
            
            # Make prediction
            pred = self.model.predict(last_features_selected)[0]
            predictions.append(pred)
            
            # Update features for next prediction (simplified approach)
            # In practice, you might want to update more features based on the prediction
            last_features['Close'] = pred
            # Update other features based on the prediction
            for col in last_features.columns:
                if col.startswith('Close_lag_'):
                    lag = int(col.split('_')[-1])
                    if lag == 1:
                        last_features[col] = last_features['Close'].iloc[0]
                    else:
                        last_features[col] = last_features[f'Close_lag_{lag-1}'].iloc[0]
        
        self.predictions = np.array(predictions)
        
        print(f"Predictions generated for {steps} steps ahead")
        return self.predictions
    
    def evaluate_model(self):
        """Evaluate the Random Forest model performance"""
        if self.model is None:
            print("Model not trained. Please train the model first.")
            return None
        
        # Use appropriate test data
        if hasattr(self, 'X_test_selected'):
            X_test_data = self.X_test_selected
        else:
            X_test_data = self.X_test_scaled
        
        # Make predictions on test set
        y_pred = self.model.predict(X_test_data)
        
        # Calculate metrics
        mse = mean_squared_error(self.y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(self.y_test, y_pred)
        mape = np.mean(np.abs((self.y_test - y_pred) / self.y_test)) * 100
        r2 = r2_score(self.y_test, y_pred)
        
        evaluation = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'R2': r2
        }
        
        print("Random Forest Model Evaluation:")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"MAPE: {mape:.2f}%")
        print(f"R²: {r2:.4f}")
        
        return evaluation
    
    def plot_feature_importance(self, top_n=15, save_plot=True):
        """Plot feature importance"""
        if self.feature_importance is None:
            print("No feature importance data available.")
            return None
        
        # Get top N features
        top_features = self.feature_importance.head(top_n)
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=top_features['importance'],
            y=top_features['feature'],
            orientation='h',
            marker_color='lightblue'
        ))
        
        fig.update_layout(
            title=f'{self.symbol} - Random Forest Feature Importance (Top {top_n})',
            xaxis_title='Importance',
            yaxis_title='Features',
            template='plotly_white',
            height=600
        )
        
        if save_plot:
            fig.write_html(f'{self.symbol}_rf_feature_importance.html')
            print(f"Feature importance plot saved as {self.symbol}_rf_feature_importance.html")
        
        return fig
    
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
            y=self.data['Close'],
            mode='lines',
            name='Historical Data',
            line=dict(color='blue', width=2)
        ))
        
        # Plot predictions
        fig.add_trace(go.Scatter(
            x=prediction_dates,
            y=self.predictions,
            mode='lines',
            name='Random Forest Predictions',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f'{self.symbol} - Random Forest Predictions',
            xaxis_title='Date',
            yaxis_title='Price',
            template='plotly_white',
            height=600
        )
        
        if save_plot:
            fig.write_html(f'{self.symbol}_rf_predictions.html')
            print(f"Random Forest predictions plot saved as {self.symbol}_rf_predictions.html")
        
        return fig
    
    def plot_test_predictions(self, save_plot=True):
        """Plot test set predictions vs actual values"""
        if self.model is None:
            print("Model not trained. Please train the model first.")
            return None
        
        # Use appropriate test data
        if hasattr(self, 'X_test_selected'):
            X_test_data = self.X_test_selected
        else:
            X_test_data = self.X_test_scaled
        
        # Make predictions on test set
        y_pred = self.model.predict(X_test_data)
        
        # Create date range for test set
        test_dates = self.y_test.index
        
        fig = go.Figure()
        
        # Plot actual values
        fig.add_trace(go.Scatter(
            x=test_dates,
            y=self.y_test,
            mode='lines',
            name='Actual',
            line=dict(color='blue', width=2)
        ))
        
        # Plot predictions
        fig.add_trace(go.Scatter(
            x=test_dates,
            y=y_pred,
            mode='lines',
            name='Random Forest Predictions',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f'{self.symbol} - Random Forest Test Set Predictions',
            xaxis_title='Date',
            yaxis_title='Price',
            template='plotly_white',
            height=600
        )
        
        if save_plot:
            fig.write_html(f'{self.symbol}_rf_test_predictions.html')
            print(f"Test predictions plot saved as {self.symbol}_rf_test_predictions.html")
        
        return fig
    
    def cross_validate(self, cv=5):
        """Perform cross-validation"""
        if self.model is None:
            print("Model not built. Please build the model first.")
            return None
        
        # Use appropriate training data
        if hasattr(self, 'X_train_selected'):
            X_train_data = self.X_train_selected
        else:
            X_train_data = self.X_train_scaled
        
        # Perform cross-validation
        cv_scores = cross_val_score(self.model, X_train_data, self.y_train, 
                                  cv=cv, scoring='neg_mean_squared_error')
        
        cv_rmse = np.sqrt(-cv_scores)
        
        print(f"Cross-Validation Results ({cv}-fold):")
        print(f"RMSE: {cv_rmse.mean():.4f} (+/- {cv_rmse.std() * 2:.4f})")
        
        return cv_rmse
    
    def generate_prediction_report(self, steps=30):
        """Generate a comprehensive prediction report"""
        if self.model is None:
            print("Model not trained. Please train the model first.")
            return None
        
        # Make predictions
        predictions = self.predict(steps=steps)
        
        if predictions is None:
            return None
        
        # Get evaluation metrics
        evaluation = self.evaluate_model()
        
        # Cross-validation
        cv_scores = self.cross_validate()
        
        # Generate report
        report = f"""
        ============================================
        RANDOM FOREST PREDICTION REPORT - {self.symbol}
        ============================================
        
        MODEL PARAMETERS:
        - Type: Random Forest Regressor
        - Trees: {self.model.n_estimators}
        - Max Depth: {self.model.max_depth}
        - Features Used: {len(self.feature_importance)}
        
        MODEL PERFORMANCE:
        - RMSE: {evaluation['RMSE']:.4f}
        - MAE: {evaluation['MAE']:.4f}
        - MAPE: {evaluation['MAPE']:.2f}%
        - R²: {evaluation['R2']:.4f}
        - CV RMSE: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})
        
        PREDICTIONS ({steps} days ahead):
        - Next Day: ${predictions[0]:.2f}
        - 1 Week: ${predictions[6]:.2f}
        - 2 Weeks: ${predictions[13]:.2f}
        - 1 Month: ${predictions[-1]:.2f}
        
        PREDICTION TREND:
        - Price Change: {((predictions[-1] - predictions[0]) / predictions[0] * 100):.2f}%
        
        TOP 5 IMPORTANT FEATURES:
        """
        
        for i, (_, row) in enumerate(self.feature_importance.head(5).iterrows()):
            report += f"{i+1}. {row['feature']}: {row['importance']:.4f}\n"
        
        return report
    
    def save_model(self, filepath=None):
        """Save the trained model"""
        if self.model is None:
            print("No model to save.")
            return False
        
        if filepath is None:
            filepath = f'{self.symbol}_random_forest_model.joblib'
        
        try:
            # Save model and scaler
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'feature_selector': self.feature_selector if hasattr(self, 'feature_selector') else None,
                'feature_importance': self.feature_importance
            }
            
            joblib.dump(model_data, filepath)
            print(f"Model saved to {filepath}")
            return True
        except Exception as e:
            print(f"Error saving model: {str(e)}")
            return False

def main():
    """Example usage"""
    from data_fetcher import StockDataFetcher
    
    # Fetch data
    fetcher = StockDataFetcher()
    data = fetcher.fetch_stock_data('AAPL', period='2y')
    
    if data is not None:
        # Create Random Forest predictor
        rf_predictor = RandomForestPredictor(data)
        
        # Prepare data
        rf_predictor.prepare_data('AAPL', prediction_horizon=1)
        
        # Build model
        rf_predictor.build_model(n_estimators=100, max_depth=20)
        
        # Train model
        if rf_predictor.train_model(use_feature_selection=True, k=20):
            # Make predictions
            rf_predictor.predict(steps=30)
            
            # Generate report
            report = rf_predictor.generate_prediction_report()
            print(report)
            
            # Create plots
            rf_predictor.plot_feature_importance()
            rf_predictor.plot_predictions()
            rf_predictor.plot_test_predictions()
            
            # Save model
            rf_predictor.save_model()

if __name__ == "__main__":
    main()
