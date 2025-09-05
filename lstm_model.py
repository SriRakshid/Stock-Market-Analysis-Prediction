"""
LSTM Neural Network Model for Stock Price Prediction
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import warnings
warnings.filterwarnings('ignore')

class LSTMPredictor:
    def __init__(self, data):
        self.data = data.copy()
        self.scaler = MinMaxScaler()
        self.model = None
        self.history = None
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.predictions = None
        self.symbol = None
        
    def prepare_data(self, symbol=None, target_column='Close', sequence_length=60, 
                    test_size=0.2, features=None):
        """
        Prepare data for LSTM modeling
        
        Args:
            symbol (str): Stock symbol
            target_column (str): Column to predict
            sequence_length (int): Number of time steps to look back
            test_size (float): Proportion of data for testing
            features (list): List of feature columns to use
        """
        self.symbol = symbol or "Stock"
        self.sequence_length = sequence_length
        
        # Select features
        if features is None:
            # Use technical indicators as features
            feature_columns = [
                'Close', 'Volume', 'MA_5', 'MA_10', 'MA_20', 'MA_50',
                'RSI', 'MACD', 'MACD_Signal', 'BB_Upper', 'BB_Lower'
            ]
            # Only use available columns
            available_features = [col for col in feature_columns if col in self.data.columns]
            if not available_features:
                available_features = ['Close']
        else:
            available_features = [col for col in features if col in self.data.columns]
        
        # Prepare feature matrix
        self.feature_data = self.data[available_features].dropna()
        
        # Scale the data
        self.scaled_data = self.scaler.fit_transform(self.feature_data)
        
        # Create sequences
        self._create_sequences(test_size)
        
        print(f"Data prepared for LSTM modeling.")
        print(f"Features used: {available_features}")
        print(f"Training samples: {len(self.X_train)}")
        print(f"Test samples: {len(self.X_test)}")
        
    def _create_sequences(self, test_size):
        """Create sequences for LSTM training"""
        # Split data
        split_index = int(len(self.scaled_data) * (1 - test_size))
        
        # Create sequences
        X, y = [], []
        for i in range(self.sequence_length, len(self.scaled_data)):
            X.append(self.scaled_data[i-self.sequence_length:i])
            y.append(self.scaled_data[i, 0])  # Predict the first feature (Close price)
        
        X, y = np.array(X), np.array(y)
        
        # Split into train and test
        self.X_train = X[:split_index]
        self.y_train = y[:split_index]
        self.X_test = X[split_index:]
        self.y_test = y[split_index:]
        
    def build_model(self, lstm_units=[50, 50], dropout_rate=0.2, learning_rate=0.001):
        """
        Build LSTM model
        
        Args:
            lstm_units (list): Number of units in each LSTM layer
            dropout_rate (float): Dropout rate
            learning_rate (float): Learning rate
        """
        self.model = Sequential()
        
        # First LSTM layer
        self.model.add(LSTM(units=lstm_units[0], return_sequences=True, 
                           input_shape=(self.X_train.shape[1], self.X_train.shape[2])))
        self.model.add(Dropout(dropout_rate))
        
        # Additional LSTM layers
        for units in lstm_units[1:]:
            self.model.add(LSTM(units=units, return_sequences=True))
            self.model.add(Dropout(dropout_rate))
        
        # Final LSTM layer
        self.model.add(LSTM(units=lstm_units[-1], return_sequences=False))
        self.model.add(Dropout(dropout_rate))
        
        # Dense layers
        self.model.add(Dense(units=25))
        self.model.add(Dense(units=1))
        
        # Compile model
        optimizer = Adam(learning_rate=learning_rate)
        self.model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        print("LSTM model built successfully")
        print(f"Model summary:")
        self.model.summary()
        
    def train_model(self, epochs=100, batch_size=32, validation_split=0.1):
        """
        Train the LSTM model
        
        Args:
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            validation_split (float): Validation split ratio
        """
        if self.model is None:
            print("Model not built. Please build the model first.")
            return False
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.0001
        )
        
        # Train model
        self.history = self.model.fit(
            self.X_train, self.y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        print("Model training completed")
        return True
    
    def predict(self, steps=30):
        """
        Make predictions using the trained LSTM model
        
        Args:
            steps (int): Number of steps to predict ahead
            
        Returns:
            numpy.array: Predictions
        """
        if self.model is None:
            print("Model not trained. Please train the model first.")
            return None
        
        # Use the last sequence_length data points to predict
        last_sequence = self.scaled_data[-self.sequence_length:]
        predictions = []
        
        for _ in range(steps):
            # Reshape for prediction
            X_pred = last_sequence.reshape(1, self.sequence_length, -1)
            
            # Make prediction
            pred = self.model.predict(X_pred, verbose=0)
            predictions.append(pred[0, 0])
            
            # Update sequence (shift and add prediction)
            # For simplicity, we'll use the prediction as the new close price
            # and keep other features the same
            new_row = last_sequence[-1].copy()
            new_row[0] = pred[0, 0]  # Update close price
            last_sequence = np.vstack([last_sequence[1:], new_row])
        
        self.predictions = np.array(predictions)
        
        # Transform predictions back to original scale
        # Create a dummy array to inverse transform
        dummy_array = np.zeros((len(predictions), self.scaled_data.shape[1]))
        dummy_array[:, 0] = predictions
        self.predictions_scaled = self.scaler.inverse_transform(dummy_array)[:, 0]
        
        print(f"Predictions generated for {steps} steps ahead")
        return self.predictions_scaled
    
    def evaluate_model(self):
        """Evaluate the LSTM model performance"""
        if self.model is None:
            print("Model not trained. Please train the model first.")
            return None
        
        # Make predictions on test set
        y_pred = self.model.predict(self.X_test, verbose=0)
        
        # Transform back to original scale
        dummy_test = np.zeros((len(y_pred), self.scaled_data.shape[1]))
        dummy_test[:, 0] = y_pred.flatten()
        y_pred_scaled = self.scaler.inverse_transform(dummy_test)[:, 0]
        
        dummy_actual = np.zeros((len(self.y_test), self.scaled_data.shape[1]))
        dummy_actual[:, 0] = self.y_test
        y_actual_scaled = self.scaler.inverse_transform(dummy_actual)[:, 0]
        
        # Calculate metrics
        mse = mean_squared_error(y_actual_scaled, y_pred_scaled)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_actual_scaled, y_pred_scaled)
        mape = np.mean(np.abs((y_actual_scaled - y_pred_scaled) / y_actual_scaled)) * 100
        
        evaluation = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
        
        print("LSTM Model Evaluation:")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"MAPE: {mape:.2f}%")
        
        return evaluation
    
    def plot_training_history(self, save_plot=True):
        """Plot training history"""
        if self.history is None:
            print("No training history available.")
            return None
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Loss', 'MAE']
        )
        
        # Plot loss
        fig.add_trace(
            go.Scatter(y=self.history.history['loss'], 
                      name='Training Loss', line=dict(color='blue')),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(y=self.history.history['val_loss'], 
                      name='Validation Loss', line=dict(color='red')),
            row=1, col=1
        )
        
        # Plot MAE
        fig.add_trace(
            go.Scatter(y=self.history.history['mae'], 
                      name='Training MAE', line=dict(color='blue')),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(y=self.history.history['val_mae'], 
                      name='Validation MAE', line=dict(color='red')),
            row=1, col=2
        )
        
        fig.update_layout(
            title=f'{self.symbol} - LSTM Training History',
            height=400,
            template='plotly_white'
        )
        
        if save_plot:
            fig.write_html(f'{self.symbol}_lstm_training_history.html')
            print(f"Training history plot saved as {self.symbol}_lstm_training_history.html")
        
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
            y=self.predictions_scaled,
            mode='lines',
            name='LSTM Predictions',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f'{self.symbol} - LSTM Predictions',
            xaxis_title='Date',
            yaxis_title='Price',
            template='plotly_white',
            height=600
        )
        
        if save_plot:
            fig.write_html(f'{self.symbol}_lstm_predictions.html')
            print(f"LSTM predictions plot saved as {self.symbol}_lstm_predictions.html")
        
        return fig
    
    def plot_test_predictions(self, save_plot=True):
        """Plot test set predictions vs actual values"""
        if self.model is None:
            print("Model not trained. Please train the model first.")
            return None
        
        # Make predictions on test set
        y_pred = self.model.predict(self.X_test, verbose=0)
        
        # Transform back to original scale
        dummy_test = np.zeros((len(y_pred), self.scaled_data.shape[1]))
        dummy_test[:, 0] = y_pred.flatten()
        y_pred_scaled = self.scaler.inverse_transform(dummy_test)[:, 0]
        
        dummy_actual = np.zeros((len(self.y_test), self.scaled_data.shape[1]))
        dummy_actual[:, 0] = self.y_test
        y_actual_scaled = self.scaler.inverse_transform(dummy_actual)[:, 0]
        
        # Create date range for test set
        test_dates = self.data.index[-len(y_actual_scaled):]
        
        fig = go.Figure()
        
        # Plot actual values
        fig.add_trace(go.Scatter(
            x=test_dates,
            y=y_actual_scaled,
            mode='lines',
            name='Actual',
            line=dict(color='blue', width=2)
        ))
        
        # Plot predictions
        fig.add_trace(go.Scatter(
            x=test_dates,
            y=y_pred_scaled,
            mode='lines',
            name='LSTM Predictions',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f'{self.symbol} - LSTM Test Set Predictions',
            xaxis_title='Date',
            yaxis_title='Price',
            template='plotly_white',
            height=600
        )
        
        if save_plot:
            fig.write_html(f'{self.symbol}_lstm_test_predictions.html')
            print(f"Test predictions plot saved as {self.symbol}_lstm_test_predictions.html")
        
        return fig
    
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
        
        # Generate report
        report = f"""
        ============================================
        LSTM PREDICTION REPORT - {self.symbol}
        ============================================
        
        MODEL ARCHITECTURE:
        - Type: LSTM Neural Network
        - Sequence Length: {self.sequence_length}
        - Features: {self.scaled_data.shape[1]}
        
        MODEL PERFORMANCE:
        - RMSE: {evaluation['RMSE']:.4f}
        - MAE: {evaluation['MAE']:.4f}
        - MAPE: {evaluation['MAPE']:.2f}%
        
        PREDICTIONS ({steps} days ahead):
        - Next Day: ${predictions[0]:.2f}
        - 1 Week: ${predictions[6]:.2f}
        - 2 Weeks: ${predictions[13]:.2f}
        - 1 Month: ${predictions[-1]:.2f}
        
        PREDICTION TREND:
        - Price Change: {((predictions[-1] - predictions[0]) / predictions[0] * 100):.2f}%
        """
        
        return report
    
    def save_model(self, filepath=None):
        """Save the trained model"""
        if self.model is None:
            print("No model to save.")
            return False
        
        if filepath is None:
            filepath = f'{self.symbol}_lstm_model.h5'
        
        try:
            self.model.save(filepath)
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
        # Create LSTM predictor
        lstm_predictor = LSTMPredictor(data)
        
        # Prepare data
        lstm_predictor.prepare_data('AAPL', sequence_length=60)
        
        # Build model
        lstm_predictor.build_model(lstm_units=[50, 50], dropout_rate=0.2)
        
        # Train model
        if lstm_predictor.train_model(epochs=50, batch_size=32):
            # Make predictions
            lstm_predictor.predict(steps=30)
            
            # Generate report
            report = lstm_predictor.generate_prediction_report()
            print(report)
            
            # Create plots
            lstm_predictor.plot_training_history()
            lstm_predictor.plot_predictions()
            lstm_predictor.plot_test_predictions()
            
            # Save model
            lstm_predictor.save_model()

if __name__ == "__main__":
    main()
