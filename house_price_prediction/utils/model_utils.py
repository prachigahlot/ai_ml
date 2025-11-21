import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score
import joblib
import os

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluate a trained model and return metrics
    
    Parameters:
    model: Trained model object
    X_test: Test features
    y_test: True test labels
    model_name (str): Name of the model for printing
    
    Returns:
    dict: Dictionary containing evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Calculate percentage errors
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    metrics = {
        'model_name': model_name,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape,
        'predictions': y_pred
    }
    
    print(f"📊 {model_name} Evaluation:")
    print(f"   RMSE: ${rmse:,.2f}")
    print(f"   MAE: ${mae:,.2f}")
    print(f"   R² Score: {r2:.4f}")
    print(f"   MAPE: {mape:.2f}%")
    
    return metrics

def plot_predictions(y_true, y_pred, model_name="Model"):
    """
    Plot actual vs predicted values
    
    Parameters:
    y_true: True values
    y_pred: Predicted values
    model_name (str): Name of the model for title
    """
    plt.figure(figsize=(10, 6))
    
    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.6, color='blue', label='Predictions')
    
    # Perfect prediction line
    max_val = max(y_true.max(), y_pred.max())
    min_val = min(y_true.min(), y_pred.min())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Prices')
    plt.ylabel('Predicted Prices')
    plt.title(f'Actual vs Predicted Prices - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def save_model(model, filepath):
    """
    Save trained model to file
    
    Parameters:
    model: Trained model object
    filepath (str): Path where to save the model
    """
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        joblib.dump(model, filepath)
        print(f"✅ Model saved successfully: {filepath}")
    except Exception as e:
        print(f"❌ Error saving model: {e}")

def load_model(filepath):
    """
    Load trained model from file
    
    Parameters:
    filepath (str): Path to the saved model
    
    Returns:
    model: Loaded model object
    """
    try:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model = joblib.load(filepath)
        print(f"✅ Model loaded successfully: {filepath}")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None