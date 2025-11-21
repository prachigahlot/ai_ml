import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
import time

class LinearRegression:
    """
    Linear Regression implementation using matrix formulation and least squares method
    """
    
    def __init__(self):
        self.coefficients = None
        self.intercept = None
    
    def fit(self, X, y):
        """
        Fit the linear regression model using least squares
        
        Parameters:
        X: Feature matrix (n_samples, n_features)
        y: Target vector (n_samples,)
        """
        
        # Add intercept term (column of 1s)
        X_with_intercept = np.column_stack([np.ones(X.shape[0]), X])
        
        # Calculate coefficients using normal equation: β = (XᵀX)⁻¹Xᵀy
        # Using pseudo-inverse for numerical stability
        self.coefficients = np.linalg.pinv(X_with_intercept.T @ X_with_intercept) @ X_with_intercept.T @ y
        
        # Separate intercept and coefficients
        self.intercept = self.coefficients[0]
        self.coefficients = self.coefficients[1:]
    
    def predict(self, X):
        """
        Make predictions using the fitted model
        
        Parameters:
        X: Feature matrix (n_samples, n_features)
        
        Returns:
        predictions: Predicted values (n_samples,)
        """
        return self.intercept + X @ self.coefficients
    
    def score(self, X, y):
        """
        Calculate R-squared score
        
        Parameters:
        X: Feature matrix
        y: True values
        
        Returns:
        r2: R-squared score
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        return r2

def generate_sample_data(n_samples=100, noise=10):
    """
    Generate sample data for demonstration
    """
    X, y = make_regression(
        n_samples=n_samples, 
        n_features=1, 
        noise=noise, 
        random_state=42
    )
    return X.flatten(), y

def visualize_regression(X, y, model, title="Linear Regression"):
    """
    Visualize the regression line and equation
    """
    plt.figure(figsize=(12, 8))
    
    # Plot original data points
    plt.scatter(X, y, alpha=0.7, label='Data points', color='blue')
    
    # Generate points for regression line
    x_line = np.linspace(X.min(), X.max(), 100)
    y_line = model.intercept + model.coefficients[0] * x_line
    
    # Plot regression line
    plt.plot(x_line, y_line, color='red', linewidth=2, label='Regression line')
    
    # Add equation to plot
    equation = f'y = {model.intercept:.2f} + {model.coefficients[0]:.2f}x'
    plt.text(0.05, 0.95, equation, transform=plt.gca().transAxes, 
             fontsize=14, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Customize plot
    plt.xlabel('X (Feature)')
    plt.ylabel('y (Target)')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add R-squared value
    r2 = model.score(X.reshape(-1, 1), y)
    plt.text(0.05, 0.85, f'R² = {r2:.4f}', transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.show()

def demonstrate_matrix_calculation(X, y):
    """
    Demonstrate the matrix calculation step by step
    """
    print("=== MATRIX FORMULATION DEMONSTRATION ===")
    
    # Add intercept column
    X_with_intercept = np.column_stack([np.ones(X.shape[0]), X.reshape(-1, 1)])
    print(f"1. X matrix shape (with intercept): {X_with_intercept.shape}")
    print(f"   First 5 rows:\n{X_with_intercept[:5]}")
    
    # Calculate XᵀX
    XTX = X_with_intercept.T @ X_with_intercept
    print(f"\n2. XᵀX matrix:\n{XTX}")
    
    # Calculate (XᵀX)⁻¹
    XTX_inv = np.linalg.inv(XTX)
    print(f"\n3. (XᵀX)⁻¹ matrix:\n{XTX_inv}")
    
    # Calculate Xᵀy
    XTy = X_with_intercept.T @ y
    print(f"\n4. Xᵀy vector:\n{XTy}")
    
    # Calculate β = (XᵀX)⁻¹Xᵀy
    beta = XTX_inv @ XTy
    print(f"\n5. β coefficients (intercept + slope):\n{beta}")
    
    return beta

def main():
    """
    Main function to demonstrate linear regression
    """
    print("LINEAR REGRESSION IMPLEMENTATION")
    print("=" * 50)
    
    # Generate sample data
    print("Generating sample data...")
    X, y = generate_sample_data(n_samples=100, noise=15)
    print(f"Generated {len(X)} data points")
    print(f"X range: [{X.min():.2f}, {X.max():.2f}]")
    print(f"y range: [{y.min():.2f}, {y.max():.2f}]")
    
    # Demonstrate matrix calculations
    print("\n" + "="*50)
    beta = demonstrate_matrix_calculation(X, y)
    
    # Create and fit model
    print("\n" + "="*50)
    print("FITTING LINEAR REGRESSION MODEL")
    model = LinearRegression()
    
    # Reshape X for model fitting
    X_reshaped = X.reshape(-1, 1)
    
    start_time = time.time()
    model.fit(X_reshaped, y)
    end_time = time.time()
    
    print(f"Model fitted in {end_time - start_time:.4f} seconds")
    print(f"Intercept (b): {model.intercept:.4f}")
    print(f"Coefficient (m): {model.coefficients[0]:.4f}")
    
    # Make predictions
    y_pred = model.predict(X_reshaped)
    
    # Calculate metrics
    mse = np.mean((y - y_pred) ** 2)
    r2 = model.score(X_reshaped, y)
    
    print(f"\nMODEL PERFORMANCE:")
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"R-squared Score: {r2:.4f}")
    
    # Compare with manual calculation
    print(f"\nCOMPARISON WITH MANUAL CALCULATION:")
    print(f"Manual β:    [{beta[0]:.4f}, {beta[1]:.4f}]")
    print(f"Model β:     [{model.intercept:.4f}, {model.coefficients[0]:.4f}]")
    
    # Visualize results
    print("\n" + "="*50)
    print("GENERATING VISUALIZATION...")
    visualize_regression(X, y, model, "Linear Regression Implementation")
    
    # Additional demonstration: Show different noise levels
    print("\n" + "="*50)
    print("DEMONSTRATING DIFFERENT NOISE LEVELS")
    
    noise_levels = [5, 15, 30]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for i, noise in enumerate(noise_levels):
        X_noise, y_noise = generate_sample_data(n_samples=100, noise=noise)
        model_noise = LinearRegression()
        model_noise.fit(X_noise.reshape(-1, 1), y_noise)
        
        axes[i].scatter(X_noise, y_noise, alpha=0.7)
        x_line = np.linspace(X_noise.min(), X_noise.max(), 100)
        y_line = model_noise.intercept + model_noise.coefficients[0] * x_line
        axes[i].plot(x_line, y_line, 'red', linewidth=2)
        axes[i].set_title(f'Noise = {noise}, R² = {model_noise.score(X_noise.reshape(-1, 1), y_noise):.3f}')
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()