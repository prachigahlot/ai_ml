# linear_regression_demo.py

# Step 1: Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import seaborn as sns

print("✅ Libraries imported successfully!")

# Step 2: Create a simple dataset
# We'll create data for house prices based on size
np.random.seed(42)  # For reproducible results

# Generate sample data: house sizes (in sq ft) and prices (in $1000s)
house_sizes = np.random.randint(1000, 3000, 100)  # 100 houses, 1000-3000 sq ft
house_prices = 50 + 0.2 * house_sizes + np.random.normal(0, 50, 100)  # Price = 50 + 0.2*size + noise

# Create a DataFrame (like a spreadsheet table)
data = pd.DataFrame({
    'Size_sq_ft': house_sizes,
    'Price_1000s': house_prices
})

print("\n📊 First 5 rows of our dataset:")
print(data.head())

print(f"\n📈 Dataset shape: {data.shape}")
print(f"We have {data.shape[0]} houses and {data.shape[1]} features")

# Step 3: Visualize the data
plt.figure(figsize=(10, 6))
plt.scatter(data['Size_sq_ft'], data['Price_1000s'], alpha=0.7, color='blue')
plt.title('House Prices vs Size')
plt.xlabel('Size (sq ft)')
plt.ylabel('Price ($1000s)')
plt.grid(True, alpha=0.3)
plt.savefig('data_scatter_plot.png')  # Save the plot
plt.show()

# Step 4: Prepare data for machine learning
# In supervised learning, we have:
# X = features (input), y = target (output we want to predict)
X = data[['Size_sq_ft']]  # Double brackets to keep it as 2D array
y = data['Price_1000s']

print(f"\n🎯 Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Step 5: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2,    # 20% for testing
    random_state=42   # For reproducible splits
)

print(f"\n📊 Data Split Results:")
print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set: {X_test.shape[0]} samples")

# Step 6: Create and train the Linear Regression model
model = LinearRegression()
print(f"\n🤖 Model type: {type(model).__name__}")

# Train the model (this is where learning happens!)
model.fit(X_train, y_train)

print("✅ Model training completed!")

# Step 7: Make predictions
y_pred = model.predict(X_test)

print(f"\n🎯 Sample predictions:")
for i in range(5):
    print(f"Actual: ${y_test.iloc[i]:.2f}K, Predicted: ${y_pred[i]:.2f}K")

# Step 8: Evaluate the model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n📊 Model Performance:")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.4f}")

# Step 9: Understand the model parameters
print(f"\n🔍 Model Parameters:")
print(f"Slope (coefficient): {model.coef_[0]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")
print(f"Equation: Price = {model.intercept_:.2f} + {model.coef_[0]:.4f} * Size")

# Step 10: Visualize the results
plt.figure(figsize=(12, 5))

# Plot 1: Training data with regression line
plt.subplot(1, 2, 1)
plt.scatter(X_train, y_train, alpha=0.7, color='blue', label='Training Data')
plt.plot(X_train, model.predict(X_train), color='red', linewidth=2, label='Regression Line')
plt.title('Training Data & Regression Line')
plt.xlabel('Size (sq ft)')
plt.ylabel('Price ($1000s)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Predictions vs Actual
plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred, alpha=0.7, color='green')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'red', linewidth=2)
plt.title('Predictions vs Actual Values')
plt.xlabel('Actual Prices ($1000s)')
plt.ylabel('Predicted Prices ($1000s)')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('regression_results.png')
plt.show()

# Step 11: Make a prediction for a new house
new_house_size = np.array([[2000]])  # 2000 sq ft house
predicted_price = model.predict(new_house_size)

print(f"\n🏠 Prediction for a new house:")
print(f"Size: 2000 sq ft")
print(f"Predicted Price: ${predicted_price[0]:.2f}K (${predicted_price[0]*1000:.2f})")

# Step 12: Bonus - Multiple predictions
new_sizes = np.array([[1500], [2200], [2800]]).reshape(-1, 1)
new_predictions = model.predict(new_sizes)

print(f"\n📈 Multiple Predictions:")
for size, price in zip(new_sizes, new_predictions):
    print(f"{size[0]} sq ft → ${price:.2f}K")
    