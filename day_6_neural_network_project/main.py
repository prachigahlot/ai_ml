# Import required libraries
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles
from sklearn.model_selection import train_test_split
import seaborn as sns
import os

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)

def create_dataset():
    """Create and visualize the moon dataset"""
    # Create a non-linearly separable dataset (moons)
    X, y = make_moons(n_samples=1000, noise=0.2, random_state=42)

    # Visualize the dataset
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', alpha=0.7)
    plt.title('Original Moon Dataset')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.colorbar()

    plt.subplot(1, 2, 2)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', alpha=0.7)
    plt.title('What we want to learn')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.tight_layout()
    plt.savefig('dataset_visualization.png')  # Save the plot
    plt.show()
    
    return X, y

def build_model(hidden_neurons=4, activation='relu'):
    """Build and compile the neural network model"""
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(hidden_neurons, activation=activation, input_shape=(2,)),  # Hidden layer
        tf.keras.layers.Dense(1, activation='sigmoid')  # Output layer
    ])

    # Compile the model
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def plot_decision_boundary(model, X, y, ax):
    """Plot decision boundary for the model"""
    # Create mesh grid
    h = 0.02
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Predict probabilities
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot
    contour = ax.contourf(xx, yy, Z, alpha=0.8, cmap='RdBu_r')
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap='RdBu_r')
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.set_title('Learned Decision Boundary')
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')

def train_and_visualize_model(X, y, activation='relu'):
    """Train model and create comprehensive visualizations"""
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Build model
    model = build_model(activation=activation)
    
    # Display model architecture
    print(f"\n=== Model with {activation.upper()} activation ===")
    model.summary()
    
    # Train the model and store history
    print(f"\nTraining model with {activation} activation...")
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_data=(X_test, y_test),
        verbose=1
    )
    
    # Create comprehensive visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Plot 1: Training Loss
    axes[0, 0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0, 0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0, 0].set_title(f'Loss vs Epochs ({activation.upper()})')
    axes[0, 0].set_xlabel('Epochs')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Accuracy
    axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_title(f'Accuracy vs Epochs ({activation.upper()})')
    axes[0, 1].set_xlabel('Epochs')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Decision Boundary
    plot_decision_boundary(model, X_test, y_test, axes[1, 0])

    # Plot 4: Final Metrics
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]

    metrics = ['Final Training Accuracy', 'Final Validation Accuracy', 
               'Final Training Loss', 'Final Validation Loss']
    values = [final_train_acc, final_val_acc, final_train_loss, final_val_loss]
    colors = ['green', 'blue', 'red', 'orange']

    bars = axes[1, 1].bar(metrics, values, color=colors, alpha=0.7)
    axes[1, 1].set_title(f'Final Model Performance ({activation.upper()})')
    axes[1, 1].set_ylabel('Value')
    axes[1, 1].tick_params(axis='x', rotation=45)

    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.4f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(f'model_performance_{activation}.png')
    plt.show()
    
    return model, history

def compare_activations(X, y):
    """Compare different activation functions"""
    activations = ['relu', 'tanh', 'sigmoid']
    results = {}

    for activation in activations:
        print(f"\n--- Training with {activation.upper()} activation ---")
        
        # Create model with different activation
        model_compare = build_model(activation=activation)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train
        history_compare = model_compare.fit(
            X_train, y_train,
            epochs=100,
            batch_size=32,
            validation_data=(X_test, y_test),
            verbose=0
        )
        
        results[activation] = history_compare
        
        # Quick comparison
        final_acc = history_compare.history['val_accuracy'][-1]
        print(f"Final validation accuracy with {activation}: {final_acc:.4f}")

    # Plot comparison
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 2, 1)
    for activation in activations:
        plt.plot(results[activation].history['val_loss'], label=f'{activation} val_loss', linewidth=2)
    plt.title('Validation Loss Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    for activation in activations:
        plt.plot(results[activation].history['val_accuracy'], label=f'{activation} val_accuracy', linewidth=2)
    plt.title('Validation Accuracy Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('activation_comparison.png')
    plt.show()
    
    return results

def main():
    """Main function to run the complete pipeline"""
    print("🚀 Starting Neural Network Training in VSCode")
    
    # Step 1: Create dataset
    X, y = create_dataset()
    
    # Step 2: Train individual models
    print("\n" + "="*50)
    print("TRAINING INDIVIDUAL MODELS")
    print("="*50)
    
    # Train with ReLU activation
    model_relu, history_relu = train_and_visualize_model(X, y, activation='relu')
    
    # Train with Tanh activation  
    model_tanh, history_tanh = train_and_visualize_model(X, y, activation='tanh')
    
    # Step 3: Compare activations
    print("\n" + "="*50)
    print("ACTIVATION FUNCTION COMPARISON")
    print("="*50)
    
    results = compare_activations(X, y)
    
    print("\n🎉 Training completed! Check the generated PNG files for visualizations.")

if __name__ == "__main__":
    main()