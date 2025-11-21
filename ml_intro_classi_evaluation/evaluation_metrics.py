import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report, ConfusionMatrixDisplay
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load the saved models and test data
print("Loading saved models and test data...")
try:
    logreg_model = joblib.load('logistic_regression_model.pkl')
    tree_model = joblib.load('decision_tree_model.pkl')
    X_test = joblib.load('X_test.pkl')
    y_test = joblib.load('y_test.pkl')
    print("✓ Models and test data loaded successfully!")
except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please ensure you have the saved models from Day 3")
    # For demonstration, I'll create sample data
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=3, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("✓ Using sample data for demonstration")

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate a single model and return metrics"""
    print(f"\n{'='*50}")
    print(f"EVALUATING {model_name.upper()}")
    print(f"{'='*50}")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return {
        'model_name': model_name,
        'model': model,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'accuracy': accuracy,
        'f1_score': f1,
        'confusion_matrix': cm
    }

def plot_confusion_matrices(results):
    """Plot confusion matrices for all models"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    for idx, result in enumerate(results):
        ax = axes[idx]
        disp = ConfusionMatrixDisplay(confusion_matrix=result['confusion_matrix'])
        disp.plot(ax=ax, cmap='Blues')
        ax.set_title(f'Confusion Matrix - {result["model_name"]}')
    
    plt.tight_layout()
    plt.show()

def compare_models(results):
    """Compare model performance and determine which generalizes better"""
    print(f"\n{'='*60}")
    print("MODEL COMPARISON - WHICH GENERALIZES BETTER?")
    print(f"{'='*60}")
    
    comparison_df = pd.DataFrame({
        'Model': [r['model_name'] for r in results],
        'Accuracy': [r['accuracy'] for r in results],
        'F1-Score': [r['f1_score'] for r in results]
    }).round(4)
    
    print(comparison_df)
    print("\n" + "="*40)
    
    # Determine which model generalizes better
    best_accuracy_idx = np.argmax([r['accuracy'] for r in results])
    best_f1_idx = np.argmax([r['f1_score'] for r in results])
    
    best_accuracy_model = results[best_accuracy_idx]['model_name']
    best_f1_model = results[best_f1_idx]['model_name']
    
    print(f"🏆 Best Accuracy: {best_accuracy_model} ({results[best_accuracy_idx]['accuracy']:.4f})")
    print(f"🏆 Best F1-Score: {best_f1_model} ({results[best_f1_idx]['f1_score']:.4f})")
    
    # Generalization analysis
    if best_accuracy_idx == best_f1_idx:
        print(f"\n🎯 CONCLUSION: {best_accuracy_model} generalizes better!")
    else:
        print(f"\n🔍 MIXED RESULTS:")
        print(f"   - {best_accuracy_model} has better accuracy")
        print(f"   - {best_f1_model} has better F1-score (considers precision & recall)")
        print(f"   - For balanced generalization, consider F1-score as primary metric")
        
    return comparison_df

# Evaluate both models
results = []

# Evaluate Logistic Regression
logreg_result = evaluate_model(logreg_model, X_test, y_test, "Logistic Regression")
results.append(logreg_result)

# Evaluate Decision Tree
tree_result = evaluate_model(tree_model, X_test, y_test, "Decision Tree")
results.append(tree_result)

# Visualize confusion matrices
print(f"\n{'='*50}")
print("VISUALIZING CONFUSION MATRICES")
print(f"{'='*50}")
plot_confusion_matrices(results)

# Compare models and determine which generalizes better
comparison_df = compare_models(results)

# Additional analysis for generalization
print(f"\n{'='*50}")
print("GENERALIZATION ANALYSIS")
print(f"{'='*50}")

# Check for overfitting signs (if we had training metrics)
try:
    # If we had training data, we could check for overfitting
    X_train = joblib.load('X_train.pkl')
    y_train = joblib.load('y_train.pkl')
    
    train_accuracy_logreg = accuracy_score(y_train, logreg_model.predict(X_train))
    train_accuracy_tree = accuracy_score(y_train, tree_model.predict(X_train))
    
    print("Training vs Test Accuracy (Overfitting Check):")
    print(f"Logistic Regression - Train: {train_accuracy_logreg:.4f}, Test: {logreg_result['accuracy']:.4f}")
    print(f"Decision Tree - Train: {train_accuracy_tree:.4f}, Test: {tree_result['accuracy']:.4f}")
    
    # Overfitting gap
    logreg_gap = train_accuracy_logreg - logreg_result['accuracy']
    tree_gap = train_accuracy_tree - tree_result['accuracy']
    
    print(f"\nOverfitting Gap (Train - Test):")
    print(f"Logistic Regression: {logreg_gap:.4f}")
    print(f"Decision Tree: {tree_gap:.4f}")
    
    if abs(tree_gap) > abs(logreg_gap):
        print("📊 Decision Tree shows more signs of overfitting")
    else:
        print("📊 Logistic Regression shows more consistent performance")
        
except:
    print("Training data not available for overfitting analysis")
    print("💡 Tip: Always compare train vs test performance to check generalization")

# Final recommendation
print(f"\n{'='*50}")
print("FINAL RECOMMENDATION")
print(f"{'='*50}")

if results[0]['f1_score'] > results[1]['f1_score']:
    better_model = "Logistic Regression"
    reason = "Higher F1-score indicates better balance between precision and recall"
else:
    better_model = "Decision Tree" 
    reason = "Higher F1-score indicates better balance between precision and recall"

print(f"✅ Recommended model: {better_model}")
print(f"📋 Reason: {reason}")
print(f"💡 For production: Consider cross-validation and hyperparameter tuning")