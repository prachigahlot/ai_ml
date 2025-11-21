# iris_analysis.py
"""
COMPLETE IRIS DATASET ANALYSIS IN VS CODE
Author: Your Name
Date: 2024
Description: Complete implementation of Logistic Regression and Decision Tree on Iris dataset
"""

# Import all required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

# Set style for better plots
plt.style.use('default')  # Using default style for better compatibility

def main():
    """
    Main function to run the complete Iris dataset analysis
    """
    print("🚀 STARTING IRIS DATASET ANALYSIS IN VS CODE")
    print("=" * 60)
    
    # Step 1: Load and Explore the Dataset
    print("\n📥 STEP 1: LOADING IRIS DATASET")
    print("-" * 40)
    
    iris = datasets.load_iris()
    X = iris.data  # Features
    y = iris.target  # Target variable (species)
    
    # Display dataset information
    print("📊 Dataset Information:")
    print(f"Feature names: {iris.feature_names}")
    print(f"Target names: {iris.target_names}")
    print(f"Data shape: {X.shape}")  # (150 samples, 4 features)
    print(f"Target shape: {y.shape}")  # (150 samples,)
    
    # Create a DataFrame for better visualization
    df = pd.DataFrame(X, columns=iris.feature_names)
    df['species'] = [iris.target_names[i] for i in y]
    
    print("\n📋 First 10 samples of the dataset:")
    print(df.head(10))
    
    print("\n📈 Dataset Statistics:")
    print(df.describe())
    
    print("\n🎯 Class Distribution:")
    print(df['species'].value_counts())
    
    # Step 2: Data Visualization
    print("\n\n📊 STEP 2: DATA VISUALIZATION")
    print("-" * 40)
    
    # Create subplots for data exploration
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset - Feature Distribution by Species', fontsize=16, fontweight='bold')
    
    # Feature pairs for scatter plots
    features = iris.feature_names
    colors = ['red', 'blue', 'green']
    species = iris.target_names
    
    # Plot 1: Sepal length vs Sepal width
    for i, species_name in enumerate(species):
        species_data = df[df['species'] == species_name]
        axes[0,0].scatter(species_data[features[0]], species_data[features[1]], 
                         label=species_name, color=colors[i], alpha=0.7)
    axes[0,0].set_xlabel(features[0])
    axes[0,0].set_ylabel(features[1])
    axes[0,0].legend()
    axes[0,0].set_title('Sepal Length vs Sepal Width')
    axes[0,0].grid(True, alpha=0.3)
    
    # Plot 2: Petal length vs Petal width
    for i, species_name in enumerate(species):
        species_data = df[df['species'] == species_name]
        axes[0,1].scatter(species_data[features[2]], species_data[features[3]], 
                         label=species_name, color=colors[i], alpha=0.7)
    axes[0,1].set_xlabel(features[2])
    axes[0,1].set_ylabel(features[3])
    axes[0,1].legend()
    axes[0,1].set_title('Petal Length vs Petal Width')
    axes[0,1].grid(True, alpha=0.3)
    
    # Plot 3: Box plot for feature distribution
    feature_data = [df[feature] for feature in features]
    axes[1,0].boxplot(feature_data, labels=features)
    axes[1,0].set_title('Feature Distribution Box Plot')
    axes[1,0].set_ylabel('Centimeters (cm)')
    axes[1,0].grid(True, alpha=0.3)
    
    # Plot 4: Correlation heatmap
    correlation_matrix = df[features].corr()
    im = axes[1,1].imshow(correlation_matrix, cmap='coolwarm', aspect='auto')
    axes[1,1].set_xticks(range(len(features)))
    axes[1,1].set_yticks(range(len(features)))
    axes[1,1].set_xticklabels(features, rotation=45)
    axes[1,1].set_yticklabels(features)
    axes[1,1].set_title('Feature Correlation Heatmap')
    
    # Add correlation values to heatmap
    for i in range(len(features)):
        for j in range(len(features)):
            text = axes[1,1].text(j, i, f'{correlation_matrix.iloc[i, j]:.2f}',
                                 ha="center", va="center", color="black", fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # Step 3: Data Preprocessing and Splitting
    print("\n\n🔄 STEP 3: DATA PREPROCESSING AND SPLITTING")
    print("-" * 40)
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.3, 
        random_state=42,
        stratify=y  # Maintain class distribution
    )
    
    print("✅ Data split successfully!")
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    print(f"Training class distribution: {np.bincount(y_train)}")
    print(f"Testing class distribution: {np.bincount(y_test)}")
    
    # Optional: Feature scaling (not always necessary for Decision Trees)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("✅ Features scaled using StandardScaler")
    
    # Step 4: Model Training
    print("\n\n🤖 STEP 4: MODEL TRAINING")
    print("-" * 40)
    
    # Initialize models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=3)
    }
    
    trained_models = {}
    
    print("🔄 Training models...")
    for name, model in models.items():
        if name == 'Logistic Regression':
            # Use scaled data for Logistic Regression
            model.fit(X_train_scaled, y_train)
        else:
            # Use original data for Decision Tree
            model.fit(X_train, y_train)
        trained_models[name] = model
        print(f"✅ {name} trained successfully!")
    
    # Step 5: Model Evaluation
    print("\n\n📊 STEP 5: MODEL EVALUATION")
    print("-" * 40)
    
    results = {}
    
    for name, model in trained_models.items():
        print(f"\n🔍 Evaluating {name}:")
        
        # Make predictions
        if name == 'Logistic Regression':
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)
        else:
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {
            'accuracy': accuracy,
            'predictions': y_pred,
            'probabilities': y_prob
        }
        
        print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Classification report
        print(f"   Classification Report:")
        report = classification_report(y_test, y_pred, target_names=iris.target_names, output_dict=True)
        for class_name in iris.target_names:
            precision = report[class_name]['precision']
            recall = report[class_name]['recall']
            f1 = report[class_name]['f1-score']
            print(f"     {class_name:10} - Precision: {precision:.3f}, Recall: {recall:.3f}, F1-Score: {f1:.3f}")
    
    # Step 6: Visualization of Results
    print("\n\n🎨 STEP 6: RESULTS VISUALIZATION")
    print("-" * 40)
    
    # Create comprehensive results visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Iris Dataset - Model Comparison Results', fontsize=16, fontweight='bold')
    
    # Plot 1: Accuracy Comparison
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    bars = axes[0,0].bar(model_names, accuracies, color=['skyblue', 'lightgreen'], alpha=0.8)
    axes[0,0].set_title('Model Accuracy Comparison')
    axes[0,0].set_ylabel('Accuracy')
    axes[0,0].set_ylim(0, 1.1)
    axes[0,0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, accuracy in zip(bars, accuracies):
        height = bar.get_height()
        axes[0,0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                      f'{accuracy:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2-3: Confusion Matrices
    for idx, (name, result) in enumerate(results.items()):
        cm = confusion_matrix(y_test, result['predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=iris.target_names, 
                   yticklabels=iris.target_names, 
                   ax=axes[0, 1+idx])
        axes[0, 1+idx].set_title(f'{name}\nConfusion Matrix')
        axes[0, 1+idx].set_xlabel('Predicted')
        axes[0, 1+idx].set_ylabel('Actual')
    
    # Plot 4: Feature Importance - Logistic Regression
    lr_model = trained_models['Logistic Regression']
    coefficients = np.mean(np.abs(lr_model.coef_), axis=0)
    feature_names = iris.feature_names
    y_pos = np.arange(len(feature_names))
    
    axes[1,0].barh(y_pos, coefficients, color='coral', alpha=0.7)
    axes[1,0].set_yticks(y_pos)
    axes[1,0].set_yticklabels(feature_names)
    axes[1,0].set_title('Logistic Regression\nFeature Importance (|Coefficients|)')
    axes[1,0].set_xlabel('Absolute Coefficient Value')
    axes[1,0].grid(True, alpha=0.3)
    
    # Plot 5: Feature Importance - Decision Tree
    dt_model = trained_models['Decision Tree']
    feature_importance = dt_model.feature_importances_
    indices = np.argsort(feature_importance)
    
    axes[1,1].barh(range(len(indices)), feature_importance[indices], color='lightseagreen', alpha=0.7)
    axes[1,1].set_yticks(range(len(indices)))
    axes[1,1].set_yticklabels([feature_names[i] for i in indices])
    axes[1,1].set_title('Decision Tree\nFeature Importance')
    axes[1,1].set_xlabel('Importance Score')
    axes[1,1].grid(True, alpha=0.3)
    
    # Plot 6: Decision Tree Visualization
    plot_tree(dt_model, 
              feature_names=feature_names,
              class_names=iris.target_names,
              filled=True,
              rounded=True,
              fontsize=8,
              ax=axes[1,2])
    axes[1,2].set_title('Decision Tree Structure')
    
    plt.tight_layout()
    plt.show()
    
    # Step 7: Final Summary and Insights
    print("\n\n💡 STEP 7: FINAL SUMMARY AND INSIGHTS")
    print("-" * 40)
    
    print("🎯 PERFORMANCE SUMMARY:")
    best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
    print(f"Best performing model: {best_model[0]} (Accuracy: {best_model[1]['accuracy']:.3f})")
    
    print("\n🔍 KEY INSIGHTS:")
    print("1. Both models perform very well on the Iris dataset (>95% accuracy)")
    print("2. Logistic Regression often achieves slightly higher accuracy")
    print("3. Petal measurements are generally more important than sepal measurements")
    print("4. Setosa is the easiest class to classify (perfect separation)")
    print("5. Decision Trees provide highly interpretable rules")
    
    print("\n📚 MODEL CHARACTERISTICS:")
    print("Logistic Regression:")
    print("  - Provides probabilistic outputs")
    print("  - Assumes linear relationships")
    print("  - Requires feature scaling")
    print("  - Fast training and prediction")
    
    print("Decision Tree:")
    print("  - Highly interpretable with visual rules")
    print("  - Handles non-linear relationships")
    print("  - No feature scaling required")
    print("  - Can be prone to overfitting")
    
    print("\n✅ ANALYSIS COMPLETED SUCCESSFULLY!")

# Run the main function
if __name__ == "__main__":
    main()