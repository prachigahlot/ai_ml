# %% Cell 1: Import libraries and load data
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("Titanic.csv")
print("Dataset loaded successfully!")
print(f"Shape: {df.shape}")
df.head()

# %% Cell 2: Data exploration
print("=== Missing Values ===")
print(df.isnull().sum())

print("\n=== Data Types ===")
print(df.dtypes)

# Visualize missing values
plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), cbar=True, yticklabels=False, cmap='viridis')
plt.title('Missing Values Heatmap')
plt.show()

# Survival distribution
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
sns.countplot(x='Survived', data=df)
plt.title('Survival Distribution')

plt.subplot(1, 3, 2)
sns.countplot(x='Survived', hue='Sex', data=df)
plt.title('Survival by Gender')

plt.subplot(1, 3, 3)
sns.countplot(x='Survived', hue='Pclass', data=df)
plt.title('Survival by Class')

plt.tight_layout()
plt.show()

# %% Cell 3: Data preprocessing
# Create a copy for cleaning
df_clean = df.copy()

# Handle missing values
print("Before cleaning - Missing values:")
print(df_clean.isnull().sum())

# Fill missing Age with median
df_clean['Age'].fillna(df_clean['Age'].median(), inplace=True)

# Fill missing Embarked with mode
df_clean['Embarked'].fillna(df_clean['Embarked'].mode()[0], inplace=True)

# Drop Cabin column (too many missing values)
df_clean.drop('Cabin', axis=1, inplace=True)

# Drop other unnecessary columns
df_clean.drop(['PassengerId', 'Name', 'Ticket'], axis=1, inplace=True)

# Encode categorical variables
label_encoder = LabelEncoder()
df_clean['Sex'] = label_encoder.fit_transform(df_clean['Sex'])  # Male=1, Female=0
df_clean['Embarked'] = label_encoder.fit_transform(df_clean['Embarked'])

print("\nAfter cleaning - Missing values:")
print(df_clean.isnull().sum())
print(f"\nFinal dataset shape: {df_clean.shape}")

# %% Cell 4: Prepare features and split data
X = df_clean.drop('Survived', axis=1)
y = df_clean['Survived']

print("Feature columns:", X.columns.tolist())
print("Target distribution:")
print(y.value_counts())

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# %% Cell 5: Train the model
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train, y_train)

print("Model trained successfully!")
print(f"Training accuracy: {model.score(X_train, y_train):.4f}")

# %% Cell 6: Evaluate the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Test Accuracy: {accuracy:.4f}")
print(f"Baseline Accuracy (always predict 0): {1 - y.mean():.4f}")

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

print("\n=== Confusion Matrix ===")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Died', 'Survived'], 
            yticklabels=['Died', 'Survived'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Titanic Survival Prediction')
plt.show()

# %% Cell 7: Feature importance analysis
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': abs(model.coef_[0])  # Use absolute values
}).sort_values('importance', ascending=False)

print("=== Feature Importance ===")
print(feature_importance)

plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance, x='importance', y='feature')
plt.title('Feature Importance in Survival Prediction')
plt.xlabel('Importance (Absolute Coefficient Value)')
plt.tight_layout()
plt.show()

