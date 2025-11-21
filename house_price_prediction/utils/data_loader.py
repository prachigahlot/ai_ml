import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import os

def load_housing_data(data_path='data/housing.csv'):
    """
    Load housing data from CSV file
    
    Parameters:
    data_path (str): Path to the housing data CSV file
    
    Returns:
    pandas.DataFrame: Loaded housing data
    """
    try:
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        df = pd.read_csv(data_path)
        print(f"✅ Successfully loaded data from {data_path}")
        print(f"📊 Dataset shape: {df.shape}")
        print(f"🏠 Columns: {list(df.columns)}")
        
        return df
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

def preprocess_data(df, target_column='price', test_size=0.2, random_state=42):
    """
    Preprocess housing data for machine learning
    
    Parameters:
    df (pandas.DataFrame): Input data
    target_column (str): Name of the target column
    test_size (float): Proportion of test set
    random_state (int): Random seed for reproducibility
    
    Returns:
    tuple: X_train, X_test, y_train, y_test, preprocessor
    """
    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = X.select_dtypes(include=['object']).columns
    
    print(f"🔢 Numeric features: {list(numeric_features)}")
    print(f"📝 Categorical features: {list(categorical_features)}")
    
    # Create preprocessing pipelines
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    
    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"📚 Training set: {X_train.shape[0]} samples")
    print(f"🧪 Test set: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test, preprocessor

def explore_data(df):
    """
    Perform basic exploratory data analysis
    
    Parameters:
    df (pandas.DataFrame): Input data
    """
    print("=" * 50)
    print("📈 EXPLORATORY DATA ANALYSIS")
    print("=" * 50)
    
    print(f"Dataset Shape: {df.shape}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nBasic Statistics:\n{df.describe()}")
    
    # Correlation matrix for numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    if not numeric_df.empty:
        print(f"\nCorrelation with Target:")
        if 'price' in numeric_df.columns:
            correlations = numeric_df.corr()['price'].sort_values(ascending=False)
            print(correlations)