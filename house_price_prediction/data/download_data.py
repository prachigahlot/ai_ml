import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
import os

def download_california_housing():
    """Download California Housing dataset"""
    print("📥 Downloading California Housing dataset...")
    
    try:
        # Fetch dataset
        housing = fetch_california_housing()
        
        # Create DataFrame
        df = pd.DataFrame(housing.data, columns=housing.feature_names)
        
        # Convert target to actual prices (in thousands)
        df['MedHouseVal'] = housing.target * 100
        
        # Add more descriptive column names
        column_mapping = {
            'MedInc': 'median_income',
            'HouseAge': 'house_age',
            'AveRooms': 'avg_rooms',
            'AveBedrms': 'avg_bedrooms',
            'Population': 'population',
            'AveOccup': 'avg_occupancy',
            'Latitude': 'latitude',
            'Longitude': 'longitude',
            'MedHouseVal': 'price'
        }
        df = df.rename(columns=column_mapping)
        
        # Save to CSV
        os.makedirs('data', exist_ok=True)
        df.to_csv('data/california_housing.csv', index=False)
        print(f"✅ Dataset saved with {len(df)} records and {len(df.columns)} features")
        print(f"📊 Columns: {list(df.columns)}")
        
        return df
        
    except Exception as e:
        print(f"❌ Error downloading data: {e}")
        return None

def create_sample_housing_data():
    """Create a more realistic synthetic housing dataset"""
    print("🏠 Creating sample housing dataset...")
    
    np.random.seed(42)
    n_samples = 1500
    
    data = {
        'square_footage': np.random.normal(2000, 800, n_samples).astype(int),
        'bedrooms': np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1]),
        'bathrooms': np.random.choice([1, 1.5, 2, 2.5, 3, 3.5], n_samples, p=[0.1, 0.2, 0.3, 0.2, 0.15, 0.05]),
        'location': np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples, p=[0.4, 0.5, 0.1]),
        'year_built': np.random.randint(1950, 2023, n_samples),
        'lot_size': np.random.normal(0.25, 0.15, n_samples),
        'garage': np.random.choice([0, 1, 2, 3], n_samples, p=[0.2, 0.5, 0.25, 0.05]),
        'school_rating': np.random.randint(1, 11, n_samples),
        'has_pool': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'condition': np.random.choice(['Poor', 'Fair', 'Good', 'Excellent'], n_samples, p=[0.1, 0.3, 0.5, 0.1])
    }
    
    # Create realistic price based on features
    base_price = (
        data['square_footage'] * 150 +
        data['bedrooms'] * 8000 +
        data['bathrooms'] * 5000 +
        (data['location'] == 'Urban') * 30000 +
        (data['location'] == 'Suburban') * 15000 +
        (2023 - data['year_built']) * -80 +  # Older houses are cheaper
        data['lot_size'] * 80000 +
        data['garage'] * 10000 +
        data['school_rating'] * 4000 +
        data['has_pool'] * 25000 +
        (data['condition'] == 'Excellent') * 35000 +
        (data['condition'] == 'Good') * 15000 +
        (data['condition'] == 'Fair') * 5000
    )
    
    # Add noise and ensure minimum price
    noise = np.random.normal(0, 30000, n_samples)
    data['price'] = np.maximum(base_price + noise, 50000).astype(int)
    
    df = pd.DataFrame(data)
    
    # Save to CSV
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/housing.csv', index=False)
    print(f"✅ Sample housing data saved with {len(df)} records")
    
    return df

if __name__ == "__main__":
    # Download both datasets
    california_df = download_california_housing()
    sample_df = create_sample_housing_data()
    
    print("\n🎉 Data download completed!")
    if california_df is not None:
        print(f"📈 California housing data: {california_df.shape}")
    if sample_df is not None:
        print(f"📊 Sample housing data: {sample_df.shape}")