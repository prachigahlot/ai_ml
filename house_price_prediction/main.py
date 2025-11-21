import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
import os

warnings.filterwarnings('ignore')

# Import our custom utilities
from utils.data_loader import load_housing_data, preprocess_data, explore_data
from utils.model_utils import evaluate_model, save_model, plot_predictions

class HousePricePredictor:
    def __init__(self):
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.preprocessor = None
        self.best_model = None
        
    def load_real_data(self, data_path='data/california_housing.csv'):
        """Load real housing data"""
        print("📥 Loading housing data...")
        self.data = load_housing_data(data_path)
        if self.data is not None:
            explore_data(self.data)
        return self.data
        
    def generate_sample_data(self, n_samples=1000):
        """Generate synthetic housing data for demonstration"""
        print("🏠 Generating sample housing data...")
        np.random.seed(42)
        
        data = {
            'square_footage': np.random.normal(2000, 800, n_samples),
            'bedrooms': np.random.randint(1, 6, n_samples),
            'bathrooms': np.random.randint(1, 4, n_samples),
            'location': np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples),
            'year_built': np.random.randint(1950, 2023, n_samples),
            'lot_size': np.random.normal(0.25, 0.15, n_samples),
            'garage': np.random.randint(0, 3, n_samples),
            'school_rating': np.random.randint(1, 11, n_samples)
        }
        
        # Create realistic price based on features with some noise
        base_price = (
            data['square_footage'] * 100 +
            data['bedrooms'] * 5000 +
            data['bathrooms'] * 3000 +
            (data['location'] == 'Urban') * 20000 +
            (data['location'] == 'Suburban') * 10000 +
            (2023 - data['year_built']) * -100 +
            data['lot_size'] * 50000 +
            data['garage'] * 8000 +
            data['school_rating'] * 3000
        )
        
        # Add noise and convert to integers
        noise = np.random.normal(0, 25000, n_samples)
        data['price'] = np.maximum(base_price + noise, 50000).astype(int)
        
        self.data = pd.DataFrame(data)
        print(f"✅ Generated sample data with {n_samples} records")
        return self.data
    
    def explore_data_visualizations(self):
        """Comprehensive Exploratory Data Analysis with Visualizations"""
        print("=" * 50)
        print("📊 EXPLORATORY DATA ANALYSIS WITH VISUALIZATIONS")
        print("=" * 50)
        
        if self.data is None:
            print("❌ No data loaded. Please load data first.")
            return
        
        # Basic information
        print("\n1. Dataset Shape:", self.data.shape)
        print("\n2. First 5 rows:")
        print(self.data.head())
        
        print("\n3. Data Types and Missing Values:")
        print(self.data.info())
        
        print("\n4. Statistical Summary:")
        print(self.data.describe())
        
        # Visualizations
        self._create_visualizations()
        
    def _create_visualizations(self):
        """Create comprehensive visualizations"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Distribution of target variable
        axes[0,0].hist(self.data['price'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0,0].set_title('Distribution of House Prices')
        axes[0,0].set_xlabel('Price')
        axes[0,0].set_ylabel('Frequency')
        
        # Price vs Square Footage (or main feature)
        main_feature = 'median_income' if 'median_income' in self.data.columns else 'square_footage'
        x_label = 'Median Income' if 'median_income' in self.data.columns else 'Square Footage'
        
        axes[0,1].scatter(self.data[main_feature], self.data['price'], alpha=0.6)
        axes[0,1].set_title(f'Price vs {x_label}')
        axes[0,1].set_xlabel(x_label)
        axes[0,1].set_ylabel('Price')
        
        # Average price by bedrooms or another categorical feature
        if 'bedrooms' in self.data.columns:
            bed_price = self.data.groupby('bedrooms')['price'].mean()
            axes[0,2].bar(bed_price.index, bed_price.values, color='lightgreen', edgecolor='black')
            axes[0,2].set_title('Average Price by Number of Bedrooms')
            axes[0,2].set_xlabel('Bedrooms')
            axes[0,2].set_ylabel('Average Price')
        elif 'house_age' in self.data.columns:
            # For California data, use house age bins
            self.data['age_bin'] = pd.cut(self.data['house_age'], bins=5)
            age_price = self.data.groupby('age_bin')['price'].mean()
            axes[0,2].bar(range(len(age_price)), age_price.values, color='lightgreen', edgecolor='black')
            axes[0,2].set_title('Average Price by House Age')
            axes[0,2].set_xlabel('House Age Bin')
            axes[0,2].set_ylabel('Average Price')
        
        # Price by location or another feature
        if 'location' in self.data.columns:
            location_price = self.data.groupby('location')['price'].mean()
            axes[1,0].bar(location_price.index, location_price.values, color='lightcoral', edgecolor='black')
            axes[1,0].set_title('Average Price by Location')
            axes[1,0].set_xlabel('Location')
            axes[1,0].set_ylabel('Average Price')
        elif 'avg_rooms' in self.data.columns:
            room_bins = pd.cut(self.data['avg_rooms'], bins=5)
            room_price = self.data.groupby(room_bins)['price'].mean()
            axes[1,0].bar(range(len(room_price)), room_price.values, color='lightcoral', edgecolor='black')
            axes[1,0].set_title('Average Price by Room Count')
            axes[1,0].set_xlabel('Average Rooms Bin')
            axes[1,0].set_ylabel('Average Price')
        
        # Correlation heatmap
        numeric_data = self.data.select_dtypes(include=[np.number])
        if len(numeric_data.columns) > 1:
            correlation_matrix = numeric_data.corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f', ax=axes[1,1])
            axes[1,1].set_title('Correlation Heatmap')
        else:
            axes[1,1].text(0.5, 0.5, 'Not enough numeric features', ha='center', va='center')
            axes[1,1].set_title('Correlation Heatmap')
        
        # Year built vs Price or another feature
        if 'year_built' in self.data.columns:
            axes[1,2].scatter(self.data['year_built'], self.data['price'], alpha=0.6)
            axes[1,2].set_title('Price vs Year Built')
            axes[1,2].set_xlabel('Year Built')
            axes[1,2].set_ylabel('Price')
        elif 'population' in self.data.columns:
            axes[1,2].scatter(self.data['population'], self.data['price'], alpha=0.6)
            axes[1,2].set_title('Price vs Population')
            axes[1,2].set_xlabel('Population')
            axes[1,2].set_ylabel('Price')
        
        plt.tight_layout()
        plt.show()
        
    def preprocess_data(self):
        """Data preprocessing and feature engineering"""
        print("\n" + "=" * 50)
        print("🛠️ DATA PREPROCESSING")
        print("=" * 50)
        
        if self.data is None:
            print("❌ No data loaded. Please load data first.")
            return
        
        # Use our utility function for preprocessing
        self.X_train, self.X_test, self.y_train, self.y_test, self.preprocessor = preprocess_data(
            self.data, target_column='price'
        )
        
    def apply_pca(self, n_components=5):
        """Apply Principal Component Analysis"""
        print("\n" + "=" * 50)
        print("🔍 PRINCIPAL COMPONENT ANALYSIS")
        print("=" * 50)
        
        if self.preprocessor is None:
            print("❌ Data not preprocessed. Please run preprocess_data() first.")
            return None, None, None
        
        # Preprocess the training data
        X_train_processed = self.preprocessor.fit_transform(self.X_train)
        X_test_processed = self.preprocessor.transform(self.X_test)
        
        # Apply PCA
        pca = PCA(n_components=n_components)
        X_train_pca = pca.fit_transform(X_train_processed)
        X_test_pca = pca.transform(X_test_processed)
        
        print(f"📊 Original feature space: {X_train_processed.shape[1]} dimensions")
        print(f"📉 PCA reduced space: {X_train_pca.shape[1]} dimensions")
        
        # Explained variance
        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)
        
        print("\n📈 Explained variance ratio per component:")
        for i, (var, cum_var) in enumerate(zip(explained_variance, cumulative_variance)):
            print(f"  PC{i+1}: {var:.3f} (Cumulative: {cum_var:.3f})")
        
        # Plot explained variance
        plt.figure(figsize=(10, 6))
        plt.bar(range(1, len(explained_variance) + 1), explained_variance, alpha=0.6, color='green', label='Individual')
        plt.step(range(1, len(cumulative_variance) + 1), cumulative_variance, where='mid', label='Cumulative')
        plt.ylabel('Explained Variance Ratio')
        plt.xlabel('Principal Components')
        plt.title('PCA Explained Variance')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        return X_train_pca, X_test_pca, pca
    
    def train_models(self, use_pca=False):
        """Train multiple regression models"""
        print("\n" + "=" * 50)
        print("🤖 MODEL TRAINING")
        print("=" * 50)
        
        if self.X_train is None:
            print("❌ Data not preprocessed. Please run preprocess_data() first.")
            return
        
        if use_pca:
            X_train_processed, X_test_processed, self.pca = self.apply_pca()
        else:
            X_train_processed = self.preprocessor.fit_transform(self.X_train)
            X_test_processed = self.preprocessor.transform(self.X_test)
        
        # Define models to train
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Support Vector Regression': SVR(kernel='rbf')
        }
        
        # Train and evaluate each model
        results = {}
        for name, model in models.items():
            print(f"\n🔧 Training {name}...")
            
            # Train model
            model.fit(X_train_processed, self.y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_processed)
            
            # Calculate metrics using our utility function
            metrics = evaluate_model(model, X_test_processed, self.y_test, name)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_processed, self.y_train, 
                                      cv=5, scoring='neg_mean_squared_error')
            cv_rmse = np.sqrt(-cv_scores.mean())
            
            results[name] = {
                'model': model,
                'rmse': metrics['rmse'],
                'mae': metrics['mae'],
                'r2': metrics['r2'],
                'cv_rmse': cv_rmse,
                'predictions': y_pred
            }
            
            print(f"  📊 Cross-Validation RMSE: ${cv_rmse:,.2f}")
        
        self.models = results
        self._select_best_model()
        
    def _select_best_model(self):
        """Select the best performing model based on RMSE"""
        best_model_name = min(self.models.keys(), 
                            key=lambda x: self.models[x]['rmse'])
        self.best_model = self.models[best_model_name]
        print(f"\n🏆 Best Model: {best_model_name}")
        print(f"🎯 Best RMSE: ${self.best_model['rmse']:,.2f}")
        
        # Save the best model
        save_model(self.best_model['model'], 'models/best_model.joblib')
        
    def evaluate_models(self):
        """Comprehensive model evaluation"""
        print("\n" + "=" * 50)
        print("📈 MODEL COMPARISON")
        print("=" * 50)
        
        # Create comparison table
        comparison = []
        for name, result in self.models.items():
            comparison.append({
                'Model': name,
                'RMSE': f"${result['rmse']:,.2f}",
                'MAE': f"${result['mae']:,.2f}",
                'R²': f"{result['r2']:.4f}",
                'CV RMSE': f"${result['cv_rmse']:,.2f}"
            })
        
        comparison_df = pd.DataFrame(comparison)
        print(comparison_df.to_string(index=False))
        
        # Visual comparison
        self._plot_model_comparison()
        
    def _plot_model_comparison(self):
        """Plot model performance comparison"""
        models = list(self.models.keys())
        rmses = [self.models[name]['rmse'] for name in models]
        r2_scores = [self.models[name]['r2'] for name in models]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # RMSE comparison
        bars = ax1.bar(models, rmses, color=['skyblue', 'lightgreen', 'lightcoral', 
                                           'gold', 'lightpink', 'lightgray'])
        ax1.set_title('Model Comparison - RMSE')
        ax1.set_ylabel('RMSE (Lower is better)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, rmses):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
                   f'${value:,.0f}', ha='center', va='bottom')
        
        # R² comparison
        bars2 = ax2.bar(models, r2_scores, color=['skyblue', 'lightgreen', 'lightcoral',
                                                'gold', 'lightpink', 'lightgray'])
        ax2.set_title('Model Comparison - R² Score')
        ax2.set_ylabel('R² Score (Higher is better)')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars2, r2_scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        # Plot actual vs predicted for best model
        self._plot_predictions()
        
    def _plot_predictions(self):
        """Plot actual vs predicted values for the best model"""
        best_model_name = min(self.models.keys(), 
                            key=lambda x: self.models[x]['rmse'])
        y_pred = self.models[best_model_name]['predictions']
        
        plt.figure(figsize=(10, 6))
        plt.scatter(self.y_test, y_pred, alpha=0.6)
        plt.plot([self.y_test.min(), self.y_test.max()], 
                [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Prices')
        plt.ylabel('Predicted Prices')
        plt.title(f'Actual vs Predicted Prices - {best_model_name}\n'
                 f'R² = {self.models[best_model_name]["r2"]:.4f}')
        plt.grid(True, alpha=0.3)
        plt.show()
        
    def predict_new_house(self, house_features):
        """Predict price for a new house"""
        if self.best_model is None:
            print("❌ Please train models first!")
            return
        
        # Create DataFrame from input features
        new_house = pd.DataFrame([house_features])
        
        # Preprocess the new data
        if hasattr(self, 'pca'):
            new_house_processed = self.pca.transform(
                self.preprocessor.transform(new_house)
            )
        else:
            new_house_processed = self.preprocessor.transform(new_house)
        
        # Make prediction
        predicted_price = self.best_model['model'].predict(new_house_processed)[0]
        
        print("\n" + "=" * 50)
        print("🏠 NEW HOUSE PRICE PREDICTION")
        print("=" * 50)
        print("House Features:")
        for feature, value in house_features.items():
            print(f"  {feature}: {value}")
        print(f"\n🎯 Predicted Price: ${predicted_price:,.2f}")
        
        return predicted_price

    def run_complete_pipeline(self, data_path='data/california_housing.csv', use_pca=False):
        """Run the complete ML pipeline"""
        print("🏠 HOUSE PRICE PREDICTION PIPELINE")
        print("=" * 60)
        
        # Step 1: Load data
        print("\n📥 STEP 1: Loading Data...")
        success = self.load_real_data(data_path)
        
        if success is None:
            print("❌ Failed to load real data, using sample data...")
            self.generate_sample_data(1000)
        
        # Step 2: Explore data
        print("\n📊 STEP 2: Exploring Data...")
        self.explore_data_visualizations()
        
        # Step 3: Preprocess data
        print("\n🛠️ STEP 3: Preprocessing Data...")
        self.preprocess_data()
        
        # Step 4: Train models
        print(f"\n🤖 STEP 4: Training Models (PCA: {use_pca})...")
        self.train_models(use_pca=use_pca)
        
        # Step 5: Evaluate models
        print("\n📈 STEP 5: Evaluating Models...")
        self.evaluate_models()
        
        # Step 6: Make sample prediction
        print("\n🎯 STEP 6: Making Predictions...")
        if 'median_income' in self.data.columns:
            # California housing sample
            sample_house = {
                'median_income': 4.0,
                'house_age': 25,
                'avg_rooms': 5.0,
                'avg_bedrooms': 1.2,
                'population': 1200,
                'avg_occupancy': 3.0,
                'latitude': 34.5,
                'longitude': -118.5
            }
        else:
            # Sample housing data
            sample_house = {
                'square_footage': 2200,
                'bedrooms': 3,
                'bathrooms': 2,
                'location': 'Suburban',
                'year_built': 2010,
                'lot_size': 0.3,
                'garage': 2,
                'school_rating': 8
            }
        
        self.predict_new_house(sample_house)
        
        print("\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")

def main():
    """Main function to run the complete pipeline"""
    
    # Create models directory
    os.makedirs('models', exist_ok=True)
    
    # Initialize predictor
    predictor = HousePricePredictor()
    
    # Run without PCA first
    print("🚀 RUN 1: Without PCA")
    predictor.run_complete_pipeline(use_pca=False)
    
    # Run with PCA
    print("\n" + "="*80)
    print("🚀 RUN 2: With PCA")
    predictor2 = HousePricePredictor()
    predictor2.run_complete_pipeline(use_pca=True)

if __name__ == "__main__":
    main()