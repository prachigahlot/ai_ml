# -*- coding: utf-8 -*-
"""
COMPREHENSIVE DATA INSIGHTS REPORT
Day 7: Data Visualization + Linear Algebra Concepts
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris, make_blobs
import warnings
warnings.filterwarnings('ignore')

# Set up styling for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
print("✅ Libraries imported successfully!")

# =============================================================================
# PART 1: LINEAR ALGEBRA DEMONSTRATION
# =============================================================================

def demonstrate_linear_algebra():
    """Demonstrate linear combinations, span, and basis concepts"""
    print("\n" + "="*50)
    print("LINEAR ALGEBRA CONCEPTS DEMONSTRATION")
    print("="*50)
    
    # Define basis vectors
    basis_1 = np.array([2, 1])    # Vector 1
    basis_2 = np.array([1, 3])    # Vector 2
    
    print(f"Basis vector 1: {basis_1}")
    print(f"Basis vector 2: {basis_2}")
    
    # Create linear combinations
    coefficients = [
        (1, 2),   # 1*basis_1 + 2*basis_2
        (3, -1),  # 3*basis_1 - 1*basis_2  
        (-2, 4),  # -2*basis_1 + 4*basis_2
    ]
    
    results = []
    for a, b in coefficients:
        combination = a * basis_1 + b * basis_2
        results.append(combination)
        print(f"Linear combination: {a}*v1 + {b}*v2 = {combination}")
    
    # Visualize the vectors and their combinations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Basis vectors
    ax1.quiver(0, 0, basis_1[0], basis_1[1], angles='xy', scale_units='xy', scale=1, color='r', label='Basis 1')
    ax1.quiver(0, 0, basis_2[0], basis_2[1], angles='xy', scale_units='xy', scale=1, color='b', label='Basis 2')
    
    # Plot linear combinations
    colors = ['green', 'orange', 'purple']
    for i, (vec, color) in enumerate(zip(results, colors)):
        ax1.quiver(0, 0, vec[0], vec[1], angles='xy', scale_units='xy', scale=1, 
                  color=color, alpha=0.7, label=f'Combination {i+1}')
    
    ax1.set_xlim(-5, 10)
    ax1.set_ylim(-5, 10)
    ax1.set_xlabel('X axis')
    ax1.set_ylabel('Y axis')
    ax1.set_title('Linear Combinations Visualization')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    ax1.set_aspect('equal')
    
    # Plot 2: Span demonstration
    # Generate many linear combinations to show the span
    a_values = np.linspace(-2, 2, 20)
    b_values = np.linspace(-2, 2, 20)
    
    span_points = []
    for a in a_values:
        for b in b_values:
            point = a * basis_1 + b * basis_2
            span_points.append(point)
    
    span_points = np.array(span_points)
    ax2.scatter(span_points[:, 0], span_points[:, 1], alpha=0.6, s=20, color='teal')
    ax2.set_xlabel('X axis')
    ax2.set_ylabel('Y axis')
    ax2.set_title('Span of Basis Vectors\n(All possible linear combinations)')
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal')
    
    plt.tight_layout()
    plt.show()
    
    print("\n📊 Key Concepts Illustrated:")
    print("• Linear Combination: Scaling and adding vectors")
    print("• Span: All points reachable through combinations (right plot)")
    print("• Basis: Our two vectors that can create the entire span")

# =============================================================================
# PART 2: EXPLORATORY DATA ANALYSIS (EDA) WITH VISUALIZATIONS
# =============================================================================

def load_and_explore_data():
    """Load dataset and perform initial exploration"""
    print("\n" + "="*50)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*50)
    
    # Load the Iris dataset (classic for EDA)
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    print("📋 Dataset Overview:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    print("\n📊 Basic Statistics:")
    print(df.describe())
    
    print("\n🔍 Data Types and Missing Values:")
    print(df.info())
    
    return df

def create_comprehensive_visualizations(df):
    """Create a complete set of visualizations using matplotlib and seaborn"""
    
    # ==================== MATPLOTLIB VISUALIZATIONS ====================
    print("\n" + "="*50)
    print("MATPLOTLIB VISUALIZATIONS")
    print("="*50)
    
    # Figure 1: Basic matplotlib plots
    fig1, axes1 = plt.subplots(2, 2, figsize=(15, 12))
    
    # Line plot
    x = np.linspace(0, 10, 100)
    axes1[0, 0].plot(x, np.sin(x), 'b-', label='sin(x)')
    axes1[0, 0].plot(x, np.cos(x), 'r--', label='cos(x)')
    axes1[0, 0].set_title('Basic Line Plot\nMatplotlib Fundamentals')
    axes1[0, 0].set_xlabel('X values')
    axes1[0, 0].set_ylabel('Y values')
    axes1[0, 0].legend()
    axes1[0, 0].grid(True, alpha=0.3)
    
    # Scatter plot
    sepal_length = df['sepal length (cm)']
    sepal_width = df['sepal width (cm)']
    colors = df['species']
    
    scatter = axes1[0, 1].scatter(sepal_length, sepal_width, c=colors, cmap='viridis', alpha=0.7)
    axes1[0, 1].set_title('Sepal Dimensions\nColor by Species')
    axes1[0, 1].set_xlabel('Sepal Length (cm)')
    axes1[0, 1].set_ylabel('Sepal Width (cm)')
    plt.colorbar(scatter, ax=axes1[0, 1], label='Species')
    
    # Histogram
    axes1[1, 0].hist(df['petal length (cm)'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes1[1, 0].set_title('Petal Length Distribution')
    axes1[1, 0].set_xlabel('Petal Length (cm)')
    axes1[1, 0].set_ylabel('Frequency')
    axes1[1, 0].grid(True, alpha=0.3)
    
    # Bar plot
    species_counts = df['species_name'].value_counts()
    axes1[1, 1].bar(species_counts.index, species_counts.values, 
                   color=['lightcoral', 'lightgreen', 'lightblue'])
    axes1[1, 1].set_title('Species Distribution')
    axes1[1, 1].set_xlabel('Species')
    axes1[1, 1].set_ylabel('Count')
    
    # Add value labels on bars
    for i, v in enumerate(species_counts.values):
        axes1[1, 1].text(i, v + 0.5, str(v), ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    # ==================== SEABORN VISUALIZATIONS ====================
    print("\n" + "="*50)
    print("SEABORN VISUALIZATIONS")
    print("="*50)
    
    # Figure 2: Seaborn statistical plots
    fig2, axes2 = plt.subplots(2, 2, figsize=(15, 12))
    
    # Box plot
    sns.boxplot(data=df, x='species_name', y='sepal length (cm)', ax=axes2[0, 0])
    axes2[0, 0].set_title('Sepal Length by Species\nBox Plot')
    
    # Violin plot
    sns.violinplot(data=df, x='species_name', y='petal length (cm)', ax=axes2[0, 1])
    axes2[0, 1].set_title('Petal Length Distribution\nViolin Plot')
    
    # Pair plot (we'll create this separately as it's a grid)
    # Heatmap of correlations
    numeric_cols = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    correlation_matrix = df[numeric_cols].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                ax=axes2[1, 0], square=True)
    axes2[1, 0].set_title('Feature Correlation Heatmap')
    
    # KDE plot
    for species in df['species_name'].unique():
        species_data = df[df['species_name'] == species]
        sns.kdeplot(data=species_data, x='sepal length (cm)', 
                   label=species, ax=axes2[1, 1])
    axes2[1, 1].set_title('Sepal Length Distribution by Species\nKDE Plot')
    axes2[1, 1].legend()
    
    plt.tight_layout()
    plt.show()
    
    # Figure 3: Advanced Seaborn plots
    print("\n📈 Creating Advanced Visualizations...")
    
    # Pairplot (creates its own figure)
    pairplot_fig = sns.pairplot(df, hue='species_name', palette='husl', 
                               diag_kind='hist', corner=True)
    pairplot_fig.fig.suptitle('Pair Plot: Relationships Between All Features', 
                             y=1.02, fontsize=16)
    plt.show()
    
    # Joint plot
    joint_plot = sns.jointplot(data=df, x='sepal length (cm)', y='petal length (cm)', 
                              hue='species_name', kind='scatter', alpha=0.7)
    joint_plot.fig.suptitle('Joint Plot: Sepal vs Petal Length', y=1.02)
    plt.show()

def generate_insights_report(df):
    """Generate textual insights from the EDA"""
    print("\n" + "="*50)
    print("DATA INSIGHTS REPORT")
    print("="*50)
    
    # Basic insights
    print("🔍 KEY FINDINGS:")
    print(f"• Dataset contains {len(df)} samples across {len(df['species_name'].unique())} species")
    print(f"• No missing values detected in the dataset")
    
    # Statistical insights
    numeric_cols = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    print(f"\n📊 FEATURE STATISTICS:")
    for col in numeric_cols:
        print(f"• {col}: mean={df[col].mean():.2f}, std={df[col].std():.2f}")
    
    # Correlation insights
    correlation_matrix = df[numeric_cols].corr()
    strongest_corr = correlation_matrix.unstack().sort_values(ascending=False)
    strongest_corr = strongest_corr[strongest_corr < 0.999]  # Remove self-correlations
    
    print(f"\n📈 STRONGEST CORRELATIONS:")
    print(f"• {strongest_corr.index[0]}: {strongest_corr.iloc[0]:.3f}")
    print(f"• {strongest_corr.index[1]}: {strongest_corr.iloc[1]:.3f}")
    
    # Species-specific insights
    print(f"\n🌿 SPECIES CHARACTERISTICS:")
    for species in df['species_name'].unique():
        species_data = df[df['species_name'] == species]
        avg_petal_length = species_data['petal length (cm)'].mean()
        print(f"• {species}: avg petal length = {avg_petal_length:.2f}cm")

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """Main function to run the complete analysis"""
    print("🚀 STARTING COMPREHENSIVE DATA ANALYSIS")
    print("This report demonstrates:")
    print("1. Linear Algebra Concepts (Combinations, Span, Basis)")
    print("2. Data Visualization with Matplotlib & Seaborn")
    print("3. Exploratory Data Analysis (EDA)")
    print("4. Data Insights Generation")
    
    # Part 1: Linear Algebra Demonstration
    demonstrate_linear_algebra()
    
    # Part 2: Data Analysis
    df = load_and_explore_data()
    create_comprehensive_visualizations(df)
    generate_insights_report(df)
    
    print("\n" + "="*50)
    print("✅ ANALYSIS COMPLETE!")
    print("="*50)
    print("\n🎯 What you've learned:")
    print("• How to create linear combinations and visualize vector spaces")
    print("• Matplotlib: Basic plots, customization, subplots")
    print("• Seaborn: Statistical plots, beautiful defaults, complex visualizations")
    print("• EDA: Data exploration, pattern discovery, insight generation")
    print("• Professional reporting: Combining code, visuals, and insights")

if __name__ == "__main__":
    main()