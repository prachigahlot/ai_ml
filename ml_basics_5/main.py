import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

print("=== PANDAS ADVANCED OPERATIONS DEMO ===\n")

# ============================================================================
# PART 1: LOADING AND EXPLORING DATA
# ============================================================================

print("1. LOADING CSV FILES")
print("-" * 40)

# Read CSV files
sales_df = pd.read_csv('sales_data.csv')
customer_df = pd.read_csv('customer_data.csv')

print("Sales Data:")
print(sales_df.head())
print(f"\nSales DataFrame shape: {sales_df.shape}")

print("\nCustomer Data:")
print(customer_df.head())
print(f"\nCustomer DataFrame shape: {customer_df.shape}")

# ============================================================================
# PART 2: MERGING DATASETS (like SQL JOIN)
# ============================================================================

print("\n\n2. MERGING DATASETS")
print("-" * 40)

# Merge sales and customer data on customer_id
merged_df = pd.merge(sales_df, customer_df, on='customer_id', how='inner')

print("Merged Data (Sales + Customer Info):")
print(merged_df)
print(f"\nMerged DataFrame shape: {merged_df.shape}")

# ============================================================================
# PART 3: GROUPBY OPERATIONS WITH AGGREGATION
# ============================================================================

print("\n\n3. GROUPBY AND AGGREGATION")
print("-" * 40)

# Group by region and calculate statistics
print("a) Total sales by region:")
region_sales = merged_df.groupby('region')['amount'].agg(['sum', 'mean', 'count'])
print(region_sales)

print("\nb) Average sales by region and category:")
region_category_stats = merged_df.groupby(['region', 'category'])['amount'].agg({
    'total_sales': 'sum',
    'average_sale': 'mean',
    'transaction_count': 'count'
}).reset_index()
print(region_category_stats)

print("\nc) Customer-level statistics:")
customer_stats = merged_df.groupby(['customer_id', 'name']).agg({
    'amount': ['sum', 'mean', 'count'],
    'age': 'first'
})
print(customer_stats)

# ============================================================================
# PART 4: CONCATENATION EXAMPLE
# ============================================================================

print("\n\n4. CONCATENATION DEMO")
print("-" * 40)

# Create sample data for concatenation
high_sales = merged_df[merged_df['amount'] > 1000]
low_sales = merged_df[merged_df['amount'] <= 1000]

print(f"High sales records: {len(high_sales)}")
print(f"Low sales records: {len(low_sales)}")

# Concatenate vertically
concatenated_df = pd.concat([high_sales, low_sales], ignore_index=True)
print(f"\nConcatenated DataFrame shape: {concatenated_df.shape}")

# ============================================================================
# PART 5: SYSTEMS OF EQUATIONS WITH MATRICES
# ============================================================================

print("\n\n5. SOLVING SYSTEMS OF EQUATIONS WITH MATRICES")
print("-" * 40)

# Example: Solve the system:
# 2x + 3y = 7
# 4x - y = 3

print("System of equations:")
print("2x + 3y = 7")
print("4x - y = 3")

# Coefficient matrix
A = np.array([[2, 3], [4, -1]])
print(f"\nCoefficient matrix A:\n{A}")

# Constant vector
B = np.array([7, 3])
print(f"\nConstant vector B: {B}")

# Solve using linear algebra
solution = np.linalg.solve(A, B)
print(f"\nSolution: x = {solution[0]:.2f}, y = {solution[1]:.2f}")

# Verify the solution
verification = A @ solution  # Matrix multiplication
print(f"Verification: {verification} (should equal {B})")

# ============================================================================
# PART 6: ADVANCED AGGREGATION AND VISUALIZATION
# ============================================================================

print("\n\n6. ADVANCED ANALYSIS AND VISUALIZATION")
print("-" * 40)

# Pivot table - cross tabulation
pivot_table = pd.pivot_table(merged_df, 
                            values='amount', 
                            index='region', 
                            columns='category', 
                            aggfunc='sum',
                            fill_value=0)
print("Pivot Table - Sales by Region and Category:")
print(pivot_table)

# Multiple aggregations in groupby
detailed_stats = merged_df.groupby('region').agg({
    'amount': ['sum', 'mean', 'std', 'min', 'max'],
    'age': 'mean',
    'customer_id': 'nunique'
}).round(2)

print("\nDetailed Regional Statistics:")
print(detailed_stats)

# ============================================================================
# PART 7: VISUALIZATION (Optional - requires matplotlib)
# ============================================================================

try:
    print("\n\n7. CREATING VISUALIZATIONS")
    print("-" * 40)
    
    # Create a simple bar chart
    plt.figure(figsize=(12, 8))
    
    # Plot 1: Total sales by region
    plt.subplot(2, 2, 1)
    region_totals = merged_df.groupby('region')['amount'].sum()
    region_totals.plot(kind='bar', color='skyblue')
    plt.title('Total Sales by Region')
    plt.ylabel('Total Amount')
    
    # Plot 2: Average sales by category
    plt.subplot(2, 2, 2)
    category_avg = merged_df.groupby('category')['amount'].mean()
    category_avg.plot(kind='pie', autopct='%1.1f%%')
    plt.title('Average Sales by Category')
    
    # Plot 3: Sales distribution
    plt.subplot(2, 2, 3)
    plt.hist(merged_df['amount'], bins=10, alpha=0.7, color='lightgreen')
    plt.title('Sales Amount Distribution')
    plt.xlabel('Amount')
    plt.ylabel('Frequency')
    
    # Plot 4: Age vs Sales scatter
    plt.subplot(2, 2, 4)
    customer_avg = merged_df.groupby(['customer_id', 'age'])['amount'].mean().reset_index()
    plt.scatter(customer_avg['age'], customer_avg['amount'], alpha=0.6)
    plt.title('Age vs Average Sales')
    plt.xlabel('Age')
    plt.ylabel('Average Sales Amount')
    
    plt.tight_layout()
    plt.savefig('sales_analysis.png')
    print("Visualization saved as 'sales_analysis.png'")
    
except ImportError:
    print("Matplotlib not available for visualization")

# ============================================================================
# PART 8: EXPORTING RESULTS
# ============================================================================

print("\n\n8. EXPORTING RESULTS")
print("-" * 40)

# Export aggregated data to CSV
region_sales.to_csv('region_sales_summary.csv')
merged_df.to_csv('merged_complete_data.csv', index=False)

print("Exported files:")
print("- region_sales_summary.csv")
print("- merged_complete_data.csv")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n\n=== SUMMARY ===")
print("✓ Loaded and merged two CSV files")
print("✓ Performed groupby operations with multiple aggregations")
print("✓ Demonstrated concatenation")
print("✓ Solved system of equations using matrices")
print("✓ Created pivot tables and advanced analytics")
print("✓ Generated visualizations")
print("✓ Exported results to new CSV files")

print(f"\nFinal merged dataset has {len(merged_df)} records")
print(f"Original sales records: {len(sales_df)}")
print(f"Unique customers: {merged_df['customer_id'].nunique()}")
print(f"Total sales amount: ${merged_df['amount'].sum():,.2f}")