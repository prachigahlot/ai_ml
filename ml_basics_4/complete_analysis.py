# Create file: complete_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def complete_data_analysis():
    print("=== COMPLETE DATA ANALYSIS ===\n")
    
    # Create a more realistic dataset
    np.random.seed(42)
    n_employees = 100
    
    data = {
        'Employee_ID': range(1, n_employees + 1),
        'Age': np.random.randint(22, 60, n_employees),
        'Salary': np.random.randint(30000, 120000, n_employees),
        'Department': np.random.choice(['IT', 'HR', 'Finance', 'Marketing'], n_employees),
        'Experience': np.random.randint(0, 20, n_employees),
        'Performance_Score': np.random.randint(1, 11, n_employees)
    }
    
    df = pd.DataFrame(data)
    df.to_csv('company_data.csv', index=False)
    
    # 1. Load and explore
    print("1. LOADING AND EXPLORING DATA")
    print("First 10 rows:")
    print(df.head(10))
    
    print("\nDataset Info:")
    df.info()
    
    print("\nStatistical Summary:")
    print(df.describe())
    
    # 2. Filtering examples
    print("\n2. FILTERING EXAMPLES")
    
    # High performers in IT
    high_performers = df[(df['Department'] == 'IT') & (df['Performance_Score'] >= 8)]
    print("High performers in IT:")
    print(high_performers[['Employee_ID', 'Age', 'Salary', 'Performance_Score']])
    
    # Experienced employees with good salaries
    experienced = df[(df['Experience'] > 10) & (df['Salary'] > 70000)]
    print(f"\nExperienced high-earners: {len(experienced)} employees")
    
    # 3. Linear algebra on data
    print("\n3. LINEAR ALGEBRA APPLICATIONS")
    
    # Create correlation matrix
    numerical_data = df[['Age', 'Salary', 'Experience', 'Performance_Score']]
    correlation_matrix = numerical_data.corr()
    
    print("Correlation Matrix:")
    print(correlation_matrix)
    
    # Matrix properties
    print(f"\nRank of correlation matrix: {np.linalg.matrix_rank(correlation_matrix)}")
    print(f"Determinant: {np.linalg.det(correlation_matrix):.4f}")
    
    # 4. Insights
    print("\n4. KEY INSIGHTS")
    print(f"Total employees: {len(df)}")
    print(f"Average salary: ${df['Salary'].mean():.2f}")
    print(f"Department distribution:")
    print(df['Department'].value_counts())

if __name__ == "__main__":
    complete_data_analysis()