# Let's create a complete example file: pandas_basics.py
import pandas as pd
import numpy as np

# Create a sample CSV file first
def create_sample_data():
    data = {
        'Name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
        'Age': [25, 30, 35, 28, 32],
        'Salary': [50000, 60000, 70000, 55000, 65000],
        'Department': ['IT', 'HR', 'IT', 'Finance', 'HR'],
        'Experience': [2, 5, 8, 3, 6]
    }
    df = pd.DataFrame(data)
    df.to_csv('employee_data.csv', index=False)
    print("Sample CSV file created!")

create_sample_data()

# Now let's explore pandas functions
def pandas_demo():
    # 1. read_csv() - Reading data from CSV file
    print("=== Reading CSV File ===")
    df = pd.read_csv('employee_data.csv')
    print("Data loaded successfully!")
    print("\nFirst few rows:")
    print(df.head())
    
    # 2. info() - Get information about the dataframe
    print("\n=== DataFrame Info ===")
    df.info()
    
    # 3. describe() - Statistical summary
    print("\n=== Statistical Summary ===")
    print(df.describe())
    
    # 4. Filtering - Selecting specific data
    print("\n=== Filtering Examples ===")
    
    # Filter employees in IT department
    it_employees = df[df['Department'] == 'IT']
    print("IT Department Employees:")
    print(it_employees)
    
    # Filter employees with salary > 55000
    high_salary = df[df['Salary'] > 55000]
    print("\nEmployees with Salary > 55000:")
    print(high_salary)
    
    # Multiple conditions
    experienced_it = df[(df['Department'] == 'IT') & (df['Experience'] > 5)]
    print("\nExperienced IT employees (Exp > 5 years):")
    print(experienced_it)
    
    # Filter specific columns
    names_salaries = df[['Name', 'Salary']]
    print("\nOnly Names and Salaries:")
    print(names_salaries)

if __name__ == "__main__":
    pandas_demo()