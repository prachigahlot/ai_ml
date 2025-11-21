# Create another file: linear_algebra.py
import numpy as np

def linear_algebra_demo():
    print("=== LINEAR ALGEBA BASICS ===\n")
    
    # Create matrices
    print("1. Creating Matrices:")
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    
    print("Matrix A:")
    print(A)
    print("\nMatrix B:")
    print(B)
    
    # 1. Matrix Multiplication
    print("\n2. Matrix Multiplication:")
    result = np.dot(A, B)
    print("A × B =")
    print(result)
    
    # Step-by-step explanation:
    print("\nHow matrix multiplication works:")
    print("First row: (1×5 + 2×7, 1×6 + 2×8) = (5+14, 6+16) = (19, 22)")
    print("Second row: (3×5 + 4×7, 3×6 + 4×8) = (15+28, 18+32) = (43, 50)")
    
    # 2. Matrix Rank
    print("\n3. Matrix Rank:")
    rank_A = np.linalg.matrix_rank(A)
    print(f"Rank of matrix A: {rank_A}")
    
    # What is rank?
    print("\nWhat is Matrix Rank?")
    print("Rank = Maximum number of linearly independent rows/columns")
    print("Think of it as the 'dimensionality' of the matrix")
    
    # 3. Determinants
    print("\n4. Determinants:")
    det_A = np.linalg.det(A)
    print(f"Determinant of A: {det_A:.2f}")
    
    # What is determinant?
    print("\nWhat is Determinant?")
    print("For 2x2 matrix [[a,b],[c,d]]: determinant = a*d - b*c")
    print("For our matrix A: 1*4 - 2*3 = 4 - 6 = -2")
    print("Determinant tells us about:")
    print("- If matrix is invertible (non-zero determinant)")
    print("- Scaling factor of transformation")
    print("- Volume scaling in geometric transformations")

if __name__ == "__main__":
    linear_algebra_demo()