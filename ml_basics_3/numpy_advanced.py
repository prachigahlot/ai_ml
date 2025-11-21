import numpy as np

def main():
    print("=== NumPy Advanced Operations ===\n")
    
    # 1. RESHAPING
    print("1. ARRAY RESHAPING")
    print("-" * 30)
    
    arr = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    print(f"Original array: {arr}")
    print(f"Shape: {arr.shape}")
    
    # Reshape examples
    reshaped_2x6 = arr.reshape(2, 6)
    reshaped_3x4 = arr.reshape(3, 4)
    reshaped_2x2x3 = arr.reshape(2, 2, 3)
    
    print(f"\nReshaped to 2x6:\n{reshaped_2x6}")
    print(f"\nReshaped to 3x4:\n{reshaped_3x4}")
    print(f"\nReshaped to 2x2x3:\n{reshaped_2x2x3}")
    
    # 2. BROADCASTING
    print("\n\n2. BROADCASTING")
    print("-" * 30)
    
    # Scalar broadcasting
    matrix = np.array([[1, 2, 3], [4, 5, 6]])
    print(f"Original matrix:\n{matrix}")
    print(f"\nMatrix + 10:\n{matrix + 10}")
    print(f"\nMatrix * 2:\n{matrix * 2}")
    
    # Array broadcasting
    a = np.array([[1, 2, 3]])  # 1x3
    b = np.array([[1], [2], [3]])  # 3x1
    print(f"\nArray A (1x3):\n{a}")
    print(f"Array B (3x1):\n{b}")
    print(f"A + B:\n{a + b}")
    
    # 3. MATRIX OPERATIONS
    print("\n\n3. MATRIX OPERATIONS")
    print("-" * 30)
    
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    
    print(f"Matrix A:\n{A}")
    print(f"Matrix B:\n{B}")
    
    # Basic operations
    print(f"\nA + B (addition):\n{A + B}")
    print(f"\nA * B (element-wise):\n{A * B}")
    print(f"\nA @ B (matrix multiplication):\n{A @ B}")
    print(f"\nnp.dot(A, B):\n{np.dot(A, B)}")
    
    # 4. TRANSPOSE
    print("\n\n4. MATRIX TRANSPOSE")
    print("-" * 30)
    
    matrix = np.array([[1, 2, 3], [4, 5, 6]])
    print(f"Original:\n{matrix}")
    print(f"Shape: {matrix.shape}")
    print(f"\nTranspose:\n{matrix.T}")
    print(f"Shape: {matrix.T.shape}")
    
    # 5. IDENTITY MATRIX
    print("\n\n5. IDENTITY MATRIX")
    print("-" * 30)
    
    for size in [2, 3, 4]:
        identity = np.eye(size)
        print(f"\n{size}x{size} Identity:\n{identity}")
    
    # Identity property demonstration
    test_matrix = np.array([[2, 3], [1, 4]])
    identity_2x2 = np.eye(2)
    result = test_matrix @ identity_2x2
    print(f"\nMatrix @ Identity:\n{test_matrix} @ \n{identity_2x2} = \n{result}")
    
    # 6. MATRIX INVERSE
    print("\n\n6. MATRIX INVERSE")
    print("-" * 30)
    
    # Invertible matrix
    invertible = np.array([[4, 7], [2, 6]])
    print(f"Invertible matrix:\n{invertible}")
    
    try:
        inverse = np.linalg.inv(invertible)
        print(f"\nInverse:\n{inverse}")
        
        # Verify
        verification = invertible @ inverse
        print(f"\nVerification (should be identity):\n{verification}")
    except np.linalg.LinAlgError:
        print("Matrix is not invertible")
    
    # Non-invertible matrix
    non_invertible = np.array([[1, 2], [2, 4]])
    print(f"\nNon-invertible matrix:\n{non_invertible}")
    
    try:
        np.linalg.inv(non_invertible)
    except np.linalg.LinAlgError as e:
        print(f"Cannot invert: {e}")
    
    # 7. PRACTICAL EXAMPLE: SOLVING LINEAR EQUATIONS
    print("\n\n7. SOLVING LINEAR EQUATIONS")
    print("-" * 30)
    
    # System: 2x + 3y = 8
    #          x + 2y = 5
    coefficients = np.array([[2, 3], [1, 2]])
    constants = np.array([8, 5])
    
    print(f"Coefficient matrix:\n{coefficients}")
    print(f"Constants: {constants}")
    
    # Solution: x = A⁻¹ × b
    solution = np.linalg.inv(coefficients) @ constants
    print(f"\nSolution: x = {solution[0]:.1f}, y = {solution[1]:.1f}")
    
    # Verify
    verification = coefficients @ solution
    print(f"Verification: {verification} (should equal {constants})")

if __name__ == "__main__":
    main()