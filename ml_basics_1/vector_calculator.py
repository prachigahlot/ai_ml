import numpy as np
import math

class VectorCalculator:
    def __init__(self):
        self.vectors = {}
    
    def create_vector(self, name, values):
        """
        Create a vector from a list of values
        """
        try:
            vector = np.array(values, dtype=float)
            self.vectors[name] = vector
            print(f"Vector '{name}' created: {vector}")
            return vector
        except ValueError as e:
            print(f"Error: Please enter valid numbers. {e}")
            return None
    
    def dot_product(self, vec1_name, vec2_name):
        """
        Calculate dot product of two vectors
        Geometric meaning: a · b = |a||b|cos(θ)
        """
        if vec1_name not in self.vectors or vec2_name not in self.vectors:
            print("Error: One or both vectors not found")
            return None
        
        vec1 = self.vectors[vec1_name]
        vec2 = self.vectors[vec2_name]
        
        if vec1.shape != vec2.shape:
            print("Error: Vectors must have same dimensions")
            return None
        
        result = np.dot(vec1, vec2)
        print(f"Dot product {vec1_name} · {vec2_name} = {result}")
        
        # Geometric interpretation
        mag1 = self.vector_norm(vec1_name)
        mag2 = self.vector_norm(vec2_name)
        
        if mag1 != 0 and mag2 != 0:
            cosine_angle = result / (mag1 * mag2)
            angle_rad = math.acos(max(min(cosine_angle, 1), -1))  # Clamp to avoid numerical errors
            angle_deg = math.degrees(angle_rad)
            print(f"Angle between vectors: {angle_deg:.2f}°")
            
            if result == 0:
                print("The vectors are orthogonal (perpendicular)")
            elif cosine_angle > 0.9:
                print("The vectors are pointing in similar directions")
            elif cosine_angle < -0.9:
                print("The vectors are pointing in opposite directions")
        
        return result
    
    def vector_norm(self, vec_name, norm_type=2):
        """
        Calculate vector norm (magnitude)
        - L2 norm (default): Euclidean distance √(x₁² + x₂² + ...)
        - L1 norm: |x₁| + |x₂| + ...
        """
        if vec_name not in self.vectors:
            print("Error: Vector not found")
            return None
        
        vector = self.vectors[vec_name]
        
        if norm_type == 1:
            norm = np.linalg.norm(vector, 1)
            print(f"L1 norm (Manhattan) of {vec_name}: {norm:.4f}")
        elif norm_type == 2:
            norm = np.linalg.norm(vector, 2)
            print(f"L2 norm (Euclidean) of {vec_name}: {norm:.4f}")
        else:
            norm = np.linalg.norm(vector, norm_type)
            print(f"L{norm_type} norm of {vec_name}: {norm:.4f}")
        
        return norm
    
    def vector_addition(self, vec1_name, vec2_name, result_name):
        """
        Add two vectors
        """
        if vec1_name not in self.vectors or vec2_name not in self.vectors:
            print("Error: One or both vectors not found")
            return None
        
        vec1 = self.vectors[vec1_name]
        vec2 = self.vectors[vec2_name]
        
        if vec1.shape != vec2.shape:
            print("Error: Vectors must have same dimensions")
            return None
        
        result = vec1 + vec2
        self.vectors[result_name] = result
        print(f"Vector addition: {vec1_name} + {vec2_name} = {result_name}: {result}")
        return result
    
    def scalar_multiplication(self, vec_name, scalar, result_name):
        """
        Multiply vector by scalar
        """
        if vec_name not in self.vectors:
            print("Error: Vector not found")
            return None
        
        result = scalar * self.vectors[vec_name]
        self.vectors[result_name] = result
        print(f"Scalar multiplication: {scalar} * {vec_name} = {result_name}: {result}")
        return result
    
    def vector_projection(self, vec1_name, vec2_name, result_name):
        """
        Project vector1 onto vector2
        projₐb = (a·b / |b|²) * b
        """
        if vec1_name not in self.vectors or vec2_name not in self.vectors:
            print("Error: One or both vectors not found")
            return None
        
        a = self.vectors[vec1_name]
        b = self.vectors[vec2_name]
        
        if a.shape != b.shape:
            print("Error: Vectors must have same dimensions")
            return None
        
        # Projection formula: (a·b / b·b) * b
        dot_ab = np.dot(a, b)
        dot_bb = np.dot(b, b)
        
        if dot_bb == 0:
            print("Error: Cannot project onto zero vector")
            return None
        
        projection = (dot_ab / dot_bb) * b
        self.vectors[result_name] = projection
        
        print(f"Projection of {vec1_name} onto {vec2_name} = {result_name}: {projection}")
        
        # Calculate projection magnitude and component
        projection_magnitude = np.linalg.norm(projection)
        print(f"Magnitude of projection: {projection_magnitude:.4f}")
        
        return projection
    
    def cross_product(self, vec1_name, vec2_name, result_name):
        """
        Calculate cross product (3D vectors only)
        """
        if vec1_name not in self.vectors or vec2_name not in self.vectors:
            print("Error: One or both vectors not found")
            return None
        
        vec1 = self.vectors[vec1_name]
        vec2 = self.vectors[vec2_name]
        
        if vec1.shape != (3,) or vec2.shape != (3,):
            print("Error: Cross product requires 3D vectors")
            return None
        
        result = np.cross(vec1, vec2)
        self.vectors[result_name] = result
        
        print(f"Cross product {vec1_name} × {vec2_name} = {result_name}: {result}")
        
        # Geometric interpretation
        magnitude = np.linalg.norm(result)
        print(f"Magnitude of cross product: {magnitude:.4f}")
        print("This represents the area of the parallelogram spanned by the vectors")
        
        return result
    
    def list_vectors(self):
        """
        Display all stored vectors
        """
        if not self.vectors:
            print("No vectors stored")
            return
        
        print("\nStored Vectors:")
        for name, vector in self.vectors.items():
            print(f"  {name}: {vector} (shape: {vector.shape})")
    
    def delete_vector(self, vec_name):
        """
        Delete a vector
        """
        if vec_name in self.vectors:
            del self.vectors[vec_name]
            print(f"Vector '{vec_name}' deleted")
        else:
            print(f"Vector '{vec_name}' not found")

def main():
    calculator = VectorCalculator()
    
    print("=" * 60)
    print("           VECTOR CALCULATOR USING NUMPY")
    print("=" * 60)
    print("\nAvailable operations:")
    print("1. Create vector")
    print("2. Dot product")
    print("3. Vector norms")
    print("4. Vector addition")
    print("5. Scalar multiplication")
    print("6. Vector projection")
    print("7. Cross product (3D only)")
    print("8. List all vectors")
    print("9. Delete vector")
    print("0. Exit")
    
    while True:
        print("\n" + "-" * 40)
        choice = input("Enter your choice (0-9): ").strip()
        
        if choice == '0':
            print("Goodbye!")
            break
        
        elif choice == '1':
            name = input("Enter vector name: ").strip()
            values_str = input("Enter vector values (comma-separated): ").strip()
            try:
                values = [float(x.strip()) for x in values_str.split(',')]
                calculator.create_vector(name, values)
            except ValueError:
                print("Error: Please enter valid numbers separated by commas")
        
        elif choice == '2':
            vec1 = input("Enter first vector name: ").strip()
            vec2 = input("Enter second vector name: ").strip()
            calculator.dot_product(vec1, vec2)
        
        elif choice == '3':
            vec = input("Enter vector name: ").strip()
            try:
                norm_type = int(input("Enter norm type (1 for L1, 2 for L2): ").strip())
                calculator.vector_norm(vec, norm_type)
            except ValueError:
                print("Error: Please enter a valid integer for norm type")
        
        elif choice == '4':
            vec1 = input("Enter first vector name: ").strip()
            vec2 = input("Enter second vector name: ").strip()
            result = input("Enter result vector name: ").strip()
            calculator.vector_addition(vec1, vec2, result)
        
        elif choice == '5':
            vec = input("Enter vector name: ").strip()
            try:
                scalar = float(input("Enter scalar value: ").strip())
                result = input("Enter result vector name: ").strip()
                calculator.scalar_multiplication(vec, scalar, result)
            except ValueError:
                print("Error: Please enter a valid number for scalar")
        
        elif choice == '6':
            vec1 = input("Enter vector to project: ").strip()
            vec2 = input("Enter vector to project onto: ").strip()
            result = input("Enter result vector name: ").strip()
            calculator.vector_projection(vec1, vec2, result)
        
        elif choice == '7':
            vec1 = input("Enter first 3D vector name: ").strip()
            vec2 = input("Enter second 3D vector name: ").strip()
            result = input("Enter result vector name: ").strip()
            calculator.cross_product(vec1, vec2, result)
        
        elif choice == '8':
            calculator.list_vectors()
        
        elif choice == '9':
            vec = input("Enter vector name to delete: ").strip()
            calculator.delete_vector(vec)
        
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()