# complete_example.py
import json
import csv

print("=== COMPLETE STUDENT MANAGEMENT SYSTEM ===")

def student_management_system():
    # Start with some students
    students = [
        {"name": "Alice", "age": 20, "grades": [85, 92, 78]},
        {"name": "Bob", "age": 21, "grades": [88, 79, 91]},
        {"name": "Charlie", "age": 19, "grades": [92, 85, 88]}
    ]
    
    print("Initial students:")
    for student in students:
        avg_grade = sum(student['grades']) / len(student['grades'])
        print(f"  - {student['name']}, Age: {student['age']}, Avg Grade: {avg_grade:.1f}")
    
    # Save to JSON
    print("\nSaving to students.json...")
    with open('students.json', 'w') as file:
        json.dump(students, file, indent=2)
    
    # Save to CSV
    print("Saving to students.csv...")
    with open('students.csv', 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Name', 'Age', 'Average Grade'])
        
        for student in students:
            avg_grade = sum(student['grades']) / len(student['grades'])
            writer.writerow([student['name'], student['age'], round(avg_grade, 2)])
    
    print("Files created successfully!")
    
    # Read and display JSON data
    print("\n--- Reading from students.json ---")
    with open('students.json', 'r') as file:
        loaded_students = json.load(file)
        for student in loaded_students:
            print(f"  {student['name']}, Age: {student['age']}, Grades: {student['grades']}")
    
    # Read and display CSV data
    print("\n--- Reading from students.csv ---")
    with open('students.csv', 'r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            print(f"  {row['Name']}, Age: {row['Age']}, Avg Grade: {row['Average Grade']}")

# Run the system
student_management_system()

print("\n=== SYSTEM COMPLETE ===")