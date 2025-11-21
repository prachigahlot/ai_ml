# file_handling_practice.py
import csv
import json
import os

print("=== FILE HANDLING PRACTICE ===")

# 1. Basic text file operations
print("\n=== TEXT FILES ===")

# Writing to a file
print("Writing to example.txt...")
with open("example.txt", "w") as file:
    file.write("Hello, World!\n")
    file.write("This is line 2.\n")
    file.write("This is line 3.\n")

# Reading entire file
print("\nReading entire file:")
with open("example.txt", "r") as file:
    content = file.read()
    print(content)

# Reading line by line
print("Reading line by line:")
with open("example.txt", "r") as file:
    for line_num, line in enumerate(file, 1):
        print(f"Line {line_num}: {line.strip()}")

# 2. CSV Files
print("\n=== CSV FILES ===")

# First, let's create a CSV file
print("Creating students.csv...")
with open('students.csv', 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['name', 'age', 'grade', 'subject'])
    writer.writerow(['Alice', '20', '85', 'Math'])
    writer.writerow(['Bob', '21', '92', 'Science'])
    writer.writerow(['Charlie', '19', '78', 'History'])

# Reading CSV with DictReader (recommended)
print("\nReading students.csv with DictReader:")
with open('students.csv', 'r') as file:
    reader = csv.DictReader(file)
    for row in reader:
        print(f"{row['name']} is {row['age']} years old, got {row['grade']} in {row['subject']}")

# 3. JSON Files
print("\n=== JSON FILES ===")

# Creating JSON data
app_data = {
    "app_name": "My Application",
    "version": "1.0.0",
    "settings": {
        "theme": "dark",
        "language": "en"
    },
    "users": ["Alice", "Bob", "Charlie"]
}

# Writing JSON to file
print("Writing to config.json...")
with open('config.json', 'w') as file:
    json.dump(app_data, file, indent=4)

# Reading JSON from file
print("\nReading from config.json:")
with open('config.json', 'r') as file:
    loaded_data = json.load(file)

print(f"App name: {loaded_data['app_name']}")
print(f"Version: {loaded_data['version']}")
print(f"Theme: {loaded_data['settings']['theme']}")
print(f"Users: {', '.join(loaded_data['users'])}")

print("\n=== PRACTICE COMPLETE ===")
print("Check your folder for the created files: example.txt, students.csv, config.json")