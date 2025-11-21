# dictionaries_practice.py
print("=== DICTIONARIES PRACTICE ===")

# 1. Creating dictionaries
student = {
    "name": "Alice",
    "age": 20,
    "major": "Computer Science",
    "grades": [85, 92, 78]
}

print("Student dictionary:", student)

# 2. Accessing values
print("\n=== ACCESSING VALUES ===")
print("Name:", student["name"])
print("Age:", student.get("age"))

# 3. Adding/updating
print("\n=== ADDING/UPDATING ===")
student["year"] = "Junior"
print("After adding year:", student)

student["age"] = 21
print("After updating age:", student)

# 4. Removing
print("\n=== REMOVING ===")
removed_grades = student.pop("grades")
print("After removing grades:", student)
print("Removed grades:", removed_grades)

# 5. Checking existence
print("\n=== CHECKING EXISTENCE ===")
print("Is 'name' in student?", "name" in student)
print("Is 'address' in student?", "address" in student)

# 6. Real-world example - Phone Book
print("\n=== PHONE BOOK EXAMPLE ===")
phone_book = {
    "Alice": "555-1234",
    "Bob": "555-5678", 
    "Charlie": "555-9012"
}

# Add new contact
phone_book["Diana"] = "555-3456"

# Print all contacts
print("Phone Book:")
for name, number in phone_book.items():
    print(f"  {name}: {number}")

# Look up specific number
lookup_name = "Bob"
if lookup_name in phone_book:
    print(f"\n{lookup_name}'s number: {phone_book[lookup_name]}")
else:
    print(f"\n{lookup_name} not found in phone book")

print("\n=== PRACTICE COMPLETE ===")