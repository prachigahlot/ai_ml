# lists_practice.py
print("=== LISTS PRACTICE ===")

# 1. Creating lists
fruits = ["apple", "banana", "orange", "grape"]
numbers = [1, 2, 3, 4, 5]
mixed = ["hello", 42, 3.14, True]

print("Fruits:", fruits)
print("Numbers:", numbers)
print("Mixed:", mixed)

# 2. Accessing elements
print("\n=== ACCESSING ELEMENTS ===")
print("First fruit:", fruits[0])
print("Last fruit:", fruits[-1])
print("First two fruits:", fruits[0:2])

# 3. Modifying lists
print("\n=== MODIFYING LISTS ===")
fruits[1] = "blueberry"
print("After changing index 1:", fruits)

fruits.append("mango")
print("After appending mango:", fruits)

fruits.insert(1, "kiwi")
print("After inserting kiwi at position 1:", fruits)

fruits.remove("orange")
print("After removing orange:", fruits)

popped = fruits.pop()
print("After popping last item:", fruits)
print("Popped item was:", popped)

# 4. List methods
print("\n=== LIST METHODS ===")
shopping_list = ["milk", "eggs", "bread"]
print("Original shopping list:", shopping_list)

shopping_list.append("butter")
print("After adding butter:", shopping_list)

shopping_list.extend(["cheese", "yogurt"])
print("After extending:", shopping_list)

shopping_list.remove("eggs")
print("After removing eggs:", shopping_list)

print("Length of list:", len(shopping_list))
print("Is 'milk' in list?", "milk" in shopping_list)

# 5. Sorting
numbers = [3, 1, 4, 1, 5, 9, 2]
print("\nOriginal numbers:", numbers)
numbers.sort()
print("Sorted numbers:", numbers)

print("\n=== PRACTICE COMPLETE ===")