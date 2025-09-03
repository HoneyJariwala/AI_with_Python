print("Grocery Shopping List")
grocery = []
while True:
    print("1. Add Item  2. Remove Item  3. Quit")
    user = int(input("Choose an option from the menu: "))
    if user == 1:
        user = input("Enter Item Name: ").lower()
        grocery.append(user)
    elif user == 2:
        print(f"There are {len(grocery)} items in the shopping list.")
        for i in grocery:
            print(i)
        index = int(input("which item would you like to remove? "))
        if 0 <= index < len(grocery):
            del grocery[index]
            print("Item Removed")
        else:
            print("Not found")
    elif user == 3:
        break
    else:
        print("Invalid Input")
print("The following Items in the list are: ")
for i in grocery:
    print(i)

