prices = [10,14,22,33,44,13,22,55,66,77]
total = 0
while True:
    user = int(input("Select product between 1 to 10 '0' is for quit:" ))
    if user == 0:
        break
    elif 1 <= user <= 10:
        amount = prices[user-1]
        total += amount
        print(f"Product: {user} Price: {amount}")
    else:
        print("Invalid input")
print(f"Total price: {total}")
payment = int(input("Payment: "))
change = payment - total
print(f"Change: {change}")
