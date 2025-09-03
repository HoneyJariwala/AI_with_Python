def main():
    while True:
        print("Letters should be not less than 10 characters.")
        print("To quit write 'quit' ")
        user = input("Write something: ").lower()
        if tester(user) == "quit":
            break

def tester(user):
    if user == "quit":
        return "quit"
    elif len(user) < 10:
        print("That's too short")
    else:
        print(f"You Entered : {user}")
main()


