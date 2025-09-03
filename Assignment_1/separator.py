def my_split(text, sep):
    sentence = []
    word = ""
    for i in text:
        if i == sep:
            sentence.append(word)
            word = ""
        else:
            word += i
    sentence.append(word)
    return sentence

def my_join(sentence, sep):
    result = ""
    for i in range(len(sentence)):
        result += sentence[i]
        if i < len(sentence) - 1:
            result += sep
    return result


user = input("Please write a sentence: ")
list_1 = my_split(user, " ")
print("Words are joined with commas:", my_join(list_1, ","))
for j in list_1:
    print(j)
