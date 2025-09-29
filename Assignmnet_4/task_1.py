import matplotlib.pyplot as plt
import numpy as np
import random
values = [500,1000,2000,5000,10000,15000,20000,50000,1000000]
for n in values:
    dice1 = np.random.randint(1,7,n)
    dice2 = np.random.randint(1,7,n)
    s = dice1 + dice2

h,h2 = np.histogram(s,range(2,14))
plt.bar(h2[:-1],h/n)
plt.xlabel('sum of dices')
plt.ylabel('probability')
plt.title('histogram of sum of dices')
plt.show()

#4). If we roll the two dices, the result is not very accurate. Because the sum of two dice might show some result
#   that you get only when you are lucky like 12 (dice1 [6] + dice2 [6]) and 2 (dice1 [1] + dice2 [1]).And if it
#   appears in the time of 500 times you have to roll the dice the average of sum of two dice is not very accurate
#   to get the accuracy in your graph large number of data is important, and it will show the truth value nearest
#   to the target value.

#5). As I mentioned for getting an average value you need more number data cause small number of rolls = messy results,
#    big number of rolls = results is more accurate and close to the target value. Large data removes the mistakes and
#    unexpected value shown up in the small number of data and shows the initial extreme results.The overall meaning of
#    regression to the mean is "back towards the expected value" as we are doing so with the sum of dice throwing
#    multiple times to get accurate value.