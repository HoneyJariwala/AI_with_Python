import matplotlib.pyplot as plt
import numpy as np
x = np.linspace(0, 10, 100)
y1 = 2*x + 1
y2 = 2*x + 2
y3 = 2*x + 3
plt.plot(x, y1, color='red')
plt.plot(x, y2, color='blue')
plt.plot(x, y3, color='green')
plt.title('Line Plot')
plt.xlabel('x axis')
plt.ylabel('y axis')
plt.show()