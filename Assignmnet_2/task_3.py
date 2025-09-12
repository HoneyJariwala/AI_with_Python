import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df = pd.read_csv("weight-height.csv")
length = df["Height"]
weight = df["Weight"]
length_cm = length * 2.54
weight_kg = weight * 0.453592
length_mean = np.mean(length_cm)
weight_mean = np.mean(weight_kg)
plt.title('Histogram Graph')
plt.xlabel('Height')
plt.ylabel('Frequency')
plt.hist(length_cm, edgecolor='black')
plt.show()