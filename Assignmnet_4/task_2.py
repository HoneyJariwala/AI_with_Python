import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from sklearn.metrics import r2_score, mean_squared_error

data = pd.read_csv("weight-height(1).csv")
X = data[["Height"]].values
y = data["Weight"].values
X = X.reshape(-1,1)
n = X.size
plt.scatter(X, y)
plt.show()

# From the scatter plot, I can see that as height increases, weight also tends to increase.
# It looks like a straight-line graph, so linear regression is appropriate according to me.

regr = LinearRegression()
regr.fit(X, y)
y_pred = regr.predict(X)

plt.scatter(X, y)
plt.plot(X, y_pred, color='red')
plt.xlabel("Height")
plt.ylabel("Weight")
plt.title("Linear Regression")
plt.show()

rmse = np.sqrt(mean_squared_error(y, y_pred))
r2 = r2_score(y, y_pred)
print(rmse)
print(r2)

# RMSE = It tells us about the error between the actual weights and the predicted weights on an average.
#        if the value of RMSE is smaller it is more likely to closer to the actual real data and has less errors
#        in predictions.
#        Here, RMSE's value is close to 13 and accurately 12.25 which means the data has error in about 13 units
#        of weights because the weight of a person varies due to height and this is moderate error.

# R-square = It the total number of variations in weight due to height. So if the value of R-square is close to 1
#            it means if the height of a person increases the weight also increases it shows the positive and good
#            relation between height and weight. If the value is close to 0 height of person says nothing about weight
#            and shows like no relation
#            Here, R-square is 0.85 which is very close to 1 and only 0.15 means around 85% of the height of the person
#            is positively related to the weight.

# Conclusion = Hence, most of the points are near to the red line in the graph which is in the middle showing
#              regression model fits this trend.