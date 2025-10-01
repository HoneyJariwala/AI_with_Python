import matplotlib.pyplot as plt
import pandas as pd
from sklearn import linear_model
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

#Loading the dataset:
df = pd.read_csv("Auto.csv")
print(df.head())
print(df.info())

#Independent and dependent variables:
X = df[['cylinders','displacement','horsepower','weight','acceleration','year']]
y = df['mpg']
print(X,y)
#------------------------------------------------------------------------------------------------------------
''' RIDGE REGRESSION'''

# Split dataset into training and testing:
X_train, X_test, y_train, y_test = train_test_split( X, y, random_state=5, test_size=0.2)

# Alpha values to test for Ridge regularization
alphas = np.linspace(0.001, 120, 800)
#print(alphas)
r2values= []

#testing multiple alphas to find which R^2 is best.
for alp in alphas:
    rr = Ridge(alpha=alp)
    rr.fit(X_train, y_train)
    r2_test = r2_score(y_test, rr.predict(X_test))
    r2values.append(r2_test)

# plot R^2 and Alphas:
plt.plot(alphas, r2values)
plt.show()

#find best R^2 and Alpha.
best_r2 = max(r2values)
print(best_r2)
idx = r2values.index(best_r2)
best_apl = alphas[idx]
print(f"Best R2 = {best_r2}, Best alpha = {best_apl}")

'''Best R² = 0.7706, Best alpha = 2.0 
It means alpha provides the bet balance between bias and variance for this data.
Ridge regression performs well even for higher alpha values as it shrinks coefficients but doesn't zero them.'''

#------------------------------------------------------------------------------------------------------------------
'''LASSO REGRESSION'''

## Split dataset into training and testing:
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=101)

# Alpha values to test for Lasso
lasso_alphas = [0.1,0.2,0.3,0.4,0.5,1,2,3,4,5,6,7,8]
#Smaller alpha → less shrinkage, larger alpha → more coefficients become zero.
scores = []

# We test multiple alphas to find the best R².

for alpha in lasso_alphas:
    lasso = linear_model.Lasso(alpha=alpha)
    lasso.fit(X_train, y_train)
    sc = lasso.score(X_test, y_test)
    scores.append(sc)
plt.plot(lasso_alphas, scores)
plt.show()
lasso_best_r2 = max(scores)
idx = scores.index(lasso_best_r2)
lasso_best_apl = lasso_alphas[idx]
print(f"Best Lasso R2 = {lasso_best_r2}, Best Lasso alpha = {lasso_best_apl}")


'''Best R² = 0.7706, Best alpha = 2.0 
It gives slightly better performance than Ridge because it shrinks down to zero which coefficient does not affect
Lasso regression cuts out the coefficients to zero which is less important for the better performance '''