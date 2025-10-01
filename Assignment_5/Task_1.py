import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Loading dataset
data = load_diabetes(as_frame=True)
print(data.keys())
print(data.DESCR)
df = data['frame']
print(df)
plt.hist(df["target"], 25)
plt.xlabel("target")
plt.show()
sns.heatmap(data=df.corr().round(2), annot=True)
plt.show()

# subploting to understand the relation between (bmi & target) and (s5 & target)
plt.subplot(1, 2, 1)
plt.scatter(df["bmi"], df["target"], color="blue", alpha=0.6)
plt.xlabel("BMI")
plt.ylabel("Target")
plt.title("BMI & Target")

plt.subplot(1, 2, 2)
plt.scatter(df["s5"], df["target"], color="green", alpha=0.6)
plt.xlabel("S5")
plt.ylabel("Target")
plt.title("S5 & Target")
plt.show()
# -------------------------------------------------------------------------------------------------------------
# Initial variables: bmi and s5
X = pd.DataFrame(df[['bmi', 's5']], columns=['bmi', 's5'])
y = df["target"]

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

print("MSE:", mse)
print("RMSE:", rmse)
print("R^2:", r2_score(y, y_pred))
# --------------------------------------------------------------------------------------------------
# Training and Testing the data set:
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=5, test_size=0.2)
lm = LinearRegression()
lm.fit(X_train, y_train)
y_train_predict = lm.predict(X_train)
rmse = np.sqrt(mean_squared_error(y_train, y_train_predict))
r2 = r2_score(y_train, y_train_predict)
print(f"RMSE for training: {rmse}, R2 = {r2}")

y_test_predict = lm.predict(X_test)
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_predict))
r2_test = r2_score(y_test, y_test_predict)
print(f"RMSE for testing: {rmse_test}, R2 = {r2_test}")

# -------------------------------------------------------------------------------------------------------------------
# -------------------------------------------------------------------------------------------------------------------
# Adding one more value:

plt.scatter(df["bp"], df["target"], color="green", alpha=0.6)
plt.xlabel("bp")
plt.ylabel("Target")
plt.title("bp & Target")
plt.show()

# -------------------------------------------------------------------------------------------------------------------
# Adding one new variables: 'bp'
X_2 = pd.DataFrame(df[['bmi', 's5', 'bp']], columns=['bmi', 's5', 'bp'])
y_2 = df["target"]

model_2 = LinearRegression()
model_2.fit(X_2, y_2)

y_pred_2 = model_2.predict(X_2)
mse_2 = mean_squared_error(y_2, y_pred_2)
rmse_2 = np.sqrt(mse_2)

print("MSE for new predicted value:", mse_2)
print("RMSE for new predicted value:", rmse_2)
print("R^2 for new predicted value:", r2_score(y_2, y_pred_2))
# --------------------------------------------------------------------------------------------------------------------
# Training and Testing the data set with new variable :

X_train_2, X_test_2, y_train, y_test = train_test_split(X_2, y_2, random_state=5, test_size=0.2)
lm = LinearRegression()
lm.fit(X_train_2, y_train)
y_train_predict = lm.predict(X_train_2)
rmse_2 = np.sqrt(mean_squared_error(y_train, y_train_predict))
r2_2 = r2_score(y_train, y_train_predict)
print(f"RMSE for training new value: {rmse_2}, R2 = {r2_2}")

y_test_predict = lm.predict(X_test_2)
rmse_test_2 = np.sqrt(mean_squared_error(y_test, y_test_predict))
r2_test_2 = r2_score(y_test, y_test_predict)
print(f"RMSE for testing new value: {rmse_test_2}, R2 = {r2_test_2}")

# ---------------------------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------------------------
# Adding more values:

X_all = pd.DataFrame(df[['bmi', 's5', 'bp', 's1', 's2', 's3', 's4']],
                     columns=['bmi', 's5', 'bp', 's1', 's2', 's3', 's4'])
y_all = df["target"]

model = LinearRegression()
model.fit(X_all, y_all)

y_pred = model.predict(X_all)
mse_all = mean_squared_error(y_all, y_pred)
rmse_all = np.sqrt(mse_all)

print("MSE for all values:", mse_all)
print("RMSE for all values:", rmse_all)
print("R^2 for all values:", r2_score(y_all, y_pred))
# --------------------------------------------------------------------------------------------------------------------
# Training and Testing the data set with all variables :

X_train_all, X_test_all, y_train, y_test = train_test_split(X_all, y_all, random_state=5, test_size=0.2)
lm = LinearRegression()
lm.fit(X_train_all, y_train)
y_train_predict = lm.predict(X_train_all)
rmse_all = np.sqrt(mean_squared_error(y_train, y_train_predict))
r2_all = r2_score(y_train, y_train_predict)
print(f"RMSE for all training values: {rmse_all}, R2 = {r2_all}")

y_test_predict = lm.predict(X_test_all)
rmse_test_all = np.sqrt(mean_squared_error(y_test, y_test_predict))
r2_test_all = r2_score(y_test, y_test_predict)
print(f"RMSE for all testing values: {rmse_test_all}, R2 = {r2_test_all}")

# ---------------------------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------------------------
'''
A).Next variable I added is "bp" because after "bmi" and "s5" bp is highly correlated with the target values.

B).By adding up the new variable it helped to predict the more accurate data closer to the target. Moreover, RMSE & R^2 
   both improved by adding "bp" compared to the only models "bmi" & "s5".

   Compared to the previous model the value of RMSE is decreased which means errors reduced and moving towards the 
   target and same goes to R^2 the value is increased and come slightly closer to the 1.

D). By adding up the even more values in the model it really helps in the performance of the model but here the issue 
    arises that which variable is highly correlated to the target, therefore it makes difficult to understand it.

    Hence, it increases the performance of the working model by adding up the more values in the model RMSE further
    reduced and R^2 increased.'''