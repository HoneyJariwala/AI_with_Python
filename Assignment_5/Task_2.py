import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Loading the data from csv file:
df = pd.read_csv('50_Startups.csv')

#It contains many columns now from here we are analysing the suitable independent variables:
print(df.head())
print(df.info())
print(df.corr(numeric_only=True))

#HeatMap
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.show()
#-----------------------------------------------------------------------------------------------------------
#Checking linear relationship of R&D_Spend and Marketing_spend with profit which is target value.
plt.subplot(1,2,1)
plt.scatter(df["R&D Spend"], df["Profit"], color="blue", alpha=0.6)
plt.xlabel("R&D_Spend")
plt.ylabel("Profit")
plt.title("R&D_Spend vs. Profit")

plt.subplot(1,2,2)
plt.scatter(df["Marketing Spend"], df["Profit"], color="green", alpha=0.6)
plt.xlabel("Marketing_Spend")
plt.ylabel("Profit")
plt.title("Marketing_Spend vs. Profit")
plt.show()
#----------------------------------------------------------------------------------------------------------------
# Feature and target selection
X = pd.DataFrame(df[['R&D Spend', 'Marketing Spend']], columns=['R&D Spend', 'Marketing Spend'])
y = df["Profit"]

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

print("MSE:", mse)
print("RMSE:", rmse)
print("R^2:", r2_score(y, y_pred))

#Here RMSE is 8881.88 and R^2 is 0.95 it shows that the prediction is good with these features.
#------------------------------------------------------------------------------------------------------------------
## Training & testing (80% train, 20% test)

X_train, X_test, y_train, y_test = train_test_split( X, y, random_state=5, test_size=0.2)
lm = LinearRegression()
lm.fit(X_train, y_train)
y_train_predict = lm.predict(X_train)
rmse = np.sqrt(mean_squared_error(y_train, y_train_predict))
r2 = r2_score(y_train, y_train_predict)
print(f"RMSE: {rmse}, R2 = {r2}")

y_test_predict = lm.predict(X_test)
rmse_test = np.sqrt(mean_squared_error(y_test, y_test_predict))
r2_test = r2_score(y_test, y_test_predict)
print(f"RMSE: {rmse_test}, R2 = {r2_test}")

'''Training:
- RMSE ~9359
- R² ~0.944

Testing:
- RMSE ~7074
- R² ~0.968

Training and Testing seems to be good and R^2 is closer to 1 which means closer to the target values.
R&D seems to be the most predictor in the profit where Marketing adds more value to the prediction. '''