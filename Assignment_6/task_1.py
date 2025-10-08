import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

''' First '''
df = pd.read_csv("bank.csv", delimiter=";")
print(df.head())
print(df.info())

''' Second '''
# Creating a new dataframe 'df2'
df2 = pd.DataFrame(df[['y', 'job', 'marital', 'default', 'housing', 'poutcome']], columns=['y', 'job', 'marital', 'default', 'housing', 'poutcome'])
print(df2.head())


''' Third '''
# Using pd.get_dummies for dummy dataframe
df3 = pd.get_dummies(df2,columns=['job','marital','default','housing','poutcome'])
print(df3.head())

''' Fourth '''
# Plot correlation heatmap
plt.figure(figsize=(15,12))
sns.heatmap(df3.corr(numeric_only=True), annot=True)
plt.show()
df3['y'] = df3['y'].map({'no': 0, 'yes': 1})
''' Fifth '''
X = df3.drop(columns=['y'])
y = df3['y']



''' Sixth '''
# Using 75% of data for training and 25% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)


'''Seventh'''
# Create logistic regression model
lr = LogisticRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

metrics.ConfusionMatrixDisplay.from_estimator(lr,X_test,y_test)
plt.show()
cnf_matrix = metrics.confusion_matrix(y_test, y_pred)
print(cnf_matrix)

print("Accuracy for Logistic Regression: ", metrics.accuracy_score(y_test, y_pred))
print("Precision for Logistic Regression::", metrics.precision_score(y_test, y_pred))
print("Recall for Logistic Regression::", metrics.recall_score(y_test, y_pred))


'''Eight'''
# Create KNN model with 3 neighbors
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
classifier = KNeighborsClassifier(n_neighbors=3)
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)

# Display confusion matrix for KNN
metrics.ConfusionMatrixDisplay.from_estimator(classifier,X_test, y_test)
plt.show()

# Print accuracy, precision, recall for KNN
print("Accuracy for KNN (k=3):", metrics.accuracy_score(y_test, y_pred))
print("Precision for KNN (k=3):", metrics.precision_score(y_test, y_pred))
print("Recall for KNN (k=3):", metrics.recall_score(y_test, y_pred))


'''Nine'''
error = []
for k in range(1, 20): # Trying k from 1 to 19
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    error.append(np.mean(y_pred != y_test))
plt.plot(range(1, 20), error, marker="o", markersize=10)
plt.xlabel('k')
plt.ylabel('Mean error')
plt.show()


'''Tenth'''

'''Compares Logistic Regression and K-Nearest Neighbors models for predicting whether a customer subscribes or not.
   Logistic Regression performed slightly better in overall accuracy and precision.Both models were able to 
   identify only a few of the customers who actually subscribed, so the recall is low.This is because
   the dataset has many more ‘no’ cases than ‘yes’ cases, making it difficult for the models to predict all the positive 
   cases.'''