import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics

data = pd.read_csv('Breast-Cancer-Wisconsin.csv')

X = data.drop(columns=['id', 'diagnosis']).values
y = data['diagnosis'].values

# 1- Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=4,
    stratify=y
)

# 2- Standardization
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3- Training
Ks = 15
mean_acc = np.zeros((Ks-1))
std_acc = np.zeros((Ks-1))
for n in range(1, Ks):
    neigh = KNeighborsClassifier(n_neighbors=n).fit(X_train, y_train)
    predictions = neigh.predict(X_test)
    mean_acc[n-1] = metrics.accuracy_score(y_test, predictions)
    std_acc[n-1] = np.std(predictions == y_test)/np.sqrt(predictions.shape[0])

print(mean_acc)
print("The best accuracy was with", mean_acc.max(), "with k=", mean_acc.argmax()+1) 
k = mean_acc.argmax()+1

neigh = KNeighborsClassifier(n_neighbors=k)
neigh.fit(X_train, y_train)

# 4- Prediction
predictions = neigh.predict(X_test)

# 5- Evaluation
print(
    "Train set Accuracy:",
    metrics.accuracy_score(y_train, neigh.predict(X_train))
)

print(
    "Test set Accuracy:",
    metrics.accuracy_score(y_test, predictions)
)
print(metrics.classification_report(y_test, predictions))

print(metrics.confusion_matrix(y_test, predictions))
