from sklearn.neighbors import KNeighborsClassifier

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import confusion_matrix, accuracy_score

import pandas as pd

 

# Sample dataset
   
data = {

    'hours_studied': [2,3,4,5,6,7,8,1,9,10],

    'attendance':    [60,65,70,72,75,80,85,50,90,95],

    'previous_score':[40,45,50,55,60,65,70,35,75,80],

    'result':        [0,0,0,1,1,1,1,0,1,1]  # 1 = Pass, 0 = Fail

}

 

df = pd.DataFrame(data)

 

X = df[['hours_studied', 'attendance', 'previous_score']]

y = df['result']


import seaborn as sns
import matplotlib.pyplot as plt

sns.pairplot(data=df, hue='result')
plt.show()

# Scaling is important for KNN

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

 

# Train-test split

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

 

# KNN model

knn = KNeighborsClassifier(n_neighbors=3)

knn.fit(X_train, y_train)

 

# Predictions

y_pred = knn.predict(X_test)

 

# Evaluation

cm = confusion_matrix(y_test, y_pred)

acc = accuracy_score(y_test, y_pred)

 

print("Confusion Matrix:\n", cm)

print("Accuracy:", acc)