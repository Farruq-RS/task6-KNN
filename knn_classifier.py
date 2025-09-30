import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

#----------------------------------------------
#Load and Prepare Data

#Load dataset
df = pd.read_csv('iris.csv')
#Display first few rows
print(df.head())

#Drop 'Id' column, seperate features and target
X = df.drop(columns=['Id', 'Species'])
y = df['Species']
#Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#---------------------------------------------
#Split Data into Train and Test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)

#---------------------------------------------
#Train KNN Classifier

#K=3
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

#Predict on test set
y_pred = model.predict(X_test)

#Display accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

#---------------------------------------------
#Confusion Matrix and Visualization

#Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=df['Species'].unique(), yticklabels=df['Species'].unique())
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig('confusion_matrix.png')
plt.show()

#---------------------------------------------
#Experiment with Different K values
k_values = range(1, 21)
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

#Plot accuracy vs K
plt.plot(k_values, accuracies, marker='o', color='darkgreen', linewidth=2)
plt.xlabel('K value')
plt.ylabel('Accuracy')
plt.title('Accuracy vs K value')
plt.grid(True)
plt.savefig('accuracy_vs_k.png')
plt.show()

#---------------------------------------------
#PCA for 2D visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

#Encode string labels to numbers
le = LabelEncoder()
y_encoded = le.fit_transform(y)

#---------------------------------------------
#Train KNN on 2D data
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_pca, y_encoded) #train model on encoded labels

#Create mesh grid for decision boundary
x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

#Plot decision boundary
plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_encoded, edgecolor='k', cmap='viridis')
plt.title("Decision Boundaries (PCA)")
plt.xlabel('PCA 1')
plt.ylabel('PCA 2')
plt.legend(handles=scatter.legend_elements()[0], labels=list(df['Species'].unique()))
plt.savefig('decision_boundaries.png')
plt.show()