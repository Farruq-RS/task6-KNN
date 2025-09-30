# K-Nearest Neighbors (KNN) Classification

##  Objective
To implement and understand K-Nearest Neighbors (KNN) for classification using the Iris dataset.

---

## Dataset
- Name: Iris Dataset
- Source: (https://www.kaggle.com/datasets/uciml/iris)
- Filename: `iris.csv`

---

## Tools Used
- Python 
- Scikit-learn
- Pandas
- Matplotlib
- Seaborn
- VS Code

---

## Steps Performed
- Loaded and preprocessed the Iris dataset
- Normalized features using 'StandardScaler'
- Trained a KNN model using different K values
- Evaluated model using accuracy and confusion matrix
- Visualized decision boundaries using PCA

---

## Results

### Confusion Matrix
Achieved 100% accuracy with K=3
![Confusion Matrix](confusion_matrix.png)

---

### Accuracy vs. K
This helped select the best value of K
![Accuracy vs. K](accuracy_vs_k.png)

---

### Decision Boundaries with PCA
2D visualization of KNN's decision-making
![Decision Boundaries](decision_boundaries.png)

---

## Files
- `iris.csv`: The dataset
- `knn_classifier.py`: Python code
- `confusion_matrix.png`: Confusion matrix plot
- `accuracy_vs_k.png`: Accuracy vs. K plot
- `decision_boundaries.png`: PCA-based decision boundary plot

---