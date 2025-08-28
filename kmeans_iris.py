# kmeans_iris.py

import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.cluster import KMeans
import pandas as pd

# Load the Iris dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target  # actual species (not used in training, just for comparison)

# Create K-Means model (we know Iris has 3 species, so K=3)
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X)

# Get the predicted cluster labels
labels = kmeans.labels_

# Convert to DataFrame for clarity
df = pd.DataFrame(X, columns=iris.feature_names)
df["Cluster"] = labels
df["Actual"] = y

print(df.head(10))  # Show first 10 rows with cluster vs actual species

# Plotting the clusters using first two features (Sepal length & Sepal width)
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", marker="o")
plt.xlabel("Sepal length (cm)")
plt.ylabel("Sepal width (cm)")
plt.title("K-Means Clustering on Iris Dataset")
plt.show()
