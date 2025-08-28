import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.cluster import KMeans

# Set page title
st.set_page_config(page_title="Tendo's Iris Clustering App", layout="centered")
st.title("🌸 Tendo's Iris Clustering App")
st.write("Interactive K-Means clustering on the Iris dataset.")

# Load Iris dataset
iris = datasets.load_iris()
X = iris.data
feature_names = iris.feature_names

# Sidebar: select number of clusters
k = st.sidebar.slider("Select number of clusters (K)", min_value=2, max_value=5, value=3)

# Fit K-Means
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = kmeans.fit_predict(X)

# Convert to DataFrame
df = pd.DataFrame(X, columns=feature_names)
df["Cluster"] = labels
df["Actual Species"] = iris.target

# Display first few rows
st.subheader("Clustered Data Sample")
st.dataframe(df.head(10))

# Plot clusters (first two features for simplicity)
st.subheader("Cluster Visualization")
fig, ax = plt.subplots()
scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", marker="o")
ax.set_xlabel(feature_names[0])
ax.set_ylabel(feature_names[1])
ax.set_title(f"K-Means Clustering (K={k})")
st.pyplot(fig)

# Show cluster centers
st.subheader("Cluster Centers")
centers = pd.DataFrame(kmeans.cluster_centers_, columns=feature_names)
st.dataframe(centers)
