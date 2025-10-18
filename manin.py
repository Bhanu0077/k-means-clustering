import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv('k-means-clustering\cluster_data.csv')

# Display first few records
print(data.head())

# Extract features
X = data[['Feature 1', 'Feature 2']]

# Apply K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42)
data['Cluster'] = kmeans.fit_predict(X)

# Display cluster centers
print("Cluster Centers:")
print(kmeans.cluster_centers_)

# Plot the clusters
plt.scatter(X['Feature 1'], X['Feature 2'], c=data['Cluster'], cmap='viridis', s=50)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
            c='red', marker='X', s=200, label='Centroids')
plt.title('K-Means Clustering Results')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.show()
