import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Sample data: Annual Income and Spending Score
data = {
    'Annual_Income': [15, 16, 17, 18, 19, 45, 46, 47, 48, 49, 75, 76, 77, 78, 79],
    'Spending_Score': [39, 42, 38, 40, 35, 55, 60, 58, 62, 57, 85, 88, 82, 90, 86]
}
df = pd.DataFrame(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(df[['Annual_Income', 'Spending_Score']])

print(df)

# Plot
plt.scatter(df['Annual_Income'], df['Spending_Score'], c=df['Cluster'], cmap='viridis')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segmentation')
plt.savefig('clusters.png')
print("Plot saved as clusters.png")

