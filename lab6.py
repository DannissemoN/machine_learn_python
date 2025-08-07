import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.neighbors import NearestNeighbors

# --------------------------------------------
# 0. Предварительный анализ данных
# --------------------------------------------
df = pd.read_csv('Customers.csv')

# Удаляем ненужный столбец
df = df.drop('CustomerID', axis=1)

print("Первые 5 строк данных:")
print(df.head())
print("\nСтатистика данных:")
print(df.describe())
print("\nПроверка пропусков:")
print(df.isnull().sum())

# Преобразуем Genre в числовой формат
df['Genre'] = df['Genre'].map({'Male': 0, 'Female': 1})

# Стандартизация данных
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[['Genre', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']])

# --------------------------------------------
# 1. Определение оптимального количества кластеров
# --------------------------------------------
# Метод локтя
inertia = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, 11), inertia, marker='o', linestyle='--')
plt.title('Метод локтя для определения оптимального k')
plt.xlabel('Количество кластеров')
plt.ylabel('Inertia')
plt.grid(True)
plt.show()

# --------------------------------------------
# 2. Применение алгоритмов кластеризации
# --------------------------------------------
# K-means (оптимальное k=5)
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)

# Иерархическая кластеризация
agg = AgglomerativeClustering(n_clusters=5)
agg_labels = agg.fit_predict(X_scaled)

# DBSCAN с оптимизированными параметрами
dbscan = DBSCAN(eps=0.7, min_samples=5)
dbscan_labels = dbscan.fit_predict(X_scaled)

# --------------------------------------------
# 3. Оценка метрик кластеризации
# --------------------------------------------
print("\nМетрики для K-means:")
print(f"Silhouette: {silhouette_score(X_scaled, kmeans_labels):.2f}")
print(f"Calinski-Harabasz: {calinski_harabasz_score(X_scaled, kmeans_labels):.2f}")

print("\nМетрики для иерархической кластеризации:")
print(f"Silhouette: {silhouette_score(X_scaled, agg_labels):.2f}")
print(f"Calinski-Harabasz: {calinski_harabasz_score(X_scaled, agg_labels):.2f}")

# Для DBSCAN (игнорируем шумовые точки)
if len(np.unique(dbscan_labels)) > 1:
    valid_points = dbscan_labels != -1
    X_dbscan = X_scaled[valid_points]
    labels_dbscan = dbscan_labels[valid_points]
    print("\nМетрики для DBSCAN:")
    print(f"Silhouette: {silhouette_score(X_dbscan, labels_dbscan):.2f}")
    print(f"Calinski-Harabasz: {calinski_harabasz_score(X_dbscan, labels_dbscan):.2f}")
else:
    print("\nDBSCAN не смог выделить кластеры")

# --------------------------------------------
# 4. Визуализация результатов
# --------------------------------------------
# 2D визуализация
plt.figure(figsize=(18, 6))

# K-means
plt.subplot(1, 3, 1)
sns.scatterplot(
    x=df['Annual Income (k$)'], 
    y=df['Spending Score (1-100)'],
    hue=kmeans_labels,
    palette='viridis'
)
plt.title('K-means Clustering')

# Иерархическая
plt.subplot(1, 3, 2)
sns.scatterplot(
    x=df['Annual Income (k$)'], 
    y=df['Spending Score (1-100)'],
    hue=agg_labels,
    palette='viridis'
)
plt.title('Agglomerative Clustering')

# DBSCAN
plt.subplot(1, 3, 3)
sns.scatterplot(
    x=df['Annual Income (k$)'], 
    y=df['Spending Score (1-100)'],
    hue=dbscan_labels,
    palette='viridis'
)
plt.title('DBSCAN Clustering')

plt.tight_layout()
plt.show()

# 3D визуализация
fig = plt.figure(figsize=(18, 6))

ax = fig.add_subplot(131, projection='3d')
ax.scatter(
    df['Age'], 
    df['Annual Income (k$)'], 
    df['Spending Score (1-100)'],
    c=kmeans_labels,
    cmap='viridis'
)
ax.set_title('K-means 3D')

ax = fig.add_subplot(132, projection='3d')
ax.scatter(
    df['Age'], 
    df['Annual Income (k$)'], 
    df['Spending Score (1-100)'],
    c=agg_labels,
    cmap='viridis'
)
ax.set_title('Agglomerative 3D')

ax = fig.add_subplot(133, projection='3d')
ax.scatter(
    df['Age'], 
    df['Annual Income (k$)'], 
    df['Spending Score (1-100)'],
    c=dbscan_labels,
    cmap='viridis'
)
ax.set_title('DBSCAN 3D')

plt.tight_layout()
plt.show()