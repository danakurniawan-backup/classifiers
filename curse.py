import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier
import numpy as np

# Create figure and styling for plotting
fig, ax = plt.subplots(1, 1, figsize=(6, 3))
ax.set(xlabel='dimensions (m)', ylabel='log(dmax/dmin)', title='dmax/dmin vs. dimensionality')
line_styles = {0: 'ro-', 1: 'b^-', 2: 'gs-', 3: 'cv-'}

# Plot dmax/dmin ratio
# TODO: fill in valid test numbers
for idx, num_samples in enumerate([100, 250, 500, 1000]):
    # TODO: Fill in a valid feature range
    feature_range = range(1, 101)
    ratios = []
    num_classes = 1
    num_features = 2
    for num_features in feature_range:
        # TODO: Generate synthetic data using make_classification
        # X, _ = make_classification(n_samples=num_samples, n_features=num_features, n_classes=2)
        X, Y = make_classification(n_samples=num_samples, n_features=num_features, n_classes=num_classes, n_informative=num_features, n_redundant=0, n_clusters_per_class=1)
        X = np.array(X)

        # TODO: Choose random query point from X
        query_index = np.random.randint(len(X))
        query_point = X[query_index]

        # TODO: remove query pt from X so it isn't used in distance calculations
        X = np.delete(X, query_index, axis=0)
        Y = np.delete(Y, query_index, axis=0)

        # TODO: Calculate distances
        knn = KNeighborsClassifier(n_neighbors=num_samples-1)
        knn.fit(X, Y)
        distances, _ = knn.kneighbors(query_point.reshape(1, -1))

        ratio = np.max(distances) / np.min(distances)
        ratios.append(ratio)
        #print(f"np.size distance:{np.size(distances):}")

    ax.plot(feature_range, np.log(ratios), line_styles[idx], label=f'N={num_samples:,}')

plt.legend()
plt.tight_layout()
plt.grid(True)

