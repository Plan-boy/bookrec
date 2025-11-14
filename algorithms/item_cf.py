import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


class ItemCF:
    def __init__(self, n_neighbors=50, metric='cosine'):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric=metric, algorithm='brute')
        self.item_feature_matrix = None
        self.fitted = False
        self.stats = {}

    def fit(self, interactions, n_users, n_items):
        rows = interactions['user_idx'].values
        cols = interactions['book_idx'].values
        data = interactions['Book-Rating'].values
        mat = csr_matrix((data, (rows, cols)), shape=(n_users, n_items))
        self.item_feature_matrix = mat.T
        self.nn.fit(self.item_feature_matrix)
        self.fitted = True
        item_degrees = np.asarray(self.item_feature_matrix.getnnz(axis=1))
        self.stats['item_degree_mean'] = float(item_degrees.mean())
        self.stats['item_degree_std'] = float(item_degrees.std())
        self.stats['n_items'] = int(n_items)
        return self

    def similar_items(self, item_idx, top_k=5):
        if not self.fitted:
            raise RuntimeError('Model not fitted')
        distances, indices = self.nn.kneighbors(self.item_feature_matrix[item_idx], n_neighbors=self.n_neighbors)
        result = indices.flatten().tolist()
        result = [i for i in result if i != item_idx][:top_k]
        return result
