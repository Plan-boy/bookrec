import numpy as np
from lightfm import LightFM
from lightfm.data import Dataset
from scipy.sparse import csr_matrix


class LightFMRec:
    def __init__(self, no_components=64, loss='warp'):
        self.model = LightFM(no_components=no_components, loss=loss)
        self.dataset = Dataset()
        self.user_map = None
        self.item_map = None
        self.fitted = False

    def build(self, interactions_df, books_df, users_df):
        self.dataset.fit(users_df['user_idx'].unique(), books_df['book_idx'].unique(),
                         item_features=[
                             ('author', a) for a in books_df['Book-Author'].unique()
                         ] + [
                             ('publisher', p) for p in books_df['Publisher'].unique()
                         ])

        interactions = list(zip(interactions_df['user_idx'].tolist(), interactions_df['book_idx'].tolist()))
        weights = interactions_df['Book-Rating'].astype(float).values
        inter_mat, _ = self.dataset.build_interactions(interactions)
        inter_mat = inter_mat.tocsr()
        inter_mat.data = np.ones_like(inter_mat.data)

        item_features = []
        item_features.extend((('author', a),) for a in books_df['Book-Author'])
        item_features.extend((('publisher', p),) for p in books_df['Publisher'])
        # LightFM expects features per item id; use book_idx mapping
        self.dataset.fit_partial(items=books_df['book_idx'].unique())
        item_feats = self.dataset.build_item_features(item_features, normalize=False)

        self.model.fit(inter_mat, item_features=item_feats, epochs=10, num_threads=2)
        self.fitted = True
        return self

    def similar_items(self, item_idx, top_k=5):
        if not self.fitted:
            raise RuntimeError('Model not fitted')
        item_embeddings = self.model.item_embeddings
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        normed = item_embeddings / np.clip(norms, 1e-8, None)
        sims = normed @ normed[item_idx]
        order = np.argsort(-sims)
        order = order[order != item_idx]
        return order[:top_k].tolist()
