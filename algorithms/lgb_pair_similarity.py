import numpy as np
import pandas as pd
import lightgbm as lgb


def _pair_features(book_a: pd.Series, book_b: pd.Series):
    y1 = book_a['Year-Of-Publication'] if not pd.isna(book_a['Year-Of-Publication']) else -1
    y2 = book_b['Year-Of-Publication'] if not pd.isna(book_b['Year-Of-Publication']) else -1
    return [
        int(book_a['Book-Author'] == book_b['Book-Author']),
        int(book_a['Publisher'] == book_b['Publisher']),
        abs(y1 - y2),
    ]


class LGBPairSimilarity:
    def __init__(self):
        self.model = None
        self.books = None
        self.fitted = False
        self.eval_log = None

    def fit(self, interactions: pd.DataFrame, books: pd.DataFrame, sample_pairs=200000):
        self.books = books
        by_user = interactions.groupby('user_idx')['book_idx'].apply(list)
        pos_pairs = []
        for lst in by_user:
            if len(lst) < 2:
                continue
            for i in range(len(lst) - 1):
                a = lst[i]
                b = lst[i + 1]
                pos_pairs.append((a, b))
        pos_pairs = pos_pairs[: sample_pairs // 2]

        rng = np.random.default_rng(42)
        max_idx = int(books['book_idx'].max()) + 1
        neg_pairs = [(int(rng.integers(max_idx)), int(rng.integers(max_idx))) for _ in range(sample_pairs // 2)]

        X = []
        y = []
        for a, b in pos_pairs:
            X.append(_pair_features(books.iloc[a], books.iloc[b]))
            y.append(1)
        for a, b in neg_pairs:
            X.append(_pair_features(books.iloc[a], books.iloc[b]))
            y.append(0)

        X_np = np.array(X)
        y_np = np.array(y)
        split = int(0.8 * len(X_np))
        train = lgb.Dataset(X_np[:split], label=y_np[:split])
        valid = lgb.Dataset(X_np[split:], label=y_np[split:])
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'learning_rate': 0.1,
            'num_leaves': 31,
            'min_data_in_leaf': 50,
            'verbose': -1,
        }
        evals_result = {}
        self.model = lgb.train(params, train, num_boost_round=200, valid_sets=[train, valid], valid_names=['train','valid'], callbacks=[lgb.record_evaluation(evals_result)])
        self.eval_log = evals_result
        self.fitted = True
        return self

    def similar_items(self, item_idx, top_k=5):
        if not self.fitted:
            raise RuntimeError('Model not fitted')
        X = []
        for j in range(len(self.books)):
            if j == item_idx:
                continue
            X.append(_pair_features(self.books.iloc[item_idx], self.books.iloc[j]))
        preds = self.model.predict(np.array(X))
        order = np.argsort(-preds)[:top_k]
        indices = []
        j_iter = (j for j in range(len(self.books)) if j != item_idx)
        mapping = [next(j_iter) for _ in range(len(preds))]
        for k in order:
            indices.append(mapping[k])
        return indices
