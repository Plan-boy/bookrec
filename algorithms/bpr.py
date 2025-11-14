import numpy as np


class BPR:
    def __init__(self, n_users, n_items, n_factors=32, lr=0.05, reg=0.002, n_iters=50, rng_seed=42):
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_iters = n_iters
        self.rng = np.random.default_rng(rng_seed)
        self.U = 0.1 * self.rng.standard_normal((n_users, n_factors)).astype(np.float32)
        self.V = 0.1 * self.rng.standard_normal((n_items, n_factors)).astype(np.float32)
        self.fitted = False
        self.train_log = []

    def fit(self, interactions_df):
        user_pos = {}
        for u, i, r in interactions_df[['user_idx', 'book_idx', 'Book-Rating']].values:
            if r > 0:
                user_pos.setdefault(int(u), set()).add(int(i))
        users = list(user_pos.keys())
        def _epoch_loss_sample():
            total = 0.0
            cnt = 0
            for _ in range(2000):
                u = users[self.rng.integers(len(users))]
                pos_items = list(user_pos[u])
                if not pos_items:
                    continue
                i = pos_items[self.rng.integers(len(pos_items))]
                j = int(self.rng.integers(self.n_items))
                while j in user_pos[u]:
                    j = int(self.rng.integers(self.n_items))
                x_uij = self.U[u] @ (self.V[i] - self.V[j])
                total += -np.log(1.0 / (1.0 + np.exp(-x_uij)))
                cnt += 1
            return float(total / max(cnt, 1))

        for it in range(self.n_iters):
            for u in users:
                pos_items = list(user_pos[u])
                if not pos_items:
                    continue
                i = pos_items[self.rng.integers(len(pos_items))]
                j = int(self.rng.integers(self.n_items))
                while j in user_pos[u]:
                    j = int(self.rng.integers(self.n_items))
                u_vec = self.U[u]
                vi = self.V[i]
                vj = self.V[j]
                x_uij = u_vec @ (vi - vj)
                sigmoid = 1.0 / (1.0 + np.exp(-x_uij))
                grad_u = (vi - vj) * (1 - sigmoid) - self.reg * u_vec
                grad_i = u_vec * (1 - sigmoid) - self.reg * vi
                grad_j = -u_vec * (1 - sigmoid) - self.reg * vj
                self.U[u] += self.lr * grad_u
                self.V[i] += self.lr * grad_i
                self.V[j] += self.lr * grad_j
            loss = _epoch_loss_sample()
            self.train_log.append({'iter': int(it + 1), 'loss': loss})
        self.fitted = True
        return self

    def similar_items(self, item_idx, top_k=5):
        if not self.fitted:
            raise RuntimeError('Model not fitted')
        item_embeddings = self.V
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        normed = item_embeddings / np.clip(norms, 1e-8, None)
        sims = normed @ normed[item_idx]
        order = np.argsort(-sims)
        order = order[order != item_idx]
        return order[:top_k].tolist()
