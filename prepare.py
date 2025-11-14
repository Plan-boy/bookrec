import os
import pickle
import json
import pandas as pd
from .config import MODEL_DIR
from .data import load_books, load_users, load_ratings
from .explore import summarize_dataset, plot_distributions
from .preprocess import clean_books, clean_users, clean_ratings, build_id_mappings, join_ratings, limit_dataset
from .algorithms.item_cf import ItemCF
from .algorithms.bpr import BPR
from .algorithms.lgb_pair_similarity import LGBPairSimilarity


def main():
    books = load_books()
    users = load_users()
    ratings = load_ratings()

    summarize_dataset('books', books)
    summarize_dataset('users', users)
    summarize_dataset('ratings', ratings)

    books = clean_books(books)
    users = clean_users(users)
    ratings = clean_ratings(ratings)
    plot_distributions(ratings, users, books)
    books, users, book_le, user_le = build_id_mappings(books, users)
    inter = join_ratings(ratings, books, users)
    inter = limit_dataset(inter, min_user_interactions=5, min_item_interactions=5, max_rows=150000)

    n_users = users['user_idx'].max() + 1
    n_items = books['book_idx'].max() + 1

    itemcf = ItemCF(n_neighbors=100)
    itemcf.fit(inter, n_users, n_items)
    with open(os.path.join(MODEL_DIR, 'itemcf.pkl'), 'wb') as f:
        pickle.dump(itemcf, f)

    bpr = BPR(n_users=n_users, n_items=n_items, n_factors=32, n_iters=10)
    bpr.fit(inter)
    with open(os.path.join(MODEL_DIR, 'bpr.pkl'), 'wb') as f:
        pickle.dump(bpr, f)

    lgbm = LGBPairSimilarity()
    lgbm.fit(inter, books, sample_pairs=100000)
    with open(os.path.join(MODEL_DIR, 'lgb_pair.pkl'), 'wb') as f:
        pickle.dump(lgbm, f)

    artifacts = {
        'book_title_index': {int(row['book_idx']): row['Book-Title'] for _, row in books[['book_idx', 'Book-Title']].iterrows()},
        'book_idx_by_title': {row['Book-Title']: int(row['book_idx']) for _, row in books[['book_idx', 'Book-Title']].iterrows()},
    }
    with open(os.path.join(MODEL_DIR, 'artifacts.json'), 'w', encoding='utf-8') as f:
        json.dump(artifacts, f)

    logs_dir = os.path.join(MODEL_DIR, 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    with open(os.path.join(logs_dir, 'bpr_train_log.json'), 'w', encoding='utf-8') as f:
        json.dump(bpr.train_log, f)
    if lgbm.eval_log is not None:
        with open(os.path.join(logs_dir, 'lgb_eval_log.json'), 'w', encoding='utf-8') as f:
            json.dump(lgbm.eval_log, f)


if __name__ == '__main__':
    main()
