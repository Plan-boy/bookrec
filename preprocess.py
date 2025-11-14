import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from .utils import normalize_text


def clean_books(books: pd.DataFrame):
    books = books.copy()
    books['Book-Title'] = books['Book-Title'].map(normalize_text)
    books['Book-Author'] = books['Book-Author'].map(normalize_text)
    books['Publisher'] = books['Publisher'].map(normalize_text)
    books['Year-Of-Publication'] = pd.to_numeric(books['Year-Of-Publication'], errors='coerce')
    return books


def clean_users(users: pd.DataFrame):
    users = users.copy()
    users['Location'] = users['Location'].map(normalize_text)
    users['Age'] = pd.to_numeric(users['Age'], errors='coerce')
    return users


def clean_ratings(ratings: pd.DataFrame):
    ratings = ratings.copy()
    ratings['Book-Rating'] = pd.to_numeric(ratings['Book-Rating'], errors='coerce').fillna(0).astype(int)
    return ratings


def build_id_mappings(books: pd.DataFrame, users: pd.DataFrame):
    book_le = LabelEncoder()
    user_le = LabelEncoder()
    book_ids = book_le.fit_transform(books['ISBN'])
    user_ids = user_le.fit_transform(users['User-ID'])
    books = books.assign(book_idx=book_ids)
    users = users.assign(user_idx=user_ids)
    return books, users, book_le, user_le


def join_ratings(ratings: pd.DataFrame, books: pd.DataFrame, users: pd.DataFrame):
    df = ratings.merge(books[['ISBN', 'book_idx']], on='ISBN', how='inner')
    df = df.merge(users[['User-ID', 'user_idx']], on='User-ID', how='inner')
    return df[['user_idx', 'book_idx', 'Book-Rating']]


def limit_dataset(interactions: pd.DataFrame, min_user_interactions=10, min_item_interactions=10, max_rows=200000):
    counts_u = interactions['user_idx'].value_counts()
    counts_i = interactions['book_idx'].value_counts()
    users_keep = counts_u[counts_u >= min_user_interactions].index
    items_keep = counts_i[counts_i >= min_item_interactions].index
    reduced = interactions[interactions['user_idx'].isin(users_keep) & interactions['book_idx'].isin(items_keep)]
    if len(reduced) > max_rows:
        reduced = reduced.sample(max_rows, random_state=42)
    return reduced
