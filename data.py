import pandas as pd
from .config import BOOKS_CSV, USERS_CSV, RATINGS_CSV


def load_books():
    return pd.read_csv(BOOKS_CSV, sep=',', on_bad_lines='skip', low_memory=False)


def load_users():
    return pd.read_csv(USERS_CSV, sep=',', on_bad_lines='skip', low_memory=False)


def load_ratings():
    return pd.read_csv(RATINGS_CSV, sep=',', on_bad_lines='skip', low_memory=False)


def basic_shapes(books, users, ratings):
    return {
        'books_shape': books.shape,
        'users_shape': users.shape,
        'ratings_shape': ratings.shape,
    }


def total_nulls(df):
    return int(df.isna().sum().sum())


def null_columns(df):
    nulls = df.isna().sum()
    return nulls[nulls > 0]


def dataset_info(df):
    import io
    s = io.StringIO()
    df.info(buf=s)
    return s.getvalue()


def unique_counts(df):
    return df.nunique()


def dtypes(df):
    return df.dtypes
