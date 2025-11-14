import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_data_in_bookrec = os.path.join(BASE_DIR, 'bookrec', 'Dataset', 'book')
_data_in_root = os.path.join(BASE_DIR, 'Dataset', 'book')
DATA_DIR = _data_in_bookrec if os.path.exists(_data_in_bookrec) else _data_in_root
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
MODEL_DIR = os.path.join(BASE_DIR, 'bookrec', 'models')

BOOKS_CSV = os.path.join(DATA_DIR, 'Books.csv')
USERS_CSV = os.path.join(DATA_DIR, 'Users.csv')
RATINGS_CSV = os.path.join(DATA_DIR, 'Ratings.csv')

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
