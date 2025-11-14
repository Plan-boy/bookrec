import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from .config import OUTPUT_DIR
from .data import total_nulls, null_columns, dataset_info, unique_counts, dtypes


def summarize_dataset(name, df):
    summary = {
        'shape': df.shape,
        'total_nulls': total_nulls(df),
        'null_columns': null_columns(df).to_dict(),
        'unique_counts': unique_counts(df).to_dict(),
        'dtypes': {k: str(v) for k, v in dtypes(df).items()},
        'info': dataset_info(df),
    }
    out_path = os.path.join(OUTPUT_DIR, f'{name}_summary.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def plot_distributions(ratings: pd.DataFrame, users: pd.DataFrame, books: pd.DataFrame):
    plt.figure(figsize=(6, 4))
    ratings['Book-Rating'].plot(kind='hist', bins=11, title='Rating Distribution')
    plt.xlabel('Rating')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'rating_distribution.png'))
    plt.close()

    if 'Age' in users.columns:
        plt.figure(figsize=(6, 4))
        users['Age'].dropna().plot(kind='hist', bins=30, title='User Age Distribution')
        plt.xlabel('Age')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'age_distribution.png'))
        plt.close()

    if 'Year-Of-Publication' in books.columns:
        plt.figure(figsize=(6, 4))
        books['Year-Of-Publication'].dropna().astype(int).plot(kind='hist', bins=30, title='Book Year Distribution')
        plt.xlabel('Year')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'year_distribution.png'))
        plt.close()
