import json
import pickle
import os
import streamlit as st
from bookrec.config import MODEL_DIR
import pandas as pd
import matplotlib.pyplot as plt


def load_models():
    with open(os.path.join(MODEL_DIR, 'itemcf.pkl'), 'rb') as f:
        itemcf = pickle.load(f)
    with open(os.path.join(MODEL_DIR, 'bpr.pkl'), 'rb') as f:
        bpr = pickle.load(f)
    with open(os.path.join(MODEL_DIR, 'lgb_pair.pkl'), 'rb') as f:
        lgbm = pickle.load(f)
    with open(os.path.join(MODEL_DIR, 'artifacts.json'), 'r', encoding='utf-8') as f:
        artifacts = json.load(f)
    return itemcf, bpr, lgbm, artifacts


def main():
    st.set_page_config(page_title='Book Recommendation System', page_icon='📚')
    st.title('Book Recommendation System')
    page = st.sidebar.selectbox('页面', ['推荐', '训练可视化'])

    itemcf, bpr, lgbm, artifacts = load_models()

    if page == '推荐':
        st.write('输入书名，选择算法，返回5本相似图书。')
        title_to_idx = artifacts['book_idx_by_title']
        idx_to_title = {int(k): v for k, v in artifacts['book_title_index'].items()}
        title = st.text_input('Book title')
        algo = st.selectbox('Algorithm', ['ItemCF', 'BPR', 'LightGBM Pair'])
        if st.button('Recommend'):
            key = title.strip().lower()
            if key not in title_to_idx:
                st.error('Title not found. Try another.')
            else:
                idx = title_to_idx[key]
                if algo == 'ItemCF':
                    neighbors = itemcf.similar_items(idx, top_k=5)
                elif algo == 'BPR':
                    neighbors = bpr.similar_items(idx, top_k=5)
                else:
                    neighbors = lgbm.similar_items(idx, top_k=5)
                titles = [idx_to_title.get(int(i), f'ISBN idx {i}') for i in neighbors]
                st.subheader('Top 5 similar books')
                for t in titles:
                    st.write(f'- {t}')
    else:
        st.write('训练过程与指标可视化')
        logs_dir = os.path.join(MODEL_DIR, 'logs')
        bpr_log_path = os.path.join(logs_dir, 'bpr_train_log.json')
        lgb_log_path = os.path.join(logs_dir, 'lgb_eval_log.json')

        st.subheader('BPR 训练损失')
        if os.path.exists(bpr_log_path):
            with open(bpr_log_path, 'r', encoding='utf-8') as f:
                bpr_log = json.load(f)
            df = pd.DataFrame(bpr_log)
            st.line_chart(df.set_index('iter')['loss'])
        else:
            st.info('未找到 BPR 训练日志，请先运行准备脚本。')

        st.subheader('LightGBM 验证 AUC')
        if os.path.exists(lgb_log_path):
            with open(lgb_log_path, 'r', encoding='utf-8') as f:
                lgb_log = json.load(f)
            auc_valid = lgb_log.get('valid', {}).get('auc', [])
            if auc_valid:
                df = pd.DataFrame({'iter': list(range(1, len(auc_valid)+1)), 'AUC': auc_valid})
                st.line_chart(df.set_index('iter')['AUC'])
            else:
                st.info('未记录到验证 AUC。')
        else:
            st.info('未找到 LightGBM 日志，请先运行准备脚本。')

        st.subheader('ItemCF 统计')
        stats = getattr(itemcf, 'stats', None)
        if stats:
            st.json(stats)
        else:
            st.info('未找到 ItemCF 统计信息。')


if __name__ == '__main__':
    main()
