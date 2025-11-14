# 图书推荐系统（Book Recommendation System）

本项目基于 Kaggle 的 Book-Crossing 数据集，实现输入书名返回 5 本相似书名，并提供交互式网页应用。系统包含数据探索与预处理、三类推荐算法（课程算法 + LightGBM + 参考算法 BPR），以及训练过程的可视化，便于制作讲解幻灯片。

## 功能概览
- 输入书名（不区分大小写），返回 5 本相似书名
- 算法可选：`ItemCF`、`BPR`、`LightGBM Pair`
- 侧边栏新增“训练可视化”，展示 BPR 损失曲线、LightGBM 验证 AUC 曲线、ItemCF 统计
- 自动生成数据探索报告与分布图

## 数据集
- 路径：`bookrec/Dataset/book/`
  - `Books.csv`、`Users.csv`、`Ratings.csv`
- CSV 分隔符：逗号
- 字段示例：
  - Books：`ISBN`, `Book-Title`, `Book-Author`, `Year-Of-Publication`, `Publisher`, `Image-URL-S/M/L`
  - Users：`User-ID`, `Location`, `Age`
  - Ratings：`User-ID`, `ISBN`, `Book-Rating`

## 环境与依赖
- 推荐 Python ≥ 3.9（Windows + Anaconda 已验证）
- 安装依赖：
  - `python -m pip install pandas numpy scipy scikit-learn matplotlib lightgbm streamlit`
  - 注：`lightfm` 在 Windows 常需编译工具；本项目使用参考算法 `BPR`（无需编译）。

## 快速开始
1. 准备数据：确保 `bookrec/Dataset/book` 目录存在三个 CSV
2. 训练与生成工件：
   - `python -m bookrec.prepare`
   - 生成：`bookrec/models/*.pkl`、`bookrec/models/artifacts.json`、`bookrec/models/logs/*.json`、`outputs/*.json` 与分布图
3. 启动网页应用：
   - `python -m streamlit run bookrec/app_streamlit.py`
   - 打开：`http://localhost:8501/`

## 使用说明
- 页面选择：侧边栏选择 `推荐` 或 `训练可视化`
- 推荐页面：输入书名，选择算法，点击 `Recommend`
- 训练可视化页面：展示训练过程图表与统计（见下文）

## 训练可视化
- BPR 损失曲线
  - 来源：`bookrec/models/logs/bpr_train_log.json`
  - 含每轮迭代的采样损失，反映优化趋势
- LightGBM 验证 AUC 曲线
  - 来源：`bookrec/models/logs/lgb_eval_log.json`
  - 训练/验证集分割 80/20，记录每轮 AUC
- ItemCF 统计
  - 在 `fit` 后记录物品交互度均值、标准差及物品数量
- 网页入口位置：`bookrec/app_streamlit.py:main` 中的“训练可视化”页面

## 数据探索与预处理
- 探索输出（JSON）：
  - `outputs/books_summary.json`
  - `outputs/users_summary.json`
  - `outputs/ratings_summary.json`
- 分布图（PNG）：
  - `outputs/rating_distribution.png`
  - `outputs/age_distribution.png`
  - `outputs/year_distribution.png`
- 代码位置：
  - 汇总 `bookrec/explore.py:6`
  - 分布 `bookrec/explore.py:22`
  - `info()` 抽取 `bookrec/data.py:37`
- 预处理步骤：
  - 文本标准化（标题/作者/出版社）：`bookrec/preprocess.py:6`
  - 数值转换（年份、年龄）：`bookrec/preprocess.py:13,20`
  - 构建 ID 映射（`ISBN→book_idx`, `User-ID→user_idx`）：`bookrec/preprocess.py:27`
  - 合并交互与限制规模：`bookrec/preprocess.py:36,42`

## 算法说明
- ItemCF（课程讨论算法）
  - 基于用户-物品评分矩阵的物品相似（余弦 + KNN），返回相似物品
  - 代码：`bookrec/algorithms/item_cf.py:14`（训练），`bookrec/algorithms/item_cf.py:24`（相似检索）
- LightGBM Pair（参考论文：高效GBDT）
  - 将“同一用户喜欢的两本书”为正样本对，随机书对为负样本；特征包含作者是否相同、出版社是否相同、出版年绝对差
  - 对某书与其它书预测“共喜好概率”，取 Top-K 作为相似书
  - 代码：`bookrec/algorithms/lgb_pair_similarity.py:22`（训练），`bookrec/algorithms/lgb_pair_similarity.py:61`（相似检索）
- BPR（Bayesian Personalized Ranking，参考算法）
  - 针对隐式反馈的配对排序优化，SGD 更新用户/物品向量；用物品嵌入余弦相似做近邻检索
  - 代码：`bookrec/algorithms/bpr.py:17`（训练），`bookrec/algorithms/bpr.py:46`（相似检索）

## 训练管线与工件
- 入口：`python -m bookrec.prepare`
- 代码：`bookrec/prepare.py:14`
- 生成：
  - 模型：`bookrec/models/itemcf.pkl`, `bookrec/models/bpr.pkl`, `bookrec/models/lgb_pair.pkl`
  - 标题映射：`bookrec/models/artifacts.json`（`book_idx_by_title` 与 `book_title_index`）
  - 训练日志：`bookrec/models/logs/bpr_train_log.json`, `bookrec/models/logs/lgb_eval_log.json`

## 网页应用
- 入口：`bookrec/app_streamlit.py:20`
- 启动：`python -m streamlit run bookrec/app_streamlit.py`
- 页面：`推荐` / `训练可视化`

## 项目结构
```
bookrec/
  README.md
  Dataset/
    book/
      Books.csv
      Users.csv
      Ratings.csv
  __init__.py
  config.py
  data.py
  utils.py
  preprocess.py
  explore.py
  algorithms/
    item_cf.py
    bpr.py
    lgb_pair_similarity.py
  prepare.py
  app_streamlit.py
models/
  itemcf.pkl
  bpr.pkl
  lgb_pair.pkl
  artifacts.json
  logs/
    bpr_train_log.json
    lgb_eval_log.json
../outputs/
  books_summary.json
  users_summary.json
  ratings_summary.json
  rating_distribution.png
  age_distribution.png
  year_distribution.png
```

## 报告要求映射
- 数据集形状：`outputs/*_summary.json` 中 `shape`
- NULL 总数：`outputs/*_summary.json` 中 `total_nulls`
- 缺失列：`outputs/*_summary.json` 中 `null_columns`
- 对比数据集：`limit_dataset` 得到更均衡的交互子集（`bookrec/preprocess.py:42`）
- 数据集信息（`info()`）：`outputs/*_summary.json` 中 `info`
- 每列唯一值：`outputs/*_summary.json` 中 `unique_counts`
- 数据类型：`outputs/*_summary.json` 中 `dtypes`
- 数据探索与预处理、可视化：`bookrec/explore.py` 与 `bookrec/preprocess.py`
- 算法定义与实现：`bookrec/algorithms/`
- 网页应用呈现：`bookrec/app_streamlit.py`

## 常见问题
- Windows 下启动建议：`python -m streamlit run ...`
- 若书名未命中，请尝试完整英文书名或更换书名。
- 训练日志缺失时，请先运行：`python -m bookrec.prepare`

## 可调参数
- ItemCF 邻居数：`ItemCF(n_neighbors=100)`（`bookrec/prepare.py:34`）
- BPR 维度与迭代：`BPR(n_factors=32, n_iters=10)`（`bookrec/prepare.py:39`）
- LightGBM 采样与树参数：`sample_pairs` 与 `params`（`bookrec/algorithms/lgb_pair_similarity.py:22,49`）
- 数据子集大小与最小交互数：`limit_dataset(...)`（`bookrec/preprocess.py:42`）

## 许可证
- 数据集来自 Kaggle/Book-Crossing，遵循其数据使用政策
- 本项目代码用于课程作业与教学演示
