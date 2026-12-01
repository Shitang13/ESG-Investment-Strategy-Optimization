# -*- coding: utf-8 -*-
"""
ESG投资策略优化完整代码（最终稳定修正版）
包含特征工程、模型调优、双重重要性分析和策略回测
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn import set_config
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBRegressor

# 启用特征名称跟踪
set_config(transform_output="pandas")


# ==================== 数据预处理 ====================
def load_data(filepath):
    """数据加载与清洗"""
    df = pd.read_excel(filepath)

    # 保留关键字段
    keep_cols = [
        '证券代码', '年份', 'ESG综合得分', 'E得分', 'S得分', 'G得分',
        '股票回报率', '市盈率（PE）', '市净率（PB）', '现金比率', '流动比率', '营运资金',
        '研发费用率', '存货周转率', '净资产收益率（ROE）', '投入资本回报率（ROIC）',
        '主营收入增长率', '行业代码', '行业名称'
    ]
    df = df[keep_cols]

    # 处理缺失值
    numeric_cols = [col for col in df.columns if col not in ['证券代码', '年份', '行业代码', '行业名称']]
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # 改进的异常值处理（使用IQR方法）
    def iqr_filter(series):
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        return series.between(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

    # 逐列处理异常值
    for col in numeric_cols:
        mask = df.groupby('行业代码')[col].transform(iqr_filter)
        median_values = df.groupby('行业代码')[col].transform('median')
        df[col] = np.where(mask, df[col], median_values)

    return df


# ==================== 特征工程 ====================
def create_features(df):
    """高级特征构造"""
    # 交互特征（添加极小值防止除零）
    eps = 1e-6
    df['研发强度'] = df['研发费用率'] / (df['现金比率'] + eps)

    # 行业分位数特征（确保有效分箱）
    df['行业ROE分位'] = df.groupby('行业代码')['净资产收益率（ROE）'].transform(
        lambda x: pd.qcut(x, 5, labels=False, duplicates='drop').fillna(-1).astype(int)
    )


    # 时序特征（显式处理缺失值）
    df['ROIC_3期变化'] = df.groupby('证券代码')['投入资本回报率（ROIC）'].pct_change(
        periods=3, fill_method=None
    ).fillna(0)

    # ESG动量特征
    df['ESG_动量'] = df.groupby('证券代码')['ESG综合得分'].pct_change(3, fill_method=None).fillna(0)
    return df


# ==================== 模型构建 ====================
def build_pipelines():
    """构建带特征工程的模型管道"""
    numeric_features = [
        'ESG综合得分', '市净率（PB）', '现金比率', '流动比率',
        '研发强度', 'ROIC_3期变化', 'ESG_动量'
    ]
    categorical_features = ['行业代码', '行业ROE分位']

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ], verbose_feature_names_out=False)

    return (
        Pipeline([('pre', preprocessor), ('reg', XGBRegressor())]),
        Pipeline([('pre', preprocessor), ('cls', LGBMClassifier(verbosity=-1))])
    )


# ==================== 模型优化 ====================
def optimize_models(reg_pipe, cls_pipe, X, y_reg, y_cls):
    """参数网格搜索优化"""
    # 回归模型参数
    reg_params = {
        'reg__n_estimators': [200, 300],
        'reg__max_depth': [3, 5],
        'reg__learning_rate': [0.05, 0.1],
        'reg__subsample': [0.8, 1.0]
    }

    # 分类模型参数
    cls_params = {
        'cls__num_leaves': [31, 63],
        'cls__min_child_samples': [20, 50],
        'cls__learning_rate': [0.05, 0.1]
    }

    # 回归模型训练
    reg_grid = GridSearchCV(reg_pipe, reg_params, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
    reg_grid.fit(X, y_reg)

    # 分类模型训练
    cls_grid = GridSearchCV(cls_pipe, cls_params, cv=3, scoring='roc_auc', n_jobs=-1)
    cls_grid.fit(X, y_cls)

    return reg_grid.best_estimator_, cls_grid.best_estimator_


# ==================== 可解释性分析 ====================
def analyze_features(model, X, y, model_type='reg'):
    """双重特征重要性分析"""
    plt.figure(figsize=(12, 6))

    # 获取预处理后的数据和特征名称
    preprocessor = model.named_steps['pre']
    model_step = model.named_steps['reg' if model_type == 'reg' else 'cls']
    X_transformed = preprocessor.transform(X)
    feature_names = X_transformed.columns.tolist()

    # 原生特征重要性
    native_imp = model_step.feature_importances_
    native_series = pd.Series(native_imp, index=feature_names)
    native_series.nlargest(10).plot(kind='barh', color='skyblue', alpha=0.6, label='原生重要性')

    # 置换重要性（使用处理后的数据）
    perm_result = permutation_importance(
        model_step, X_transformed.values, y,  # 转换为numpy数组
        n_repeats=5, random_state=42, n_jobs=-1
    )
    perm_series = pd.Series(perm_result.importances_mean, index=feature_names)
    perm_series.nlargest(10).plot(kind='barh', color='orange', alpha=0.6, label='置换重要性')

    plt.title('双重特征重要性对比')
    plt.legend()
    plt.tight_layout()
    plt.show()
    return native_series, perm_series


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 数据准备
    df = load_data('总数据.xlsx')
    df = create_features(df)

    # 数据质量检查
    assert df['股票回报率'].notnull().all(), "标签中存在缺失值"
    assert np.isfinite(df['股票回报率']).all(), "标签中存在无限值"

    # 数据集构建
    X = df.drop(columns=['股票回报率', '证券代码', '年份', '行业名称'])
    y_reg = df['股票回报率']
    y_cls = (y_reg > y_reg.median()).astype(int)

    # 模型训练
    reg_pipe, cls_pipe = build_pipelines()
    best_reg, best_cls = optimize_models(reg_pipe, cls_pipe, X, y_reg, y_cls)

    # 特征分析
    print("=== 回归模型特征分析 ===")
    reg_native, reg_perm = analyze_features(best_reg, X, y_reg, 'reg')

    print("\n=== 分类模型特征分析 ===")
    cls_native, cls_perm = analyze_features(best_cls, X, y_cls, 'cls')

    # 综合特征权重
    combined_imp = (reg_native + reg_perm + cls_native + cls_perm).sort_values(ascending=False)
    print("\n综合特征权重Top10：\n", combined_imp.head(10))

    # 策略回测
    df['预测信号'] = best_cls.predict(X)
    portfolio = df[df['预测信号'] == 1].groupby('年份')['股票回报率'].mean()
    benchmark = df.groupby('年份')['股票回报率'].mean()

    plt.figure(figsize=(10, 6))
    portfolio.plot(label='ESG策略')
    benchmark.plot(label='市场基准')
    plt.title('策略收益对比')
    plt.ylabel('年化收益率')
    plt.legend()
    plt.show()

    # 绩效指标
    print(f"策略年化收益: {portfolio.mean():.2%}")
    print(f"夏普比率: {portfolio.mean() / portfolio.std():.2f}")