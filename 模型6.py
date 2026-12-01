# -*- coding: utf-8 -*-
"""
ESG投资策略优化（收益率异常值修复版+回撤分析版）修改版
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import set_config
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from lightgbm import LGBMClassifier


# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
set_config(transform_output="pandas")

# ==================== 数据加载 ====================
def load_macro_data():
    return pd.DataFrame({
        '年份': list(range(2012, 2024)),
        '国债利率': [3.52, 4.13, 4.26, 3.85, 3.25, 3.78, 3.92, 3.65, 3.15, 3.42, 3.12, 3.05],
        '定存利率': [3.00, 3.00, 3.00, 2.75, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50],
        '沪深300收益': [0.072, -0.065, 0.518, -0.143, -0.113, 0.218, -0.251, 0.361, 0.272, -0.053, -0.218, 0.119]
    })


# ==================== 数据预处理 ====================
def preprocess_data(filepath):
    df = pd.read_excel(filepath)
    keep_cols = [
        '证券代码', '年份', 'ESG综合得分', 'E得分', 'S得分', 'G得分',
        '股票回报率', '市盈率（PE）', '市净率（PB）', '市销率（PS）', '现金比率',
        '流动比率', '营运资金', '研发费用率', '存货周转率', '盈利能力', '成长机会',
        '净资产收益率（ROE）', '投入资本回报率（ROIC）', '主营收入增长率', '行业代码', '行业名称'
    ]
    df = df[keep_cols].copy()

    macro_df = load_macro_data()
    macro_df['国债利率'] = macro_df['国债利率'] / 100
    macro_df['定存利率'] = macro_df['定存利率'] / 100
    df = pd.merge(df, macro_df, on='年份', how='left', validate='m:1')

    numeric_cols = [col for col in df.columns if col not in ['证券代码', '年份', '行业代码', '行业名称']]

    # 收益率异常值处理
    if '股票回报率' in numeric_cols:
        df['股票回报率'] = np.where(df['股票回报率'].between(-2, 2), df['股票回报率'], np.nan)
        df['股票回报率'] = df.groupby('行业代码')['股票回报率'].transform(
            lambda x: x.fillna(x.median()) if x.notnull().any() else x.fillna(0))
        numeric_cols.remove('股票回报率')

    # 行业分位数处理
    for col in numeric_cols:
        quantiles = df.groupby('行业代码')[col].apply(
            lambda x: pd.Series([x.quantile(0.05), x.quantile(0.95)] if x.notnull().sum() > 5
                                else [x.min(), x.max()], index=['q1', 'q3'])).unstack()
        df = df.merge(quantiles, how='left', left_on='行业代码', right_index=True)
        df[col] = np.where((df[col] >= df['q1']) & (df[col] <= df['q3']), df[col], np.nan)
        df[col] = df.groupby('行业代码')[col].transform(
            lambda x: x.fillna(x.median()) if x.notnull().any() else x.fillna(df[col].median()))
        df.drop(['q1', 'q3'], axis=1, inplace=True)
    return df


# ==================== 特征工程 ====================
def create_features(df):
    eps = 1e-6
    df['研发强度'] = df['研发费用率'] / (df['现金比率'] + eps)

    df['行业ROE分位'] = df.groupby('行业代码')['净资产收益率（ROE）'].transform(
        lambda x: pd.qcut(x, 5, labels=False, duplicates='drop').fillna(-1).astype(int))

    df['ROIC_3期变化'] = df.groupby('证券代码')['投入资本回报率（ROIC）'].transform(
        lambda x: x.pct_change(periods=3, fill_method=None).fillna(0).clip(-1, 1))
    df['ESG_动量'] = df.groupby('证券代码')['ESG综合得分'].transform(
        lambda x: x.pct_change(periods=3, fill_method=None).fillna(0).clip(-1, 1))

    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    return df


# ==================== 模型构建 ====================
def build_pipeline():
    numeric_features = [
        'ESG综合得分', '市净率（PB）', '市盈率（PE）', '市销率（PS）',
        '现金比率', '流动比率', '营运资金', '研发强度', '盈利能力',
        '成长机会', 'ROIC_3期变化', 'ESG_动量',
        '净资产收益率（ROE）', '投入资本回报率（ROIC）',
        '主营收入增长率'
    ]
    categorical_features = ['行业名称', '行业ROE分位']

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', sparse_output=False), categorical_features)
    ], verbose_feature_names_out=False)

    return (
        Pipeline([('pre', preprocessor), ('reg', XGBRegressor())]),
        Pipeline([('pre', preprocessor), ('cls', LGBMClassifier(verbosity=-1))])
    )


# ==================== 模型优化 ====================
def optimize_models(reg_pipe, cls_pipe, X, y_reg, y_cls):
    reg_params = {
        'reg__n_estimators': [200, 300],
        'reg__max_depth': [3, 5],
        'reg__learning_rate': [0.05, 0.1],
        'reg__subsample': [0.8, 1.0]
    }
    cls_params = {
        'cls__num_leaves': [31, 63],
        'cls__min_child_samples': [20, 50],
        'cls__learning_rate': [0.05, 0.1]
    }

    reg_grid = GridSearchCV(reg_pipe, reg_params, cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
    reg_grid.fit(X, y_reg)

    cls_grid = GridSearchCV(cls_pipe, cls_params, cv=3, scoring='roc_auc', n_jobs=-1)
    cls_grid.fit(X, y_cls)

    return reg_grid.best_estimator_, cls_grid.best_estimator_


# ==================== 可视化模块 ====================
def plot_feature_analysis(model, X, y, model_type='reg', industry_mapping=None):
    if industry_mapping is None:
        industry_mapping = {}

    preprocessor = model.named_steps['pre']
    model_step = model.named_steps['reg' if model_type == 'reg' else 'cls']
    X_transformed = preprocessor.transform(X)

    native_imp = pd.Series(model_step.feature_importances_, index=X_transformed.columns)
    perm_imp = permutation_importance(model_step, X_transformed, y, n_repeats=5, random_state=42)
    perm_imp = pd.Series(perm_imp.importances_mean, index=X_transformed.columns)

    importance = pd.concat([native_imp, perm_imp], axis=1)
    importance.columns = ['Native', 'Permutation']
    importance = importance.nlargest(10, 'Native')

    new_index = []
    for feature in importance.index:
        if feature.startswith('行业名称_'):
            code_part = feature.split('_')[1]
            industry_name = industry_mapping.get(code_part, code_part)
            new_feature_name = f'行业_{industry_name}'
            new_index.append(new_feature_name)
        else:
            new_index.append(feature)
    importance.index = new_index

    # 增强图形参数
    plt.figure(figsize=(14, 8), dpi=300)
    ax = importance.plot(kind='bar', secondary_y='Permutation',
                         color=['#1f77b4', '#ff7f0e'])
    # 增强标签参数
    ax.set_title('双重特征重要性分析', fontsize=16, pad=20, fontweight='bold')
    ax.set_ylabel('原生重要性', fontsize=14)
    ax.right_ax.set_ylabel('置换重要性', fontsize=14)

    # 增强刻度标签
    plt.xticks(rotation=45, ha='right', fontsize=12,
               fontname='SimHei', wrap=True)  # 添加自动换行
    plt.yticks(fontsize=12)

    # 调整图例位置
    ax.legend(loc='upper left', bbox_to_anchor=(0.02, 0.98), fontsize=12)
    ax.right_ax.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98), fontsize=12)

    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight', pad_inches=0.2)

    plt.figure(figsize=(12, 8))
    ax = importance.plot(kind='bar', secondary_y='Permutation',
                         color=['#1f77b4', '#ff7f0e'],
                         figsize=(12, 6))
    ax.set_title('双重特征重要性分析', fontsize=14, pad=20)
    ax.set_ylabel('原生重要性', fontsize=12)
    ax.right_ax.set_ylabel('置换重要性', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.tight_layout()
    plt.savefig('feature_importance.png', bbox_inches='tight')
    return importance


# ==================== 收益比较表格生成 ====================
def generate_performance_table(performance_data):
    df = pd.DataFrame(performance_data).T
    df.columns = ['年化收益', '波动率', '夏普比率', '累计收益', '最大回撤']
    df = df.round(4) * 100

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('off')
    table = ax.table(cellText=df.values,
                     rowLabels=df.index,
                     colLabels=df.columns,
                     loc='center',
                     cellLoc='center',
                     colColours=['#f0f0f0'] * 5)
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.4)
    plt.savefig('performance_comparison.png', bbox_inches='tight')
    return df


def plot_correlation_heatmap(df, features):
    plt.figure(figsize=(16, 12))
    corr = df[features].corr().round(2)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', annot_kws={'size': 8},
                linewidths=0.5, fmt=".2f", cbar_kws={'shrink': 0.8},
                xticklabels=corr.columns.str[:8], yticklabels=corr.columns.str[:8])
    plt.title('特征相关性矩阵', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()


# ==================== 绩效计算 ====================
def calculate_performance(returns):
    if len(returns) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    valid_returns = returns[(returns >= -1) & (returns <= 2)]
    if len(valid_returns) < len(returns):
        print(f"过滤异常收益率数据: {len(returns) - len(valid_returns)}条")

    cumulative_return = (valid_returns + 1).prod() - 1
    years = len(valid_returns)
    annual_return = (1 + cumulative_return)** (1 / years) - 1 if years > 0 else 0
    volatility = valid_returns.std()
    sharpe = annual_return / volatility if volatility != 0 else 0

    cum_returns = (valid_returns.sort_index() + 1).cumprod()
    peak = cum_returns.cummax()
    drawdown = (cum_returns - peak) / peak
    max_drawdown = drawdown.min()

    return annual_return, volatility, sharpe, cumulative_return, max_drawdown


# ==================== 回撤分析 ====================
def compute_drawdown(returns):
    if len(returns) == 0:
        return pd.Series()
    cum_returns = (returns.sort_index() + 1).cumprod()
    peak = cum_returns.cummax()
    return (cum_returns - peak) / peak


# 封装绩效打印函数
def print_performance_metrics(annual_return, volatility, sharpe, cumulative_return, max_drawdown, label):
    print(f"\n【{label}绩效】")
    print(f"累计收益: {cumulative_return:.2%} 年化收益: {annual_return:.2%} 波动率: {volatility:.2%}")
    print(f"夏普比率: {sharpe:.2f} 最大回撤: {max_drawdown:.2%}")


if __name__ == "__main__":
    try:
        df = preprocess_data('总数据.xlsx')
        industry_mapping = df[['行业代码', '行业名称']].drop_duplicates() \
            .set_index('行业代码')['行业名称'].to_dict()
        df = create_features(df)
        assert df['股票回报率'].between(-2, 3).all(), "股票收益率异常值"
        assert not df.isnull().values.any(), "存在缺失值"
    except Exception as e:
        print(f"数据预处理错误: {str(e)}")
        if '股票回报率' in df.columns:
            anomalies = df[~df['股票回报率'].between(-2, 2)]
            if not anomalies.empty:
                print("异常股票收益率样本:", anomalies[['证券代码', '年份', '股票回报率']].head())
        raise

    # 关键修正：保留行业名称列
    X = df.drop(columns=['股票回报率', '证券代码', '年份', '国债利率', '沪深300收益'])  # 移除了删除行业名称的操作
    y_reg = df['股票回报率']
    y_cls = (y_reg > y_reg.median()).astype(int)

    reg_pipe, cls_pipe = build_pipeline()
    best_reg, best_cls = optimize_models(reg_pipe, cls_pipe, X, y_reg, y_cls)

    print("=== 回归模型特征分析 ===")
    reg_importance = plot_feature_analysis(best_reg, X, y_reg, industry_mapping=industry_mapping)
    print("\n=== 分类模型特征分析 ===")
    cls_importance = plot_feature_analysis(best_cls, X, y_cls, 'cls', industry_mapping=industry_mapping)

    features = [
        'ESG综合得分', '市净率（PB）', '市盈率（PE）', '市销率（PS）',
        '现金比率', '流动比率', '研发强度', 'ROIC_3期变化', '股票回报率'
    ]
    plot_correlation_heatmap(df, features)

    # 策略回测
    df['预测信号'] = best_cls.predict(X)
    portfolio = df[df['预测信号'] == 1].groupby('年份')['股票回报率'].mean()
    benchmark = df.groupby('年份')['股票回报率'].mean()
    hs300 = df.groupby('年份')['沪深300收益'].mean()

    # 计算绩效指标
    port_annual, port_vol, port_sharpe, port_cum, port_max_dd = calculate_performance(portfolio)
    bench_annual, bench_vol, bench_sharpe, bench_cum, bench_max_dd = calculate_performance(benchmark)
    hs300_annual, hs300_vol, hs300_sharpe, hs300_cum, hs300_max_dd = calculate_performance(hs300)

    # 打印绩效指标
    print_performance_metrics(port_annual, port_vol, port_sharpe, port_cum, port_max_dd, "策略")
    print_performance_metrics(bench_annual, bench_vol, bench_sharpe, bench_cum, bench_max_dd, "基准")
    print_performance_metrics(hs300_annual, hs300_vol, hs300_sharpe, hs300_cum, hs300_max_dd, "沪深300")

    # 计算国债和定存收益
    macro_df = load_macro_data()
    treasury_returns = macro_df['国债利率'] / 100
    deposit_returns = macro_df['定存利率'] / 100

    performance_data = {
        '策略': calculate_performance(portfolio),
        '市场基准': calculate_performance(benchmark),
        '沪深300': calculate_performance(hs300),
        '国债利率': calculate_performance(treasury_returns),
        '定存利率': calculate_performance(deposit_returns)
    }

    performance_df = generate_performance_table(performance_data)

    # 可视化
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    # 累计收益对比
    (portfolio.sort_index() + 1).cumprod().plot(ax=ax1, label='ESG策略', linewidth=2)
    (benchmark.sort_index() + 1).cumprod().plot(ax=ax1, label='市场基准', linestyle='--')
    (hs300.sort_index() + 1).cumprod().plot(ax=ax1, label='沪深300', linestyle=':')
    ax1.set_title('累计收益对比 (2012-2023)', fontsize=14)
    ax1.set_ylabel('累计收益率')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)

    # 回撤分析
    port_drawdown = compute_drawdown(portfolio)
    bench_drawdown = compute_drawdown(benchmark)
    hs300_drawdown = compute_drawdown(hs300)

    port_drawdown.plot(ax=ax2, label='ESG策略', linewidth=2)
    bench_drawdown.plot(ax=ax2, label='市场基准', linestyle='--')
    hs300_drawdown.plot(ax=ax2, label='沪深300', linestyle=':')
    ax2.set_title('回撤分析', fontsize=14)
    ax2.set_ylabel('回撤幅度')
    ax2.set_xlabel('年份')
    ax2.axhline(0, color='black', linewidth=1, alpha=0.5)
    ax2.invert_yaxis()
    ax2.legend(bbox_to_anchor=(1.05, 0.7), loc='upper left')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
