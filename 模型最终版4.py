# -*- coding: utf-8 -*-
"""
ESG投资策略优化（增强版）
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from matplotlib.gridspec import GridSpec
from scipy.optimize import minimize
from sklearn import set_config
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBRegressor

# ==================== 全局样式设置 ====================
plt.rcParams.update({
    'font.sans-serif': 'SimHei',
    'axes.unicode_minus': False,
    'font.size': 9,
    'axes.titlesize': 11,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'figure.figsize': (7, 4.5),
    'axes.grid': False
})
sns.set_style("white")
set_config(transform_output="pandas")

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
set_config(transform_output="pandas")
# ==================== 数据加载与预处理 ====================
def load_macro_data():
    return pd.DataFrame({
        '年份': list(range(2012, 2024)),
        '国债利率': [3.52, 4.13, 4.26, 3.85, 3.25, 3.78, 3.92, 3.65, 3.15, 3.42, 3.12, 3.05],
        '定存利率': [3.00, 3.00, 3.00, 2.75, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50],
        '沪深300收益': [0.072, -0.065, 0.518, -0.143, -0.113, 0.218, -0.251, 0.361, 0.272, -0.053, -0.218, 0.119]
    })


def preprocess_data(filepath):
    df = pd.read_excel(filepath)
    keep_cols = ['证券代码', '年份', 'ESG综合得分', 'E得分', 'S得分', 'G得分', '股票回报率',
                 '市盈率（PE）', '市净率（PB）', '市销率（PS）', '现金比率', '流动比率', '营运资金',
                 '研发费用率', '存货周转率', '盈利能力', '成长机会', '净资产收益率（ROE）',
                 '投入资本回报率（ROIC）', '主营收入增长率', '行业代码', '行业名称']
    df = df[keep_cols].copy()

    macro_df = load_macro_data()
    macro_df['国债利率'] = macro_df['国债利率'] / 100
    macro_df['定存利率'] = macro_df['定存利率'] / 100
    df = pd.merge(df, macro_df, on='年份', how='left', validate='m:1')

    numeric_cols = [col for col in df.columns if col not in ['证券代码', '年份', '行业代码', '行业名称']]
    if '股票回报率' in numeric_cols:
        df['股票回报率'] = np.where(df['股票回报率'].between(-2, 2), df['股票回报率'], np.nan)
        df['股票回报率'] = df.groupby('行业代码')['股票回报率'].transform(
            lambda x: x.fillna(x.median()) if x.notnull().any() else x.fillna(0))
        numeric_cols.remove('股票回报率')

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
    numeric_features = ['ESG综合得分', '市净率（PB）', '市盈率（PE）', '市销率（PS）',
                        '现金比率', '流动比率', '营运资金', '研发强度', '盈利能力',
                        '成长机会', 'ROIC_3期变化', 'ESG_动量',
                        '净资产收益率（ROE）', '投入资本回报率（ROIC）', '主营收入增长率']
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
            new_feature_name = f'行业_{industry_name[:8]}'
            new_index.append(new_feature_name)
        else:
            new_index.append(feature[:10])
    importance.index = new_index

    plt.figure(figsize=(8, 4), dpi=150)
    ax = importance.plot(kind='bar', secondary_y='Permutation',
                         color=['#1f77b4', '#ff7f0e'], width=0.7)
    ax.set_title('双重特征重要性分析', fontsize=10, pad=12)
    ax.set_ylabel('原生重要性', fontsize=9)
    ax.right_ax.set_ylabel('置换重要性', fontsize=9)
    plt.xticks(rotation=35, ha='right', fontsize=8, wrap=True)
    plt.yticks(fontsize=8)
    ax.legend(loc='upper right', bbox_to_anchor=(0.85, 1), fontsize=8, frameon=False)
    ax.right_ax.legend(loc='upper right', bbox_to_anchor=(0.975, 0.95), fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig('feature_importance.png', bbox_inches='tight', dpi=150)
    return importance


def generate_performance_table(performance_data):
    df = pd.DataFrame(performance_data).T
    df.columns = ['年化收益', '波动率', '夏普比率', '累计收益', '最大回撤']
    df = df.round(4) * 100

    fig = plt.figure(figsize=(7, 2.5), dpi=150)
    ax = fig.add_subplot(111)
    ax.axis('off')
    display_df = df.applymap(lambda x: f"{x:.2f}%")
    table = ax.table(cellText=display_df.values,
                     rowLabels=display_df.index,
                     colLabels=display_df.columns,
                     loc='center',
                     cellLoc='center',
                     colColours=['#f8f9fa'] * 5)
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.3)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor('#e9ecef')
    plt.savefig('performance_comparison.png', bbox_inches='tight', dpi=150)
    return df


def plot_correlation_heatmap(df, features):
    selected_features = ['ESG综合得分', '市净率（PB）', '市盈率（PE）', '市销率（PS）',
                         '现金比率', '流动比率', '研发强度', 'ROIC_3期变化', '股票回报率']
    corr_df = df[selected_features].copy()
    corr_df.columns = ['ESG', 'PB', 'PE', 'PS', '现金', '流动', '研发', 'ROIC变化', '收益率']
    corr = corr_df.corr().round(1)

    plt.figure(figsize=(8, 6), dpi=150)
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0,
                annot_kws={'size': 7}, linewidths=0.3,
                cbar_kws={'shrink': 0.6})
    plt.title('特征相关性矩阵', fontsize=10, pad=12)
    plt.xticks(rotation=45, ha='right', fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', bbox_inches='tight', dpi=150)


def generate_model_metrics_table(cls_metrics, reg_metrics):
    metrics_df = pd.DataFrame({
        '分类模型': cls_metrics,
        '回归模型': reg_metrics
    }).T

    fig = plt.figure(figsize=(7, 3), dpi=150)
    ax = fig.add_subplot(111)
    ax.axis('off')
    display_df = metrics_df.applymap(lambda x: f"{x:.4f}")
    table = ax.table(cellText=display_df.values,
                     rowLabels=display_df.index,
                     colLabels=display_df.columns,
                     loc='center',
                     cellLoc='center',
                     colColours=['#f8f9fa'] * len(display_df.columns))
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.3)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor('#e9ecef')
    plt.savefig('model_metrics.png', bbox_inches='tight', dpi=150)
    return metrics_df


# ==================== 新增模块：组合优化 ====================
def optimize_portfolio_weights(pred_returns, industry_col, max_ind_weight=0.2):
    """行业风险敞口优化"""

    def objective(weights):
        return -np.sum(weights * pred_returns)

    n = len(pred_returns)
    initial_weights = np.ones(n) / n
    industry_labels = industry_col.values

    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
        {'type': 'ineq', 'fun': lambda w: 1 - np.sum(np.abs(w))}
    ]

    bounds = [(0, 1) for _ in range(n)]

    unique_industries = np.unique(industry_labels)
    for industry in unique_industries:
        industry_mask = (industry_labels == industry)
        constraints.append(
            {'type': 'ineq', 'fun': lambda w, mask=industry_mask: max_ind_weight - np.sum(w[mask])}
        )

    result = minimize(objective, initial_weights,
                      method='SLSQP', bounds=bounds, constraints=constraints)
    return result.x


def rebalance_portfolio(df, year, pred_col='预测收益率', top_pct=0.2, max_ind_weight=0.2):
    """组合再平衡核心逻辑（返回带时间戳的收益率）"""
    year_data = df[df['年份'] == year].copy()
    if len(year_data) == 0:
        return pd.Series(dtype=float)

    # 收益率预测排序筛选
    selected = year_data.nlargest(int(len(year_data) * top_pct), pred_col)
    if len(selected) == 0:
        return pd.Series(dtype=float)

    # 行业风险敞口优化
    weights = optimize_portfolio_weights(
        selected[pred_col].values,
        selected['行业名称'],
        max_ind_weight=max_ind_weight
    )

    # 计算组合总收益并添加时间戳
    total_return = (weights * selected['股票回报率']).sum()
    return pd.Series([total_return], index=[pd.Timestamp(f'{year}-12-31')])


# ==================== 绩效计算 ====================
def calculate_performance(returns):
    if len(returns) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    valid_returns = returns[(returns >= -1) & (returns <= 2)]
    if len(valid_returns) < len(returns):
        print(f"过滤异常收益率数据: {len(returns) - len(valid_returns)}条")

    cumulative_return = (valid_returns + 1).prod() - 1
    years = len(valid_returns)
    annual_return = (1 + cumulative_return) ** (1 / years) - 1 if years > 0 else 0
    volatility = valid_returns.std()
    sharpe = annual_return / volatility if volatility != 0 else 0

    cum_returns = (valid_returns.sort_index() + 1).cumprod()
    peak = cum_returns.cummax()
    drawdown = (cum_returns - peak) / peak
    max_drawdown = drawdown.min()

    return annual_return, volatility, sharpe, cumulative_return, max_drawdown


def compute_drawdown(returns):
    if len(returns) == 0:
        return pd.Series()
    cum_returns = (returns.sort_index() + 1).cumprod()
    peak = cum_returns.cummax()
    return (cum_returns - peak) / peak


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 数据准备
    try:
        df = preprocess_data('总数据.xlsx')
        industry_mapping = df[['行业代码','行业名称']].drop_duplicates()\
            .set_index('行业代码')['行业名称'].to_dict()
        df = create_features(df)
        assert df['股票回报率'].between(-2,3).all(), "股票收益率异常值"
        assert not df.isnull().values.any(), "存在缺失值"
    except Exception as e:
        print(f"数据预处理错误: {str(e)}")
        if '股票回报率' in df.columns:
            anomalies = df[~df['股票回报率'].between(-2,2)]
            if not anomalies.empty:
                print("异常股票收益率样本:", anomalies[['证券代码','年份','股票回报率']].head())
        raise

    # 特征选择
    X = df.drop(columns=['股票回报率','证券代码','年份','国债利率','沪深300收益'])
    y_reg = df['股票回报率']
    y_cls = (y_reg > y_reg.median()).astype(int)

    # 数据划分（按时间序列）
    test_years = [2022, 2023]
    train_mask = ~df['年份'].isin(test_years)
    test_mask = df['年份'].isin(test_years)

    X_train, X_test = X[train_mask], X[test_mask]
    y_reg_train, y_reg_test = y_reg[train_mask], y_reg[test_mask]
    y_cls_train, y_cls_test = y_cls[train_mask], y_cls[test_mask]

    # 模型构建与优化
    reg_pipe, cls_pipe = build_pipeline()
    print("\n=== 开始模型训练 ===")
    best_reg, best_cls = optimize_models(reg_pipe, cls_pipe, X_train, y_reg_train, y_cls_train)

    # 生成全样本预测
    df['预测信号'] = best_cls.predict(X)
    df['预测收益率'] = best_reg.predict(X)

    # 策略回测（时间序列再平衡）
    print("\n=== 执行策略回测与组合优化 ===")
    portfolio_returns = pd.Series(dtype=float)
    for year in sorted(df['年份'].unique()):
        if year < 2015:  # 前三年作为模型预热期
            continue
        year_return = rebalance_portfolio(df, year,
                                          pred_col='预测收益率',
                                          top_pct=0.2,
                                          max_ind_weight=0.25)
        portfolio_returns = pd.concat([portfolio_returns, year_return])


    # 基准策略处理（添加时间戳）
    def process_benchmark(data, col):
        s = data.groupby('年份')[col].mean()
        s.index = pd.to_datetime(s.index.astype(str) + '-12-31')
        return s[s.index >= '2015-01-01']


    simple_strategy = process_benchmark(df[df['预测信号'] == 1], '股票回报率')
    benchmark = process_benchmark(df, '股票回报率')
    hs300 = process_benchmark(df, '沪深300收益')

    # 宏观数据处理
    macro_df = load_macro_data()
    macro_df.index = pd.to_datetime(macro_df['年份'].astype(str) + '-12-31')
    treasury_returns = macro_df['国债利率'] / 100
    deposit_returns = macro_df['定存利率'] / 100

    # 绩效计算
    performance_data = {
        '优化策略': calculate_performance(portfolio_returns),
        '基础策略': calculate_performance(simple_strategy),
        '市场基准': calculate_performance(benchmark),
        '沪深300': calculate_performance(hs300),
        '国债利率': calculate_performance(treasury_returns),
        '定存利率': calculate_performance(deposit_returns)
    }

    # 可视化部分调整
    fig = plt.figure(figsize=(9, 8), dpi=150)
    gs = GridSpec(2, 1, height_ratios=[2, 1.5], hspace=0.35)

    # 累计收益对比
    ax1 = fig.add_subplot(gs[0])
    (portfolio_returns.add(1).cumprod()).plot(ax=ax1, label='优化策略', linewidth=1.5)
    (simple_strategy.add(1).cumprod()).plot(ax=ax1, label='基础策略', linestyle='--', linewidth=1.5)
    (benchmark.add(1).cumprod()).plot(ax=ax1, label='市场基准', linestyle=':', linewidth=1.5)
    ax1.set_title('累计收益对比 (2015-2023)', fontsize=10)
    ax1.set_ylabel('累计收益率', fontsize=9)
    ax1.legend(loc='upper left', fontsize=8, frameon=False)

    # 动态回撤对比
    ax2 = fig.add_subplot(gs[1])


    def plot_drawdown(returns, ax,  ** kwargs):
        cum_returns = (returns + 1).cumprod()
        peak = cum_returns.cummax()
        drawdown = (cum_returns - peak) / peak
        drawdown.plot(ax=ax,**kwargs)

        plot_drawdown(portfolio_returns, ax2, label='优化策略', linewidth=1.5, alpha=0.8)
        plot_drawdown(simple_strategy, ax2, label='基础策略', linestyle='--', linewidth=1.5, alpha=0.8)
        plot_drawdown(benchmark, ax2, label='市场基准', linestyle=':', linewidth=1.5, alpha=0.8)
        ax2.set_title('回撤走势', fontsize=10)
        ax2.set_ylabel('回撤幅度', fontsize=9)
        ax2.set_xlabel('年份', fontsize=9)
        ax2.invert_yaxis()
        ax2.legend(loc='upper left', fontsize=8, frameon=False)

        plt.tight_layout()
        plt.savefig('enhanced_backtest_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()

    # 可视化模块（添加变量接收返回值）
    print("\n=== 生成可视化图表 ===")
    reg_importance = plot_feature_analysis(best_reg, X_train, y_reg_train, industry_mapping=industry_mapping)
    cls_importance = plot_feature_analysis(best_cls, X_train, y_cls_train, 'cls', industry_mapping=industry_mapping)
    plot_correlation_heatmap(df, features=[
        'ESG综合得分', '市净率（PB）', '市盈率（PE）', '市销率（PS）',
        '现金比率', '流动比率', '研发强度', 'ROIC_3期变化', '股票回报率'
    ])

    # 绩效数据生成（添加变量定义）
    performance_df = generate_performance_table(performance_data)

    # 结果保存（修正后的部分）
    performance_df.to_csv('performance_metrics.csv', encoding='utf-8-sig')
    reg_importance.to_csv('reg_feature_importance.csv', encoding='utf-8-sig')
    cls_importance.to_csv('cls_feature_importance.csv', encoding='utf-8-sig')
    df[['证券代码', '年份', '预测信号', '预测收益率']].to_csv('stock_predictions.csv', encoding='utf-8-sig')

    print("\n=== 分析完成 ===")
