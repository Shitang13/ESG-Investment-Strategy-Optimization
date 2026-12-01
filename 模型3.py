# -*- coding: utf-8 -*-
"""
ESG投资策略优化完整版（收益率异常值修复版）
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

# 启用特征名称跟踪
set_config(transform_output="pandas")


# ==================== 数据加载 ====================
def load_macro_data():
    """加载宏观经济数据（收益率单位验证）"""
    return pd.DataFrame({
        '年份': list(range(2012, 2024)),
        '国债利率': [3.52, 4.13, 4.26, 3.85, 3.25, 3.78, 3.92, 3.65, 3.15, 3.42, 3.12, 3.05],  # 单位：百分比%
        '定存利率': [3.00, 3.00, 3.00, 2.75, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50, 1.50],  # 单位：百分比%
        '沪深300收益': [0.072, -0.065, 0.518, -0.143, -0.113, 0.218, -0.251, 0.361, 0.272, -0.053, -0.218, 0.119]
        # 单位：小数
    })


# ==================== 数据预处理 ====================
def preprocess_data(filepath):
    """增强型数据预处理（添加收益率单位转换）"""
    # 加载企业数据
    df = pd.read_excel(filepath)
    keep_cols = [
        '证券代码', '年份', 'ESG综合得分', 'E得分', 'S得分', 'G得分',
        '股票回报率', '市盈率（PE）', '市净率（PB）', '现金比率', '流动比率', '营运资金',
        '研发费用率', '存货周转率', '净资产收益率（ROE）', '投入资本回报率（ROIC）',
        '主营收入增长率', '行业代码', '行业名称'
    ]
    df = df[keep_cols].copy()

    # 合并宏观经济数据前验证单位
    macro_df = load_macro_data()
    macro_df['国债利率'] = macro_df['国债利率'] / 100  # 转换为小数
    macro_df['定存利率'] = macro_df['定存利率'] / 100  # 转换为小数

    df = pd.merge(df, macro_df, on='年份', how='left', validate='m:1')

    # 稳健异常值处理（添加收益率专项处理）
    numeric_cols = [col for col in df.columns if col not in ['证券代码', '年份', '行业代码', '行业名称']]

    # 对股票回报率进行专项处理
    if '股票回报率' in numeric_cols:
        # 移除极端异常值（超过±200%）
        df['股票回报率'] = np.where(df['股票回报率'].between(-2, 2), df['股票回报率'], np.nan)
        # 行业中性填充
        df['股票回报率'] = df.groupby('行业代码')['股票回报率'].transform(
            lambda x: x.fillna(x.median()) if x.notnull().any() else x.fillna(0)
        )
        numeric_cols.remove('股票回报率')  # 避免后续重复处理

    for col in numeric_cols:
        # 分组计算分位数
        def get_quantiles(x):
            if x.notnull().sum() > 5:
                return pd.Series([x.quantile(0.05), x.quantile(0.95)], index=['q1', 'q3'])
            else:
                return pd.Series([x.min(), x.max()], index=['q1', 'q3'])

        quantiles = df.groupby('行业代码')[col].apply(get_quantiles).unstack()
        df = df.merge(quantiles, how='left', left_on='行业代码', right_index=True)

        # 处理异常值
        mask = (df[col] >= df['q1']) & (df[col] <= df['q3'])
        df[col] = np.where(mask, df[col], np.nan)

        # 填充缺失值
        df[col] = df.groupby('行业代码')[col].transform(
            lambda x: x.fillna(x.median()) if x.notnull().any() else x.fillna(df[col].median())
        )

        # 删除临时列
        df.drop(['q1', 'q3'], axis=1, inplace=True)

    return df


# ==================== 特征工程 ====================
def create_features(df):
    """稳健特征构造（添加收益率边界检查）"""
    eps = 1e-6
    # 基础特征
    df['研发强度'] = df['研发费用率'] / (df['现金比率'] + eps)
    df['行业ROE分位'] = df.groupby('行业代码')['净资产收益率（ROE）'].transform(
        lambda x: pd.qcut(x, 5, labels=False, duplicates='drop').fillna(-1).astype(int)
    )

    # 时序特征（添加边界保护）
    df['ROIC_3期变化'] = df.groupby('证券代码')['投入资本回报率（ROIC）'].transform(
        lambda x: x.pct_change(periods=3, fill_method=None).fillna(0).clip(-1, 1)
    )
    df['ESG_动量'] = df.groupby('证券代码')['ESG综合得分'].transform(
        lambda x: x.pct_change(periods=3, fill_method=None).fillna(0).clip(-1, 1)
    )

    # 宏观交互特征（验证单位一致性）
    df['市场风险溢价'] = df['股票回报率'] - df['国债利率']
    df['杠杆调整PB'] = df['市净率（PB）'] * (1 + df['定存利率'])

    # 最终缺失值处理
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    return df



# ==================== 模型构建 ====================
def build_pipeline():
    """构建模型管道"""
    numeric_features = [
        'ESG综合得分', '市净率（PB）', '现金比率', '国债利率', '沪深300收益',
        '研发强度', 'ROIC_3期变化', 'ESG_动量', '市场风险溢价', '杠杆调整PB'
    ]
    categorical_features = ['行业代码D', '行业ROE分位']

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', sparse_output=False), categorical_features)
    ], verbose_feature_names_out=False)

    return (
        Pipeline([('pre', preprocessor), ('reg', XGBRegressor(enable_categorical=True))]),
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


# ==================== 可视化模块 ====================
def plot_feature_analysis(model, X, y, model_type='reg'):
    """可视化增强版"""
    plt.figure(figsize=(12, 6))

    # 获取特征重要性
    preprocessor = model.named_steps['pre']
    model_step = model.named_steps['reg' if model_type == 'reg' else 'cls']
    X_transformed = preprocessor.transform(X)
    feature_names = X_transformed.columns.tolist()

    # 原生特征重要性
    native_imp = pd.Series(model_step.feature_importances_, index=feature_names)

    # 置换重要性
    perm_imp = permutation_importance(
        model_step, X_transformed.values, y,
        n_repeats=5, random_state=42, n_jobs=-1
    )
    perm_imp = pd.Series(perm_imp.importances_mean, index=feature_names)

    # 合并重要性
    importance = pd.concat([native_imp, perm_imp], axis=1)
    importance.columns = ['Native', 'Permutation']
    importance = importance.nlargest(10, 'Native')

    # 绘制双轴柱状图
    ax = importance.plot(kind='bar', secondary_y='Permutation', figsize=(12, 6))
    ax.set_title('双重特征重要性分析')
    ax.set_ylabel('原生重要性')
    ax.right_ax.set_ylabel('置换重要性')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    return importance


def plot_correlation_heatmap(df, features):
    """特征相关性热力图"""
    plt.figure(figsize=(16, 12))
    corr = df[features].corr().round(2)

    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm',
                annot_kws={'size': 8}, linewidths=0.5,
                fmt=".2f", cbar_kws={'shrink': 0.8},
                xticklabels=corr.columns.str[:8],
                yticklabels=corr.columns.str[:8])

    plt.title('特征相关性矩阵', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()


# ==================== 绩效计算 ====================
def calculate_performance(returns):
    """稳健的绩效计算方法（添加输入验证）"""
    if len(returns) == 0:
        return 0.0, 0.0, 0.0, 0.0

    # 输入验证
    valid_returns = returns[(returns >= -1) & (returns <= 2)]
    if len(valid_returns) < len(returns):
        print(f"警告：发现{len(returns) - len(valid_returns)}个异常收益率数据已被过滤")

    # 累计收益率
    cumulative_return = (valid_returns + 1).prod() - 1

    # 年化收益率
    years = len(valid_returns)
    annual_return = (1 + cumulative_return)** (1 / years) - 1

    # 年化波动率
    volatility = valid_returns.std()

    # 夏普比率（无风险利率设为0）
    sharpe = annual_return / volatility if volatility != 0 else 0

    return annual_return, volatility, sharpe, cumulative_return


if __name__ == "__main__":
    # 数据预处理
    try:
        df = preprocess_data('总数据.xlsx')
        df = create_features(df)

        # 数据验证（放宽股票收益率范围）
        assert df['股票回报率'].between(-2, 2).all(), "股票收益率存在超出[-200%,200%]的异常值"
        assert df['沪深300收益'].between(-1, 1).all(), "沪深300收益率异常"
        assert not df.isnull().values.any(), "存在未处理的缺失值"

    except Exception as e:
        print(f"数据预处理失败: {str(e)}")
        # 输出前5个异常数据
        if '股票回报率' in df.columns:
            anomalies = df[~df['股票回报率'].between(-2, 2)]
            if not anomalies.empty:
                print("发现异常股票收益率数据：")
                print(anomalies[['证券代码', '年份', '股票回报率']].head())
        raise

    # 准备数据集
    X = df.drop(columns=['股票回报率', '证券代码', '年份', '行业名称'])
    y_reg = df['股票回报率']
    y_cls = (y_reg > y_reg.median()).astype(int)

    # 模型训练
    reg_pipe, cls_pipe = build_pipeline()
    best_reg, best_cls = optimize_models(reg_pipe, cls_pipe, X, y_reg, y_cls)

    # 特征分析
    print("=== 回归模型特征分析 ===")
    reg_importance = plot_feature_analysis(best_reg, X, y_reg, 'reg')

    print("\n=== 分类模型特征分析 ===")
    cls_importance = plot_feature_analysis(best_cls, X, y_cls, 'cls')

    # 特征相关性分析
    features = [
        'ESG综合得分', '市净率（PB）', '现金比率', '国债利率', '沪深300收益',
        '研发强度', 'ROIC_3期变化', 'ESG_动量', '市场风险溢价', '杠杆调整PB', '股票回报率'
    ]
    plot_correlation_heatmap(df, features)

    # 策略回测
    df['预测信号'] = best_cls.predict(X)
    portfolio = df[df['预测信号'] == 1].groupby('年份')['股票回报率'].mean()
    benchmark = df.groupby('年份')['股票回报率'].mean()
    hs300 = df.groupby('年份')['沪深300收益'].mean()

    # 计算绩效指标
    port_annual, port_vol, port_sharpe, port_cum = calculate_performance(portfolio)
    bench_annual, bench_vol, bench_sharpe, bench_cum = calculate_performance(benchmark)
    hs300_annual, hs300_vol, hs300_sharpe, hs300_cum = calculate_performance(hs300)

    # 输出结果
    print(f"\n【策略绩效】")
    print(f"累计收益: {port_cum:.2%} 年化收益: {port_annual:.2%} 波动率: {port_vol:.2%} 夏普比率: {port_sharpe:.2f}")
    print(f"\n【基准绩效】")
    print(
        f"累计收益: {bench_cum:.2%} 年化收益: {bench_annual:.2%} 波动率: {bench_vol:.2%} 夏普比率: {bench_sharpe:.2f}")
    print(f"\n【沪深300】")
    print(
        f"累计收益: {hs300_cum:.2%} 年化收益: {hs300_annual:.2%} 波动率: {hs300_vol:.2%} 夏普比率: {hs300_sharpe:.2f}")

    # 可视化回测结果
    plt.figure(figsize=(12, 6))
    (portfolio + 1).cumprod().plot(label='ESG策略', linewidth=2)
    (benchmark + 1).cumprod().plot(label='市场基准', linestyle='--')
    (hs300 + 1).cumprod().plot(label='沪深300', linestyle=':')

    plt.title('策略累计收益对比 (2012-2023)', fontsize=14)
    plt.ylabel('累计收益率', fontsize=12)
    plt.xlabel('年份', fontsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()