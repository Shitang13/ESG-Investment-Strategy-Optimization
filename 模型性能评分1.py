# -*- coding: utf-8 -*-
"""
ESG投资策略优化（最终稳定版）——解决样式与字体问题
"""
from pathlib import Path
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn import set_config
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (mean_squared_error, r2_score,
                             accuracy_score, f1_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBRegressor

# ==================== 全局字体配置 ====================
FONT_PATH = 'simhei.ttf'
if not Path(FONT_PATH).exists():
    raise FileNotFoundError(f"请下载SimHei字体并重命名为'{FONT_PATH}'放入项目目录")

# 注册字体到系统
font_prop = fm.FontProperties(fname=FONT_PATH)
fm.fontManager.addfont(FONT_PATH)
mpl.rcParams['font.family'] = font_prop.get_name()
plt.rcParams['axes.unicode_minus'] = False

# ==================== 全局样式设置 ====================
sns.set_style("whitegrid", {
    'font.family': font_prop.get_name(),
    'axes.unicode_minus': False
})

plt.rcParams.update({
    'font.size': 9,
    'axes.titlesize': 11,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'figure.figsize': (7, 4.5),
    'grid.linestyle': '--',
    'grid.alpha': 0.6
})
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

    missing_cols = [col for col in keep_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"缺失必要字段: {missing_cols}")

    df = df[keep_cols].copy()

    # 合并宏观数据
    macro_df = load_macro_data()
    df = pd.merge(df, macro_df, on='年份', how='left', validate='m:1')

    # 异常值处理（分行业处理）
    numeric_cols = [col for col in keep_cols if col not in ['证券代码', '年份', '行业代码', '行业名称']]
    for col in numeric_cols:
        try:
            q_low = df.groupby('行业代码')[col].transform(lambda x: x.quantile(0.05))
            q_high = df.groupby('行业代码')[col].transform(lambda x: x.quantile(0.95))
            df[col] = np.where(df[col].between(q_low, q_high), df[col], np.nan)
            df[col] = df.groupby('行业代码')[col].transform(lambda x: x.fillna(x.median()))
        except Exception as e:
            print(f"字段 {col} 处理异常: {str(e)}")

    return df


# ==================== 特征工程 ====================
def create_features(df):
    eps = 1e-6
    df['研发强度'] = df['研发费用率'] / (df['现金比率'] + eps)

    # 行业特征
    df['行业ROE分位'] = df.groupby('行业代码')['净资产收益率（ROE）'].transform(
        lambda x: pd.qcut(x, 5, labels=False, duplicates='drop').fillna(-1).astype(int))

    # 时序特征
    df = df.sort_values(['证券代码', '年份'])
    for col in ['投入资本回报率（ROIC）', 'ESG综合得分']:
        df[f'{col}_3期变化'] = df.groupby('证券代码')[col].transform(
            lambda x: x.pct_change(3).fillna(0).clip(-1, 1))

    # 缺失值填充
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    return df


# ==================== 模型构建 ====================
def build_pipeline():
    numeric_features = [
        'ESG综合得分', '市净率（PB）', '市盈率（PE）', '市销率（PS）',
        '现金比率', '流动比率', '营运资金', '研发强度', '盈利能力',
        '成长机会', '投入资本回报率（ROIC）_3期变化', 'ESG综合得分_3期变化',
        '净资产收益率（ROE）', '投入资本回报率（ROIC）', '主营收入增长率'
    ]

    categorical_features = ['行业代码', '行业ROE分位']

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='infrequent_if_exist', sparse_output=False), categorical_features)
    ], verbose_feature_names_out=False)

    return (
        Pipeline([('pre', preprocessor), ('reg', XGBRegressor())]),
        Pipeline([('pre', preprocessor), ('cls', LGBMClassifier(verbosity=-1))])
    )


# ==================== 模型优化与评估 ====================
def evaluate_model(model, X, y, model_type='reg'):
    y_pred = model.predict(X)
    metrics = {}

    if model_type == 'reg':
        metrics['MSE'] = mean_squared_error(y, y_pred)
        metrics['R2'] = r2_score(y, y_pred)
    else:
        metrics['ACC'] = accuracy_score(y, y_pred)
        metrics['F1'] = f1_score(y, y_pred)
        metrics['AUC'] = roc_auc_score(y, y_pred)
    return metrics


def optimize_models(reg_pipe, cls_pipe, X_train, y_reg_train, y_cls_train):
    tscv = TimeSeriesSplit(n_splits=3)

    # 回归模型优化
    reg_grid = GridSearchCV(
        reg_pipe,
        {
            'reg__n_estimators': [200, 300],
            'reg__max_depth': [3, 5],
            'reg__learning_rate': [0.05, 0.1]
        },
        cv=tscv,
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )

    # 分类模型优化
    cls_grid = GridSearchCV(
        cls_pipe,
        {
            'cls__num_leaves': [31, 63],
            'cls__min_child_samples': [20, 50],
            'cls__learning_rate': [0.05, 0.1]
        },
        cv=tscv,
        scoring='roc_auc',
        n_jobs=-1
    )

    reg_grid.fit(X_train, y_reg_train)
    cls_grid.fit(X_train, y_cls_train)

    return reg_grid.best_estimator_, cls_grid.best_estimator_


# ==================== 可视化模块 ====================
def generate_performance_table(performance_data):
    df = pd.DataFrame(performance_data).T
    df.columns = ['年化收益', '波动率', '夏普比率', '累计收益', '最大回撤', 'MSE', 'R2', 'ACC', 'F1', 'AUC']

    # 格式化数值
    df[['年化收益', '波动率', '累计收益', '最大回撤', 'MSE', 'R2']] = df[['年化收益', '波动率', '累计收益', '最大回撤',
                                                                          'MSE', 'R2']].round(4) * 100
    df[['ACC', 'F1', 'AUC']] = df[['ACC', 'F1', 'AUC']].round(4)

    # 生成表格
    fig, ax = plt.subplots(figsize=(10, 3), dpi=150)
    ax.axis('off')

    table_data = []
    for strategy in df.index:
        row = [
            f"{df.loc[strategy, '年化收益']:.1f}%",
            f"{df.loc[strategy, '波动率']:.1f}%",
            f"{df.loc[strategy, '夏普比率']:.2f}",
            f"{df.loc[strategy, '累计收益']:.1f}%",
            f"{df.loc[strategy, '最大回撤']:.1f}%",
            f"{df.loc[strategy, 'MSE']:.1f}",
            f"{df.loc[strategy, 'R2']:.1f}%",
            f"{df.loc[strategy, 'ACC']:.1%}",
            f"{df.loc[strategy, 'F1']:.1%}",
            f"{df.loc[strategy, 'AUC']:.1%}"
        ]
        table_data.append(row)

    # 创建表格时指定字体属性
    table = ax.table(
        cellText=table_data,
        rowLabels=df.index,
        colLabels=df.columns,
        loc='center',
        cellLoc='center',
        colWidths=[0.1] * 10,
        cellColours=[[(0.95, 0.95, 0.95)] * len(df.columns)] * len(df.index)  # 添加背景色提高可读性
    )

    # 设置表格字体（兼容不同matplotlib版本）
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for key, cell in table.get_celld().items():
        text = cell.get_text()
        text.set_fontproperties(font_prop)  # 正确设置字体属性到文本对象

    plt.savefig('performance_comparison.png', bbox_inches='tight', dpi=300)
    plt.close()

def plot_radar_chart(metrics_dict):
    """分类模型性能雷达图"""
    labels = ['ACC', 'F1', 'AUC']
    stats = [metrics_dict[k] * 100 for k in labels]

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    stats += [stats[0]]  # 闭合图形
    angles = np.concatenate([angles, [angles[0]]])

    fig = plt.figure(figsize=(6, 6), dpi=150)
    ax = fig.add_subplot(111, polar=True)

    ax.plot(angles, stats, 'o-', linewidth=2, color='#2ca02c')
    ax.fill(angles, stats, color='#2ca02c', alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontproperties=font_prop)
    ax.set_yticklabels([])
    ax.set_title('分类模型性能雷达图', fontproperties=font_prop, pad=20)

    plt.savefig('radar_chart.png', bbox_inches='tight', dpi=300)
    plt.close()


# ==================== 绩效计算 ====================
def calculate_performance(returns):
    """计算投资组合绩效指标"""
    if len(returns) == 0:
        return (0.0,) * 5  # 返回5个零值元组

    valid_returns = returns[(returns >= -1) & (returns <= 2)]
    if len(valid_returns) < len(returns):
        print(f"过滤异常收益率数据: {len(returns) - len(valid_returns)}条")

    cumulative_return = (valid_returns + 1).prod() - 1
    years = len(valid_returns)
    annual_return = (1 + cumulative_return) ** (1 / years) - 1 if years > 0 else 0
    volatility = valid_returns.std()
    sharpe = annual_return / volatility if volatility != 0 else 0

    # 最大回撤计算
    cum_returns = (valid_returns.sort_index() + 1).cumprod()
    peak = cum_returns.cummax()
    drawdown = (cum_returns - peak) / peak
    max_drawdown = drawdown.min()

    return (annual_return, volatility, sharpe, cumulative_return, max_drawdown)


# ==================== 主程序执行 ====================
if __name__ == "__main__":
    try:
        # 数据准备
        df = preprocess_data('总数据.xlsx')
        df = create_features(df)

        # 时间序列分割
        train_mask = df['年份'].between(2012, 2019)
        test_mask = df['年份'].between(2020, 2023)

        # 特征配置
        feature_columns = [
            'ESG综合得分', '市净率（PB）', '市盈率（PE）', '市销率（PS）',
            '现金比率', '流动比率', '营运资金', '研发强度',
            '投入资本回报率（ROIC）_3期变化', '行业代码', '行业ROE分位',
            '主营收入增长率', '盈利能力', '成长机会', 'ESG综合得分_3期变化',
            '净资产收益率（ROE）', '投入资本回报率（ROIC）'
        ]

        # 数据分割
        X_train = df[train_mask][feature_columns]
        X_test = df[test_mask][feature_columns]
        y_reg_train = df[train_mask]['股票回报率']
        y_reg_test = df[test_mask]['股票回报率']
        y_cls_train = (y_reg_train > y_reg_train.median()).astype(int)
        y_cls_test = (y_reg_test > y_reg_train.median()).astype(int)

        # 模型训练
        reg_pipe, cls_pipe = build_pipeline()
        print("\n=== 开始模型训练 ===")
        best_reg, best_cls = optimize_models(reg_pipe, cls_pipe, X_train, y_reg_train, y_cls_train)

        # 模型评估
        reg_metrics = {
            'train': evaluate_model(best_reg, X_train, y_reg_train, 'reg'),
            'test': evaluate_model(best_reg, X_test, y_reg_test, 'reg')
        }
        cls_metrics = {
            'test': evaluate_model(best_cls, X_test, y_cls_test, 'cls')
        }

        # 生成信号
        df['预测信号'] = 0
        df.loc[test_mask, '预测信号'] = best_cls.predict(X_test)

        # 绩效计算
        portfolio_returns = df[df['预测信号'] == 1].groupby('年份')['股票回报率'].mean()
        benchmark_returns = df.groupby('年份')['股票回报率'].mean()

        performance_data = {
            'ESG策略': calculate_performance(portfolio_returns) + (
                reg_metrics['test']['MSE'],
                reg_metrics['test']['R2'],
                cls_metrics['test']['ACC'],
                cls_metrics['test']['F1'],
                cls_metrics['test']['AUC']
            ),
            '市场基准': calculate_performance(benchmark_returns) + (0, 0, 0, 0, 0)
        }

        # 筛选测试期间被选中的股票
        selected_stocks = df[test_mask & (df['预测信号'] == 1)].copy()


        # 计算每只股票的累计回报率和持有年份数
        def calculate_returns(group):
            cum_return = (1 + group['股票回报率']).prod() - 1
            years = group['年份'].nunique()
            annualized_return = (1 + cum_return)**(1 / years) - 1 if years > 0 else 0
            return pd.Series({
                '累计回报率(%)': cum_return * 100,
                '年均回报率(%)': annualized_return * 100,
                '持有年份': years
            })


        # 生成股票绩效数据
        stock_performance = (selected_stocks.groupby(['证券代码', '行业名称'])
                             .apply(calculate_returns)
                             .reset_index())

        # 筛选并排序前十股票
        top_10_stocks = (stock_performance
        .sort_values('年均回报率(%)', ascending=False)
        .head(10)
        [['证券代码', '行业名称', '年均回报率(%)', '累计回报率(%)', '持有年份']])

        # 格式化数值显示
        top_10_stocks['年均回报率(%)'] = top_10_stocks['年均回报率(%)'].round(2)
        top_10_stocks['累计回报率(%)'] = top_10_stocks['累计回报率(%)'].round(2)

        # 保存到独立文件
        top_10_stocks.to_excel('最佳十只股票.xlsx', index=False)

        # 输出结果
        print("\n=== 最佳十只股票（按年化回报率排序） ===")
        print(top_10_stocks.to_string(index=False))

        # 可视化输出
        generate_performance_table(performance_data)
        plot_radar_chart(cls_metrics['test'])
        df.to_excel('ESG策略结果.xlsx', index=False)

        print("\n=== 分析完成 ===")
        print("输出文件:")
        print("- ESG策略结果.xlsx")
        print("- performance_comparison.png")
        print("- radar_chart.png")

    except Exception as e:
        print(f"\n程序执行错误: {str(e)}")
        raise