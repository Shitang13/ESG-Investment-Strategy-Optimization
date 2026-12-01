# -*- coding: utf-8 -*-
"""
ESG投资策略机器学习优化实证分析
环境要求：Python 3.8+ | 需安装库：pandas, numpy, scikit-learn, xgboost, matplotlib
"""

import numpy as np
import pandas as pd
from sklearn import set_config
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
import matplotlib.pyplot as plt

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
set_config(transform_output="pandas")

# ==================== 数据加载 ====================
df = pd.read_excel('总数据.xlsx', sheet_name='Sheet1')

# ==================== 全局定义 ====================
numeric_cols = ['ESG综合得分', 'E得分', 'S得分', 'G得分', '股票回报率',
                '市盈率（PE）', '市净率（PB）', '研发费用率']


# ==================== 数据预处理 ====================
def clean_data(df):
    # 删除非数值型列和冗余列
    df = df.drop(['证券简称', '行业名称'], axis=1, errors='ignore')

    # 缺失值填充
    global numeric_cols
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    # 异常值处理（Z-Score方法）
    z_scores = (df[numeric_cols] - df[numeric_cols].mean()) / df[numeric_cols].std()
    df = df[(np.abs(z_scores) < 3).all(axis=1)]

    return df


cleaned_df = clean_data(df)

# ==================== 特征工程 ====================
# 时序特征
cleaned_df['ESG增长率'] = cleaned_df.groupby('证券代码')['ESG综合得分'].pct_change()

# 行业特征编码（确保处理正确的分类列）
encoded_df = pd.get_dummies(cleaned_df, columns=['行业代码'], prefix='IND')

# 交互特征
encoded_df['ESG*ROE'] = encoded_df['ESG综合得分'] * encoded_df['净资产收益率（ROE）']
encoded_df['E*研发强度'] = encoded_df['E得分'] * encoded_df['研发费用率']

# 特征标准化
scaler = StandardScaler()
scaled_features = scaler.fit_transform(encoded_df[numeric_cols])
encoded_df[numeric_cols] = scaled_features

# ==================== 模型构建 ====================
# 确保移除所有非数值型列
X = encoded_df.drop(['股票回报率', '证券代码', '年份'], axis=1).select_dtypes(include=np.number)
y = encoded_df['股票回报率']

# 数据集划分
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 参数网格
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10],
    'learning_rate': [0.01, 0.1]
}

# 模型训练
model = XGBRegressor()
grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error')
grid_search.fit(X_train, y_train)

# ==================== 实证分析 ====================
best_model = grid_search.best_estimator_
predictions = best_model.predict(X_test)

# 策略构建
top_30 = np.argsort(predictions)[-int(len(predictions) * 0.3):]
portfolio_return = y_test.iloc[top_30].mean()
benchmark_return = y_test.mean()

# ==================== 结果输出 ====================
print(f"""
=== 最佳模型参数 ===
{grid_search.best_params_}

=== 模型性能 ===
测试集R²得分: {best_model.score(X_test, y_test):.3f}

=== 策略表现 ===
机器学习策略平均收益: {portfolio_return:.4f}
传统策略平均收益: {benchmark_return:.4f}
超额收益: {portfolio_return - benchmark_return:.4f}
""")

# ==================== 可视化 ====================
feat_importances = pd.Series(best_model.feature_importances_, index=X.columns)
feat_importances.nlargest(10).plot(kind='barh', title='Top 10 Feature Importances')
plt.show()