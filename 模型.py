from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np
import pandas as pd

# 加载 ESG 评分数据
esg_data = pd.read_excel('/mnt/ESG评分1.xlsx')

# 查看 ESG 评分数据基本信息
print('ESG评分数据基本信息：')
esg_data.info()

# 查看 ESG 评分数据集行数和列数
esg_rows, esg_columns = esg_data.shape

if esg_rows < 100 and esg_columns < 20:
    # 短表数据（行数少于100且列数少于20）查看全量数据信息
    print('ESG评分数据全部内容信息：')
    print(esg_data.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('ESG评分数据前几行内容信息：')
    print(esg_data.head().to_csv(sep='\t', na_rep='nan'))

# 加载股票涨跌数据
stock_data = pd.read_excel('/mnt/股票涨跌数据（年度）.xlsx')

# 加载 2012 - 2024 年国有行定期存款利率数据
deposit_rate_data = pd.read_excel('/mnt/2012-2024 年国有行定期存款利率（%）.xlsx')

# 加载国债年均收益数据
treasury_bond_data = pd.read_excel('/mnt/国债年均收益（2012-2024年）.xlsx')

# 加载沪深 300 数据
hs300_data = pd.read_excel('/mnt/沪深300（2012-2024）.xlsx')

# 查看股票涨跌数据基本信息
print('股票涨跌数据基本信息：')
stock_data.info()

# 查看股票涨跌数据集行数和列数
stock_rows, stock_columns = stock_data.shape

if stock_rows < 100 and stock_columns < 20:
    # 短表数据（行数少于100且列数少于20）查看全量数据信息
    print('股票涨跌数据全部内容信息：')
    print(stock_data.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('股票涨跌数据前几行内容信息：')
    print(stock_data.head().to_csv(sep='\t', na_rep='nan'))

# 查看 2012 - 2024 年国有行定期存款利率数据基本信息
print('2012 - 2024 年国有行定期存款利率数据基本信息：')
deposit_rate_data.info()

# 查看 2012 - 2024 年国有行定期存款利率数据集行数和列数
deposit_rate_rows, deposit_rate_columns = deposit_rate_data.shape

if deposit_rate_rows < 100 and deposit_rate_columns < 20:
    # 短表数据（行数少于100且列数少于20）查看全量数据信息
    print('2012 - 2024 年国有行定期存款利率数据全部内容信息：')
    print(deposit_rate_data.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('2012 - 2024 年国有行定期存款利率数据前几行内容信息：')
    print(deposit_rate_data.head().to_csv(sep='\t', na_rep='nan'))

# 查看国债年均收益数据基本信息
print('国债年均收益数据基本信息：')
treasury_bond_data.info()

# 查看国债年均收益数据集行数和列数
treasury_bond_rows, treasury_bond_columns = treasury_bond_data.shape

if treasury_bond_rows < 100 and treasury_bond_columns < 20:
    # 短表数据（行数少于100且列数少于20）查看全量数据信息
    print('国债年均收益数据全部内容信息：')
    print(treasury_bond_data.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('国债年均收益数据前几行内容信息：')
    print(treasury_bond_data.head().to_csv(sep='\t', na_rep='nan'))

# 查看沪深 300 数据基本信息
print('沪深 300 数据基本信息：')
hs300_data.info()

# 查看沪深 300 数据集行数和列数
hs300_rows, hs300_columns = hs300_data.shape

if hs300_rows < 100 and hs300_columns < 20:
    # 短表数据（行数少于100且列数少于20）查看全量数据信息
    print('沪深 300 数据全部内容信息：')
    print(hs300_data.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('沪深 300 数据前几行内容信息：')
    print(hs300_data.head().to_csv(sep='\t', na_rep='nan'))


# 合并 ESG 评分数据和股票涨跌数据
merged_data = pd.merge(esg_data, stock_data, on=['Scode', 'Coname', 'Year'])

# 提取特征和目标变量
X = merged_data[['Final_ESG_Score']]
y = merged_data['涨跌幅']

# 划分训练集、验证集和测试集
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# 选择随机森林模型
model = RandomForestRegressor(random_state=42)

# 训练模型
model.fit(X_train, y_train)

# 在验证集上进行预测
y_val_pred = model.predict(X_val)

# 计算验证集上的均方误差
mse_val = mean_squared_error(y_val, y_val_pred)
print(f'验证集上的均方误差: {mse_val}')

# 在测试集上进行预测
y_test_pred = model.predict(X_test)

# 计算测试集上的均方误差
mse_test = mean_squared_error(y_test, y_test_pred)
print(f'测试集上的均方误差: {mse_test}')

# 假设传统投资组合的收益率为沪深 300 的平均收益率
traditional_return = hs300_data['年度涨跌幅'].mean()

# 计算预测投资组合的收益率（假设简单平均）
predicted_return = np.mean(y_test_pred)

print(f'传统投资组合的收益率: {traditional_return}')
print(f'预测投资组合的收益率: {predicted_return}')

# 计算回撤（简单假设为最大跌幅）
def calculate_drawdown(returns):
    cumulative_returns = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cumulative_returns)
    drawdown = 1 - cumulative_returns / running_max
    return np.max(drawdown)

traditional_drawdown = calculate_drawdown(hs300_data['年度涨跌幅'])
predicted_drawdown = calculate_drawdown(y_test_pred)

print(f'传统投资组合的回撤: {traditional_drawdown}')
print(f'预测投资组合的回撤: {predicted_drawdown}')