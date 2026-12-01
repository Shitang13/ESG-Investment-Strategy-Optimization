import pandas as pd

# 读取文件
excel_file1 = pd.ExcelFile('/mnt/ESG评分1.xlsx')
excel_file2 = pd.ExcelFile('/mnt/股票涨跌数据.xlsx')

# 获取所有表名
sheet_names1 = excel_file1.sheet_names
sheet_names2 = excel_file2.sheet_names

# 获取指定工作表中的数据
df1 = excel_file1.parse('Sheet1')
df2 = excel_file2.parse('Sheet1')

# 查看数据的基本信息
print('df1基本信息：')
df1.info()

# 查看数据集行数和列数
rows, columns = df1.shape

if rows < 100 and columns < 20:
    # 短表数据（行数少于100且列数少于20）查看全量数据信息
    print('df1全部内容信息：')
    print(df1.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('df1前几行内容信息：')
    print(df1.head().to_csv(sep='\t', na_rep='nan'))

# 查看数据的基本信息
print('df2基本信息：')
df2.info()

# 查看数据集行数和列数
rows, columns = df2.shape

if rows < 100 and columns < 20:
    # 短表数据（行数少于100且列数少于20）查看全量数据信息
    print('df2全部内容信息：')
    print(df2.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('df2前几行内容信息：')
    print(df2.head().to_csv(sep='\t', na_rep='nan'))

import matplotlib.pyplot as plt

# 设置图片清晰度
plt.rcParams['figure.dpi'] = 300

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']

# 对Final_ESG_Score进行分组
def score_group(score):
    if 4 <= score <= 8:
        return '低分组'
    elif 9 <= score <= 12:
        return '中分组'
    else:
        return '高分组'

df1['分组'] = df1['Final_ESG_Score'].apply(score_group)

# 将df2的日期列转换为日期时间类型
df2['日期'] = pd.to_datetime(df2['日期'])

# 提取df2日期列的年份
df2['Year'] = df2['日期'].dt.year

# 合并两个数据框
merged_df = pd.merge(df1, df2, on=['Scode', 'Year', 'Coname'])

# 筛选2012 - 2020年的数据
selected_df = merged_df[(merged_df['Year'] >= 2012) & (merged_df['Year'] <= 2020)]

# 按分组和日期列进行分组，计算每个月的收益率
monthly_returns = selected_df.groupby(['分组', '日期'])['涨跌幅'].mean().reset_index()

# 创建一个空字典来存储每个分组的月收益率
portfolio_returns = {}

# 遍历每个分组，计算月收益率
for group in monthly_returns['分组'].unique():
    group_df = monthly_returns[monthly_returns['分组'] == group]
    group_df = group_df.sort_values(by='日期')

    # 计算月收益率
    returns = []
    total_funds = 100  # 初始资金100万
    for _, row in group_df.iterrows():
        monthly_return = total_funds *= (1 + row['涨跌幅'])
        total_funds += monthly_return
        returns.append(monthly_return / 100)

    portfolio_returns[group] = pd.Series(returns, index=group_df['日期'])

# 绘制月收益率折线图
plt.figure(figsize=(12, 6))
for group, returns in portfolio_returns.items():
    plt.plot(returns.index, returns, label=group)

# 设置x轴标签只显示年份
plt.xticks(rotation=45)
plt.gca().xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y'))

plt.xlabel('日期')
plt.ylabel('月收益率')
plt.title('不同投资策略的月收益率')
plt.legend()
plt.grid(True)

plt.show()

import matplotlib.pyplot as plt
import pandas as pd

# 设置图片清晰度
plt.rcParams['figure.dpi'] = 300

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']

# 对Final_ESG_Score进行分组
def score_group(score):
    if 4 <= score <= 8:
        return '低分组'
    elif 9 <= score <= 12:
        return '中分组'
    else:
        return '高分组'

df1['分组'] = df1['Final_ESG_Score'].apply(score_group)

# 将df2的日期列转换为日期时间类型
df2['日期'] = pd.to_datetime(df2['日期'])

# 提取df2日期列的年份
df2['Year'] = df2['日期'].dt.year

# 合并两个数据框
merged_df = pd.merge(df1, df2, on=['Scode', 'Year', 'Coname'])

# 筛选2012 - 2020年的数据
selected_df = merged_df[(merged_df['Year'] >= 2012) & (merged_df['Year'] <= 2020)]

# 按分组和日期列进行分组，计算每个月的收益率
monthly_returns = selected_df.groupby(['分组', '日期'])['涨跌幅'].mean().reset_index()

# 创建一个空字典来存储每个分组的月收益率
portfolio_returns = {}

# 遍历每个分组，计算月收益率
for group in monthly_returns['分组'].unique():
    group_df = monthly_returns[monthly_returns['分组'] == group]
    group_df = group_df.sort_values(by='日期')

    # 计算月收益率
    returns = []
    total_funds = 100  # 初始资金100万
    for _, row in group_df.iterrows():
        monthly_return = total_funds * row['涨跌幅']
        total_funds += monthly_return
        returns.append(monthly_return / 100)

    portfolio_returns[group] = pd.Series(returns, index=group_df['日期'])

# 计算各投资组合的月平均回撤
avg_drawdowns = {}
for group, returns in portfolio_returns.items():
    year_drawdowns = []
    for year in returns.index.year.unique():
        year_returns = returns[returns.index.year == year]
        drawdowns = []
        peak = 1  # 初始峰值设为1
        for return_value in year_returns:
            if 1 + return_value > peak:
                peak = 1 + return_value
            else:
                drawdown = (1 + return_value) / peak - 1
                drawdowns.append(drawdown)
        if drawdowns:
            year_drawdown = sum(drawdowns) / len(drawdowns)
        else:
            year_drawdown = 0
        year_drawdowns.append(year_drawdown)
    if year_drawdowns:
        avg_drawdown = sum(year_drawdowns) / len(year_drawdowns)
    else:
        avg_drawdown = 0
    avg_drawdowns[group] = avg_drawdown

# 绘制月平均回撤图
plt.figure(figsize=(12, 6))
plt.bar(avg_drawdowns.keys(), avg_drawdowns.values())

plt.xlabel('投资组合')
plt.ylabel('月平均回撤')
plt.title('各投资组合的月平均回撤')

for i, v in enumerate(avg_drawdowns.values()):
    plt.text(i, v, f'{v:.4f}', ha='center', va='bottom')

plt.show()