import pandas as pd
import matplotlib.pyplot as plt

# 读取ESG评分文件
excel_file_esg = pd.ExcelFile('/mnt/ESG评分.xlsx')

# 获取所有表名
sheet_names_esg = excel_file_esg.sheet_names
sheet_names_esg

# 获取指定工作表中的数据
df_esg = excel_file_esg.parse('Sheet1')

# 查看数据的基本信息
print('数据基本信息：')
df_esg.info()

# 查看数据集行数和列数
rows, columns = df_esg.shape

if rows < 100 and columns < 20:
    # 短表数据（行数少于100且列数少于20）查看全量数据信息
    print('数据全部内容信息：')
    print(df_esg.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('数据前几行内容信息：')
    print(df_esg.head().to_csv(sep='\t', na_rep='nan'))

# 读取股票涨跌数据文件
excel_file_stock = pd.ExcelFile('/mnt/股票涨跌数据（年度）.xlsx')

# 获取所有表名
sheet_names_stock = excel_file_stock.sheet_names
sheet_names_stock

# 获取指定工作表中的数据
df_stock = excel_file_stock.parse('Sheet1')

# 查看数据的基本信息
print('数据基本信息：')
df_stock.info()

# 查看数据集行数和列数
rows, columns = df_stock.shape

if rows < 100 and columns < 20:
    # 短表数据（行数少于100且列数少于20）查看全量数据信息
    print('数据全部内容信息：')
    print(df_stock.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('数据前几行内容信息：')
    print(df_stock.head().to_csv(sep='\t', na_rep='nan'))

import matplotlib.pyplot as plt

# 设置图片清晰度
plt.rcParams['figure.dpi'] = 300

# 正常显示中文
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']

# 定义分组函数
def score_group(score):
    if score in [1, 2]:
        return '低分组'
    elif score in [3, 4]:
        return '中分组'
    else:
        return '高分组'

# 对评分进行分组
df_esg['Huazheng_Group'] = df_esg['Huazheng_ESG_Score'].apply(score_group)
df_esg['Shangdao_Group'] = df_esg['Shangdao_ESG_Score'].apply(score_group)
df_esg['CNRDS_Group'] = df_esg['CNRDS_ESG_Score'].apply(score_group)
df_esg['Hexun_Group'] = df_esg['Hexun_ESG_Score'].apply(score_group)

# 合并两个数据集
merged_df = pd.merge(df_esg, df_stock, left_on=['Scode', 'Year'], right_on=['Scode', '年份'])

# 筛选2012 - 2020年的数据
selected_df = merged_df[(merged_df['Year'] >= 2012) & (merged_df['Year'] <= 2020)]

# 定义计算年收益率的函数
def calculate_return(group):
    initial_investment = 1000000
    num_stocks = len(group['Scode'].unique())
    investment_per_stock = initial_investment / num_stocks
    total_return = sum([investment_per_stock * (1 + change) for change in group['涨跌幅']])
    return (total_return - initial_investment) / initial_investment

# 计算各机构不同投资组合的年收益率
groups = ['Huazheng_Group', 'Shangdao_Group', 'CNRDS_Group', 'Hexun_Group']
results = {}
for group in groups:
    yearly_returns = selected_df.groupby(['Year', group]).apply(calculate_return).reset_index(name='年收益率')
    results[group] = yearly_returns

# 绘制每种投资组合的年收益率图
for group in groups:
    plt.figure(figsize=(10, 6))
    for portfolio in results[group][group].unique():
        subset = results[group][results[group][group] == portfolio]
        plt.plot(subset['Year'], subset['年收益率'], label=portfolio)
    plt.xlabel('年份')
    plt.xticks(rotation=45)
    plt.ylabel('年收益率')
    plt.title(f'{group}不同投资组合的年收益率')
    plt.legend()
    plt.show()