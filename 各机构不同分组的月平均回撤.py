import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import colors

# 读取ESG评分数据
esg_data = pd.read_excel('ESG评分.xlsx')

print('ESG评分数据基本信息：')
esg_data.info()

# 查看ESG评分数据集行数和列数
esg_rows, esg_columns = esg_data.shape

if esg_rows < 100 and esg_columns < 20:
    # 短表数据（行数少于100且列数少于20）查看全量数据信息
    print('ESG评分数据全部内容信息：')
    print(esg_data.to_csv(sep='\t', na_rep='nan'))
else:
    # 长表数据查看数据前几行信息
    print('ESG评分数据前几行内容信息：')
    print(esg_data.head().to_csv(sep='\t', na_rep='nan'))

# 读取股票涨跌数据
stock_data = pd.read_excel('股票涨跌数据.xlsx')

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

# 设置图片清晰度
plt.rcParams['figure.dpi'] = 300

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei']

# 将日期列转换为日期时间类型
stock_data['日期'] = pd.to_datetime(stock_data['日期'])

# 提取年份信息
stock_data['Year'] = stock_data['日期'].dt.year

# 筛选出2012 - 2020年的数据
filtered_stock_data = stock_data[(stock_data['Year'] >= 2012) & (stock_data['Year'] <= 2020)]

# 定义分组函数
def group_score(score):
    if score in [1, 2]:
        return '低分组'
    elif score in [3, 4]:
        return '中分组'
    elif score in [5, 6, 7]:
        return '高分组'

# 对每个机构的评分进行分组
for col in ['Huazheng_ESG_Score', 'Shangdao_ESG_Score', 'CNRDS_ESG_Score', 'Hexun_ESG_Score']:
    esg_data[col + '_group'] = esg_data[col].apply(group_score)

# 合并数据
merged_data = pd.merge(filtered_stock_data, esg_data, on=['Scode', 'Year'])

# 初始化结果存储字典
results = {}

# 遍历每个机构和分组
for col in ['Huazheng_ESG_Score', 'Shangdao_ESG_Score', 'CNRDS_ESG_Score', 'Hexun_ESG_Score']:
    for group in ['低分组', '中分组', '高分组']:
        group_data = merged_data[merged_data[col + '_group'] == group]
        monthly_returns = []
        total_funds = 1000000
        num_stocks = group_data['Scode'].nunique()
        investment_per_stock = total_funds / num_stocks
        for year in range(2012, 2021):
            for month in range(1, 13):
                month_data = group_data[(group_data['Year'] == year) & (group_data['日期'].dt.month == month)]
                if not month_data.empty:
                    monthly_return = sum(month_data['涨跌幅'] * investment_per_stock) / total_funds
                    total_funds += sum(month_data['涨跌幅'] * investment_per_stock)
                    monthly_returns.append(monthly_return)
                else:
                    monthly_returns.append(0)
        results[(col, group)] = monthly_returns


# 计算月平均回撤
average_drawdowns = {}
for group in ['低分组', '中分组', '高分组']:
    for col in ['Huazheng_ESG_Score', 'Shangdao_ESG_Score', 'CNRDS_ESG_Score', 'Hexun_ESG_Score']:
        y_values = results[(col, group)]
        drawdowns = []
        peak = 1
        for value in y_values:
            if 1 + value > peak:
                peak = 1 + value
            drawdown = (1 + value) / peak - 1
            if drawdown < 0:
                drawdowns.append(drawdown)
        if drawdowns:
            average_drawdown = sum(drawdowns) / len(y_values)
        else:
            average_drawdown = 0
        average_drawdowns[(col, group)] = average_drawdown

# 绘制月平均回撤图
plt.figure(figsize=(12, 6))
for group in ['低分组', '中分组', '高分组']:
    x = []
    y = []
    for i, col in enumerate(['Huazheng_ESG_Score', 'Shangdao_ESG_Score', 'CNRDS_ESG_Score', 'Hexun_ESG_Score']):
        x.append(f'{col}_{group}')
        y.append(average_drawdowns[(col, group)])

    min_index = y.index(min(y))
    min_value = min(y)

    plt.bar(x, y, color=colors)

    # 标注最小值
    plt.annotate(f"Min: {min_value:.4f}",
                 xy=(min_index, min_value),
                 xytext=(min_index, min_value - 0.0005),
                 arrowprops=dict(facecolor='black', shrink=0.05),
                 fontsize=8)

plt.xlabel('投资组合')
plt.xticks(rotation=45, ha='right')  # 设置横轴标签右对齐
plt.ylabel('月平均回撤')
plt.title('各投资组合月平均回撤')
plt.tick_params(axis='y', which='both', labelleft=True)  # 确保竖轴负号显示
plt.show()