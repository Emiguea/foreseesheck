import akshare as ak
import pandas as pd
import os

class DataFetcher:
    def __init__(self, data_dir='./data'):
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
    
    def fetch_stock_data(self, symbol, start_date, end_date):
        """
        获取股票历史数据
        
        Args:
            symbol: 股票代码，如 'sh600000'（浦发银行）
            start_date: 开始日期，格式 'YYYY-MM-DD'
            end_date: 结束日期，格式 'YYYY-MM-DD'
            
        Returns:
            pandas.DataFrame: 包含股票历史数据的 DataFrame
        """
        try:
            # 使用 akshare 获取股票历史数据
            stock_zh_a_hist_df = ak.stock_zh_a_hist(
                symbol=symbol,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust="qfq"  # 前复权
            )
            
            # 重命名列名，使其更清晰
            stock_zh_a_hist_df.rename(columns={
                '日期': 'date',
                '开盘': 'open',
                '收盘': 'close',
                '最高': 'high',
                '最低': 'low',
                '成交量': 'volume',
                '成交额': 'amount',
                '振幅': 'amplitude',
                '涨跌幅': 'pct_change',
                '涨跌额': 'change',
                '换手率': 'turnover'
            }, inplace=True)
            
            # 转换日期格式
            stock_zh_a_hist_df['date'] = pd.to_datetime(stock_zh_a_hist_df['date'])
            
            # 按日期排序
            stock_zh_a_hist_df.sort_values('date', inplace=True)
            
            # 保存数据到 CSV 文件
            file_path = os.path.join(self.data_dir, f'{symbol}_{start_date}_{end_date}.csv')
            stock_zh_a_hist_df.to_csv(file_path, index=False, encoding='utf-8-sig')
            print(f"数据已保存到: {file_path}")
            
            return stock_zh_a_hist_df
        except Exception as e:
            print(f"获取数据失败: {e}")
            return None
    
    def get_stock_list(self):
        """
        获取A股股票列表
        
        Returns:
            pandas.DataFrame: 包含股票列表的 DataFrame
        """
        try:
            stock_info_a_code_name_df = ak.stock_info_a_code_name()
            return stock_info_a_code_name_df
        except Exception as e:
            print(f"获取股票列表失败: {e}")
            return None

if __name__ == "__main__":
    # 示例用法
    fetcher = DataFetcher()
    
    # 获取股票数据
    df = fetcher.fetch_stock_data('sh600000', '2020-01-01', '2023-12-31')
    print(df.head())
    
    # 获取股票列表
    stock_list = fetcher.get_stock_list()
    print(stock_list.head())