import pandas as pd
import numpy as np

class TechnicalIndicators:
    """
    技术指标计算类，用于计算RSI、MACD、KDJ等技术指标
    """
    
    @staticmethod
    def calculate_rsi(df, period=14, column='close'):
        """
        计算RSI（相对强弱指标）
        
        Args:
            df: 包含价格数据的DataFrame
            period: RSI周期，默认14天
            column: 用于计算RSI的价格列名，默认'close'
            
        Returns:
            pandas.Series: RSI值
        """
        # 计算价格变化
        delta = df[column].diff(1)
        
        # 计算收益和损失
        gain = delta.where(delta > 0, 0)
        loss = (-delta).where(delta < 0, 0)
        
        # 计算平均收益和平均损失
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        
        # 计算相对强度RS
        rs = avg_gain / avg_loss
        
        # 计算RSI
        rsi = 100 - (100 / (1 + rs))
        
        # 处理可能的无限值和NaN
        rsi = rsi.replace([np.inf, -np.inf], np.nan)
        
        return rsi
    
    @staticmethod
    def calculate_macd(df, fast_period=12, slow_period=26, signal_period=9, column='close'):
        """
        计算MACD（指数平滑异同移动平均线）
        
        Args:
            df: 包含价格数据的DataFrame
            fast_period: 快速EMA周期，默认12天
            slow_period: 慢速EMA周期，默认26天
            signal_period: 信号线周期，默认9天
            column: 用于计算MACD的价格列名，默认'close'
            
        Returns:
            tuple: (macd, signal_line, macd_histogram)
            - macd: MACD线（DIF）
            - signal_line: 信号线（DEA）
            - macd_histogram: MACD柱状图（MACD柱）
        """
        # 计算快速EMA和慢速EMA
        ema_fast = df[column].ewm(span=fast_period, adjust=False).mean()
        ema_slow = df[column].ewm(span=slow_period, adjust=False).mean()
        
        # 计算MACD线（DIF）
        macd = ema_fast - ema_slow
        
        # 计算信号线（DEA）
        signal_line = macd.ewm(span=signal_period, adjust=False).mean()
        
        # 计算MACD柱状图
        macd_histogram = macd - signal_line
        
        return macd, signal_line, macd_histogram
    
    @staticmethod
    def calculate_kdj(df, n=9, m1=3, m2=3):
        """
        计算KDJ指标
        
        Args:
            df: 包含价格数据的DataFrame，需要包含'high', 'low', 'close'列
            n: RSV周期，默认9天
            m1: K值平滑周期，默认3天
            m2: D值平滑周期，默认3天
            
        Returns:
            tuple: (k, d, j)
            - k: K值
            - d: D值
            - j: J值
        """
        # 计算N日内最低价和最高价
        low_n = df['low'].rolling(window=n).min()
        high_n = df['high'].rolling(window=n).max()
        
        # 计算RSV（未成熟随机值）
        rsv = (df['close'] - low_n) / (high_n - low_n) * 100
        rsv = rsv.fillna(50)  # 填充初始值
        
        # 计算K值
        k = rsv.ewm(alpha=1/m1, adjust=False).mean()
        
        # 计算D值
        d = k.ewm(alpha=1/m2, adjust=False).mean()
        
        # 计算J值
        j = 3 * k - 2 * d
        
        # 处理可能的无限值和NaN
        k = k.replace([np.inf, -np.inf], np.nan)
        d = d.replace([np.inf, -np.inf], np.nan)
        j = j.replace([np.inf, -np.inf], np.nan)
        
        return k, d, j
    
    @staticmethod
    def add_all_indicators(df, rsi_period=14, 
                           macd_fast=12, macd_slow=26, macd_signal=9,
                           kdj_n=9, kdj_m1=3, kdj_m2=3):
        """
        为DataFrame添加所有技术指标（RSI、MACD、KDJ）
        
        Args:
            df: 原始股票数据DataFrame
            rsi_period: RSI周期
            macd_fast: MACD快速周期
            macd_slow: MACD慢速周期
            macd_signal: MACD信号线周期
            kdj_n: KDJ的N周期
            kdj_m1: KDJ的M1周期
            kdj_m2: KDJ的M2周期
            
        Returns:
            pandas.DataFrame: 添加了技术指标的DataFrame
        """
        # 创建副本，避免修改原始数据
        result_df = df.copy()
        
        # 计算RSI
        result_df['rsi'] = TechnicalIndicators.calculate_rsi(result_df, period=rsi_period)
        
        # 计算MACD
        macd, signal_line, macd_hist = TechnicalIndicators.calculate_macd(
            result_df, fast_period=macd_fast, slow_period=macd_slow, signal_period=macd_signal
        )
        result_df['macd'] = macd
        result_df['macd_signal'] = signal_line
        result_df['macd_hist'] = macd_hist
        
        # 计算KDJ
        k, d, j = TechnicalIndicators.calculate_kdj(
            result_df, n=kdj_n, m1=kdj_m1, m2=kdj_m2
        )
        result_df['k'] = k
        result_df['d'] = d
        result_df['j'] = j
        
        # 处理NaN值（使用前向填充，然后用0填充剩余的NaN）
        result_df = result_df.ffill().fillna(0)
        
        return result_df
    
    @staticmethod
    def get_indicator_columns():
        """
        获取技术指标列名列表
        
        Returns:
            list: 技术指标列名列表
        """
        return ['rsi', 'macd', 'macd_signal', 'macd_hist', 'k', 'd', 'j']

if __name__ == "__main__":
    # 示例用法
    import sys
    sys.path.insert(0, '..')
    from src.data.data_fetcher import DataFetcher
    
    # 获取数据
    fetcher = DataFetcher()
    df = fetcher.fetch_stock_data('sh600000', '2023-01-01', '2023-12-31')
    
    if df is not None:
        # 添加技术指标
        df_with_indicators = TechnicalIndicators.add_all_indicators(df)
        
        # 显示结果
        print("原始数据列:", list(df.columns))
        print("添加指标后列:", list(df_with_indicators.columns))
        print("\n技术指标数据示例:")
        indicator_cols = TechnicalIndicators.get_indicator_columns()
        print(df_with_indicators[['date', 'close'] + indicator_cols].tail(20))
