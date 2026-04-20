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
    def calculate_obv(df):
        """
        计算OBV（On-Balance Volume，能量潮指标）
        
        OBV是一种量价分析指标，将成交量与价格变动联系起来：
        - 当收盘价上涨时，OBV增加当天成交量
        - 当收盘价下跌时，OBV减少当天成交量
        - 当收盘价不变时，OBV不变
        
        OBV的应用：
        - 价格创新高，OBV也创新高 → 趋势确认，继续上涨概率大
        - 价格创新高，OBV未创新高 → 顶背离，可能见顶
        - 价格创新低，OBV也创新低 → 趋势确认，继续下跌概率大
        - 价格创新低，OBV未创新低 → 底背离，可能见底
        
        Args:
            df: 包含价格数据的DataFrame，需要包含'close'和'volume'列
            
        Returns:
            pandas.Series: OBV值
        """
        # 计算价格变化方向
        price_change = df['close'].diff()
        
        # 计算成交量变化方向
        # 当价格上涨时，成交量为正；价格下跌时，成交量为负
        volume_sign = np.where(price_change > 0, 1, 
                               np.where(price_change < 0, -1, 0))
        
        # 计算OBV：累积成交量
        obv = (volume_sign * df['volume']).cumsum()
        
        # 第一个值为NaN，用0填充
        obv = obv.fillna(0)
        
        return obv
    
    @staticmethod
    def calculate_obv_ma(df, obv_series, period=20):
        """
        计算OBV的移动平均线
        
        Args:
            df: 包含价格数据的DataFrame
            obv_series: OBV序列
            period: 移动平均周期，默认20天
            
        Returns:
            pandas.Series: OBV移动平均线
        """
        obv_ma = obv_series.rolling(window=period).mean()
        return obv_ma
    
    @staticmethod
    def calculate_volume_price_features(df, price_period=1, volume_period=1):
        """
        计算量价背离相关的特征
        
        量价背离是指价格与成交量之间的不一致关系：
        - 正背离（看涨信号）：价格下跌，但成交量增加（可能是底部信号）
        - 负背离（看跌信号）：价格上涨，但成交量减少（可能是顶部信号）
        
        Args:
            df: 包含价格数据的DataFrame，需要包含'close'和'volume'列
            price_period: 价格变化计算周期，默认1天
            volume_period: 成交量变化计算周期，默认1天
            
        Returns:
            tuple: (price_change_pct, volume_change_pct, price_volume_divergence)
            - price_change_pct: 价格变化百分比
            - volume_change_pct: 成交量变化百分比
            - price_volume_divergence: 量价背离信号（1=正背离，-1=负背离，0=无背离）
        """
        # 计算价格变化百分比
        price_change = df['close'].pct_change(periods=price_period)
        
        # 计算成交量变化百分比
        volume_change = df['volume'].pct_change(periods=volume_period)
        
        # 计算量价背离
        # 正背离：价格下跌 (<= -0.01即1%)，但成交量增加 (>= 0.01即1%)
        # 负背离：价格上涨 (>= 0.01即1%)，但成交量减少 (<= -0.01即1%)
        # 无背离：其他情况
        
        divergence = np.where(
            (price_change <= -0.01) & (volume_change >= 0.01), 1,  # 正背离（看涨）
            np.where(
                (price_change >= 0.01) & (volume_change <= -0.01), -1,  # 负背离（看跌）
                0  # 无背离
            )
        )
        
        # 转换为Series
        price_change_pct = pd.Series(price_change, index=df.index, name='price_change_pct')
        volume_change_pct = pd.Series(volume_change, index=df.index, name='volume_change_pct')
        price_volume_divergence = pd.Series(divergence, index=df.index, name='price_volume_divergence')
        
        return price_change_pct, volume_change_pct, price_volume_divergence
    
    @staticmethod
    def calculate_obv_divergence(df, obv_series, period=10):
        """
        计算OBV与价格的背离信号
        
        这是更精确的OBV背离检测方法：
        - 顶背离：价格创新高，但OBV未创新高（看跌信号）
        - 底背离：价格创新低，但OBV未创新低（看涨信号）
        
        Args:
            df: 包含价格数据的DataFrame
            obv_series: OBV序列
            period: 检测背离的周期，默认10天
            
        Returns:
            pandas.Series: OBV背离信号（1=底背离，-1=顶背离，0=无背离）
        """
        # 计算周期内的价格高点和低点
        price_high = df['close'].rolling(window=period).max()
        price_low = df['close'].rolling(window=period).min()
        
        # 计算周期内的OBV高点和低点
        obv_high = obv_series.rolling(window=period).max()
        obv_low = obv_series.rolling(window=period).min()
        
        # 检测顶背离：价格创新高，但OBV未创新高
        # 当前价格 == 周期内最高价，且当前OBV < 周期内最高价
        top_divergence = (df['close'] == price_high) & (obv_series < obv_high)
        
        # 检测底背离：价格创新低，但OBV未创新低
        # 当前价格 == 周期内最低价，且当前OBV > 周期内最低价
        bottom_divergence = (df['close'] == price_low) & (obv_series > obv_low)
        
        # 生成背离信号
        divergence = np.where(
            bottom_divergence, 1,  # 底背离（看涨）
            np.where(
                top_divergence, -1,  # 顶背离（看跌）
                0
            )
        )
        
        divergence_series = pd.Series(divergence, index=df.index, name='obv_divergence')
        
        return divergence_series
    
    @staticmethod
    def add_all_indicators(df, rsi_period=14, 
                           macd_fast=12, macd_slow=26, macd_signal=9,
                           kdj_n=9, kdj_m1=3, kdj_m2=3,
                           obv_ma_period=20, obv_divergence_period=10,
                           price_change_period=1, volume_change_period=1):
        """
        为DataFrame添加所有技术指标（RSI、MACD、KDJ、OBV、量价背离）
        
        Args:
            df: 原始股票数据DataFrame
            rsi_period: RSI周期
            macd_fast: MACD快速周期
            macd_slow: MACD慢速周期
            macd_signal: MACD信号线周期
            kdj_n: KDJ的N周期
            kdj_m1: KDJ的M1周期
            kdj_m2: KDJ的M2周期
            obv_ma_period: OBV移动平均周期
            obv_divergence_period: OBV背离检测周期
            price_change_period: 价格变化计算周期
            volume_change_period: 成交量变化计算周期
            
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
        
        # 计算OBV（能量潮）
        obv = TechnicalIndicators.calculate_obv(result_df)
        result_df['obv'] = obv
        
        # 计算OBV移动平均线
        result_df['obv_ma'] = TechnicalIndicators.calculate_obv_ma(result_df, obv, period=obv_ma_period)
        
        # 计算OBV背离信号
        result_df['obv_divergence'] = TechnicalIndicators.calculate_obv_divergence(
            result_df, obv, period=obv_divergence_period
        )
        
        # 计算量价背离特征
        price_change_pct, volume_change_pct, price_volume_divergence = TechnicalIndicators.calculate_volume_price_features(
            result_df, 
            price_period=price_change_period, 
            volume_period=volume_change_period
        )
        result_df['price_change_pct'] = price_change_pct
        result_df['volume_change_pct'] = volume_change_pct
        result_df['price_volume_divergence'] = price_volume_divergence
        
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
        return [
            # 价格动量指标
            'rsi', 
            'macd', 'macd_signal', 'macd_hist', 
            'k', 'd', 'j',
            # 成交量指标
            'obv', 'obv_ma', 'obv_divergence',
            # 量价背离指标
            'price_change_pct', 'volume_change_pct', 'price_volume_divergence'
        ]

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
