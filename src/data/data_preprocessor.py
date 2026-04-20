import pandas as pd
import numpy as np
import os
import joblib  # 用于保存和加载sklearn的scaler
from sklearn.preprocessing import MinMaxScaler

class DataPreprocessor:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.close_scaler = MinMaxScaler(feature_range=(0, 1))  # 专门用于收盘价的独立scaler
        self.feature_columns = None  # 记录特征列顺序
        # 延迟导入技术指标模块
        self._indicators = None
    
    @property
    def indicators(self):
        """延迟加载技术指标模块"""
        if self._indicators is None:
            from src.utils.technical_indicators import TechnicalIndicators
            self._indicators = TechnicalIndicators
        return self._indicators
    
    def clean_data(self, df):
        """
        数据清洗
        
        Args:
            df: 原始股票数据 DataFrame
            
        Returns:
            pandas.DataFrame: 清洗后的数据
        """
        # 去除重复值
        df = df.drop_duplicates()
        
        # 处理缺失值
        df = df.dropna()
        
        # 确保数据类型正确
        numeric_cols = ['open', 'close', 'high', 'low', 'volume']
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 再次处理可能产生的缺失值
        df = df.dropna()
        
        return df
    
    def add_technical_indicators(self, df, use_rsi=True, use_macd=True, use_kdj=True,
                                   use_obv=True, use_volume_divergence=True):
        """
        添加技术指标
        
        Args:
            df: 清洗后的数据
            use_rsi: 是否使用RSI指标
            use_macd: 是否使用MACD指标
            use_kdj: 是否使用KDJ指标
            use_obv: 是否使用OBV（能量潮）指标
            use_volume_divergence: 是否使用量价背离特征
            
        Returns:
            pandas.DataFrame: 添加了技术指标的数据
        """
        # 如果不使用任何指标，直接返回原始数据
        if not use_rsi and not use_macd and not use_kdj and not use_obv and not use_volume_divergence:
            return df
        
        # 添加所有技术指标
        df_with_indicators = self.indicators.add_all_indicators(df)
        
        # 获取技术指标列名
        indicator_cols = []
        if use_rsi:
            indicator_cols.append('rsi')
        if use_macd:
            indicator_cols.extend(['macd', 'macd_signal', 'macd_hist'])
        if use_kdj:
            indicator_cols.extend(['k', 'd', 'j'])
        if use_obv:
            indicator_cols.extend(['obv', 'obv_ma', 'obv_divergence'])
        if use_volume_divergence:
            indicator_cols.extend(['price_change_pct', 'volume_change_pct', 'price_volume_divergence'])
        
        # 只保留基础数据和选中的技术指标
        # 基础数据列：open, close, high, low, volume
        base_cols = ['open', 'close', 'high', 'low', 'volume']
        cols_to_keep = base_cols + indicator_cols
        
        # 确保列存在
        cols_to_keep = [col for col in cols_to_keep if col in df_with_indicators.columns]
        
        return df_with_indicators[cols_to_keep]
    
    def fit_scaler(self, df, columns=None):
        """
        仅拟合缩放器（在训练集上），不进行转换
        这是为了避免数据泄露：缩放器只在训练集上学习参数
        
        Args:
            df: 用于拟合缩放器的数据（通常是训练集）
            columns: 需要归一化的列，如果为None则使用所有数值列
            
        Returns:
            tuple: (整体缩放器, 收盘价独立缩放器, 特征列名列表)
        """
        # 如果没有指定列，使用所有数值列
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # 确保'close'列在第一位，这样create_sequences可以正确工作
        if 'close' in columns:
            columns.remove('close')
            columns = ['close'] + columns
        
        # 记录特征列顺序
        self.feature_columns = columns
        
        # 选择需要归一化的列
        data = df[columns].values
        
        # 仅拟合缩放器，不进行转换
        self.scaler.fit(data)
        
        # 同时为收盘价单独拟合一个独立的scaler，便于后续反归一化
        if 'close' in df.columns:
            close_data = df[['close']].values
            self.close_scaler.fit(close_data)
        
        return self.scaler, self.close_scaler, self.feature_columns
    
    def transform_data(self, df):
        """
        使用已拟合的缩放器转换数据
        注意：必须先调用fit_scaler方法
        
        Args:
            df: 需要转换的数据
            
        Returns:
            pandas.DataFrame: 归一化后的数据
        """
        if self.feature_columns is None:
            raise ValueError("请先调用fit_scaler方法拟合缩放器")
        
        # 确保包含所有需要的列
        for col in self.feature_columns:
            if col not in df.columns:
                raise ValueError(f"缺少必要的列: {col}")
        
        # 选择需要归一化的列
        data = df[self.feature_columns].values
        
        # 使用已拟合的缩放器进行转换
        scaled_data = self.scaler.transform(data)
        
        # 创建归一化后的数据框
        scaled_df = pd.DataFrame(scaled_data, columns=self.feature_columns, index=df.index)
        
        return scaled_df
    
    def normalize_data(self, df, columns=None):
        """
        数据归一化（fit + transform）
        注意：此方法在整个数据集上拟合缩放器，可能导致数据泄露。
        建议使用 fit_scaler + transform_data 的方式，先在训练集上fit，再transform整个数据集。
        
        Args:
            df: 清洗后的数据（可能包含技术指标）
            columns: 需要归一化的列，如果为None则使用所有数值列
            
        Returns:
            tuple: (归一化后的数据, 整体缩放器, 收盘价独立缩放器)
        """
        # 如果没有指定列，使用所有数值列
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # 确保'close'列在第一位，这样create_sequences可以正确工作
        if 'close' in columns:
            columns.remove('close')
            columns = ['close'] + columns
        
        # 记录特征列顺序
        self.feature_columns = columns
        
        # 选择需要归一化的列
        data = df[columns].values
        
        # 拟合并转换数据
        scaled_data = self.scaler.fit_transform(data)
        
        # 同时为收盘价单独拟合一个独立的scaler，便于后续反归一化
        if 'close' in df.columns:
            close_data = df[['close']].values
            self.close_scaler.fit(close_data)
        
        # 创建归一化后的数据框
        scaled_df = pd.DataFrame(scaled_data, columns=columns, index=df.index)
        
        return scaled_df, self.scaler, self.close_scaler
    
    def get_feature_columns(self, use_rsi=True, use_macd=True, use_kdj=True):
        """
        获取特征列名列表
        
        Args:
            use_rsi: 是否使用RSI指标
            use_macd: 是否使用MACD指标
            use_kdj: 是否使用KDJ指标
            
        Returns:
            list: 特征列名列表
        """
        # 基础特征
        columns = ['close', 'volume']  # 基础特征
        # 也可以使用更多基础特征：columns = ['open', 'close', 'high', 'low', 'volume']
        
        # 添加技术指标
        if use_rsi:
            columns.append('rsi')
        if use_macd:
            columns.extend(['macd', 'macd_signal', 'macd_hist'])
        if use_kdj:
            columns.extend(['k', 'd', 'j'])
        
        return columns
    
    def create_sequences(self, data, seq_length):
        """
        创建时间序列样本
        
        Args:
            data: 归一化后的数据
            seq_length: 序列长度，即使用过去多少天的数据预测未来
            
        Returns:
            tuple: (特征数据X, 目标数据y)
        """
        X, y = [], []
        
        for i in range(len(data) - seq_length):
            # 提取特征序列
            seq_features = data[i:i+seq_length]
            X.append(seq_features)
            
            # 提取目标值（下一天的收盘价）
            y.append(data[i+seq_length][0])  # 假设第一列是收盘价
        
        # 转换为numpy数组
        X = np.array(X)
        y = np.array(y)
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2):
        """
        分割训练集和测试集
        
        Args:
            X: 特征数据
            y: 目标数据
            test_size: 测试集比例
            
        Returns:
            tuple: (X_train, y_train, X_test, y_test)
        """
        split_idx = int(len(X) * (1 - test_size))
        
        X_train, y_train = X[:split_idx], y[:split_idx]
        X_test, y_test = X[split_idx:], y[split_idx:]
        
        return X_train, y_train, X_test, y_test
    
    def save_scaler(self, filepath):
        """
        保存当前的scaler状态到文件
        
        重要：这是为了确保训练时和预测时使用相同的归一化参数
        训练时保存，预测时加载
        
        Args:
            filepath: 保存路径（不包含后缀，会自动添加后缀）
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # 保存整体scaler
        scaler_path = f"{filepath}_scaler.pkl"
        joblib.dump(self.scaler, scaler_path)
        
        # 保存收盘价独立scaler
        close_scaler_path = f"{filepath}_close_scaler.pkl"
        joblib.dump(self.close_scaler, close_scaler_path)
        
        # 保存特征列顺序
        feature_columns_path = f"{filepath}_feature_columns.pkl"
        joblib.dump(self.feature_columns, feature_columns_path)
        
        print(f"Scaler已保存到: {filepath}")
        print(f"  - 整体scaler: {scaler_path}")
        print(f"  - 收盘价scaler: {close_scaler_path}")
        print(f"  - 特征列: {self.feature_columns}")
    
    def load_scaler(self, filepath):
        """
        从文件加载scaler状态
        
        重要：这确保预测时使用与训练时相同的归一化参数
        预测时加载训练时保存的scaler
        
        Args:
            filepath: 保存路径（不包含后缀，与save_scaler时相同）
            
        Returns:
            bool: 是否加载成功
        """
        # 检查文件是否存在
        scaler_path = f"{filepath}_scaler.pkl"
        close_scaler_path = f"{filepath}_close_scaler.pkl"
        feature_columns_path = f"{filepath}_feature_columns.pkl"
        
        if not os.path.exists(scaler_path):
            print(f"警告: Scaler文件不存在: {scaler_path}")
            return False
        
        # 加载整体scaler
        self.scaler = joblib.load(scaler_path)
        
        # 加载收盘价独立scaler
        if os.path.exists(close_scaler_path):
            self.close_scaler = joblib.load(close_scaler_path)
        
        # 加载特征列顺序
        if os.path.exists(feature_columns_path):
            self.feature_columns = joblib.load(feature_columns_path)
        
        print(f"Scaler已从 {filepath} 加载")
        print(f"  - 特征列: {self.feature_columns}")
        
        return True
    
    def is_scaler_fitted(self):
        """
        检查scaler是否已经拟合
        
        Returns:
            bool: scaler是否已经拟合
        """
        # MinMaxScaler拟合后会有data_min_属性
        return hasattr(self.scaler, 'data_min_') and self.feature_columns is not None

if __name__ == "__main__":
    # 示例用法
    import os
    from data_fetcher import DataFetcher
    
    # 获取数据
    fetcher = DataFetcher()
    df = fetcher.fetch_stock_data('sh600000', '2020-01-01', '2023-12-31')
    
    # 预处理数据
    preprocessor = DataPreprocessor()
    
    # 清洗数据
    cleaned_df = preprocessor.clean_data(df)
    print(f"清洗后数据形状: {cleaned_df.shape}")
    
    # 归一化数据
    scaled_df, scaler = preprocessor.normalize_data(cleaned_df)
    print(f"归一化后数据形状: {scaled_df.shape}")
    print(f"归一化后数据示例:\n{scaled_df.head()}")
    
    # 创建序列
    seq_length = 10
    X, y = preprocessor.create_sequences(scaled_df.values, seq_length)
    print(f"序列数据形状 - X: {X.shape}, y: {y.shape}")
    
    # 分割数据
    X_train, y_train, X_test, y_test = preprocessor.split_data(X, y)
    print(f"训练集形状 - X: {X_train.shape}, y: {y_train.shape}")
    print(f"测试集形状 - X: {X_test.shape}, y: {y_test.shape}")