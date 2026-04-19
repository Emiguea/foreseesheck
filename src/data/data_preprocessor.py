import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class DataPreprocessor:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.close_scaler = MinMaxScaler(feature_range=(0, 1))  # 专门用于收盘价的独立scaler
    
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
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 再次处理可能产生的缺失值
        df = df.dropna()
        
        return df
    
    def normalize_data(self, df, columns=['close', 'volume']):
        """
        数据归一化
        
        Args:
            df: 清洗后的数据
            columns: 需要归一化的列
            
        Returns:
            tuple: (归一化后的数据, 整体缩放器, 收盘价独立缩放器)
        """
        # 选择需要归一化的列
        data = df[columns].values
        
        # 拟合并转换数据
        scaled_data = self.scaler.fit_transform(data)
        
        # 同时为收盘价单独拟合一个独立的scaler，便于后续反归一化
        close_data = df[['close']].values
        self.close_scaler.fit(close_data)
        
        # 创建归一化后的数据框
        scaled_df = pd.DataFrame(scaled_data, columns=columns, index=df.index)
        
        return scaled_df, self.scaler, self.close_scaler
    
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