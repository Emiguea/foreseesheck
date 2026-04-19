import numpy as np
import pandas as pd
from src.data.data_fetcher import DataFetcher
from src.data.data_preprocessor import DataPreprocessor
from src.model.lstm_model import LSTMModel
from src.model.gru_model import GRUModel
from src.model.rnn_model import RNNModel

class TrainPredict:
    def __init__(self, data_dir='./data', model_dir='./models', model_type='LSTM'):
        self.fetcher = DataFetcher(data_dir)
        self.preprocessor = DataPreprocessor()
        self.model_type = model_type.upper()
        self.model_dir = model_dir
        
        # 根据模型类型选择相应的模型
        if self.model_type == 'LSTM':
            self.model = LSTMModel(model_dir)
        elif self.model_type == 'GRU':
            self.model = GRUModel(model_dir)
        elif self.model_type == 'RNN':
            self.model = RNNModel(model_dir)
        else:
            raise ValueError(f"不支持的模型类型: {model_type}，支持的类型: LSTM, GRU, RNN")
    
    def run_pipeline(self, symbol, start_date, end_date, seq_length=10, epochs=50, batch_size=32,
                       use_rsi=True, use_macd=True, use_kdj=True):
        """
        完整的训练与预测流程
        
        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            seq_length: 序列长度
            epochs: 训练轮数
            batch_size: 批次大小
            use_rsi: 是否使用RSI指标
            use_macd: 是否使用MACD指标
            use_kdj: 是否使用KDJ指标
            
        Returns:
            dict: 包含训练历史、预测结果和评估指标的字典
        """
        # 1. 获取数据
        print(f"获取股票 {symbol} 的历史数据...")
        df = self.fetcher.fetch_stock_data(symbol, start_date, end_date)
        if df is None:
            print("数据获取失败，退出流程")
            return None
        
        # 2. 数据预处理
        print("数据预处理中...")
        cleaned_df = self.preprocessor.clean_data(df)
        
        # 添加技术指标（如果使用）
        if use_rsi or use_macd or use_kdj:
            print("添加技术指标中...")
            cleaned_df = self.preprocessor.add_technical_indicators(
                cleaned_df, use_rsi=use_rsi, use_macd=use_macd, use_kdj=use_kdj
            )
            indicator_info = []
            if use_rsi: indicator_info.append("RSI")
            if use_macd: indicator_info.append("MACD")
            if use_kdj: indicator_info.append("KDJ")
            print(f"使用技术指标: {', '.join(indicator_info)}")
            print(f"特征列: {list(cleaned_df.columns)}")
        
        # 归一化数据
        scaled_df, scaler, close_scaler = self.preprocessor.normalize_data(cleaned_df)
        X, y = self.preprocessor.create_sequences(scaled_df.values, seq_length)
        X_train, y_train, X_test, y_test = self.preprocessor.split_data(X, y)
        
        print(f"训练集形状: {X_train.shape}, 测试集形状: {X_test.shape}")
        
        # 3. 构建模型
        print(f"构建 {self.model_type} 模型...")
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model.build_model(input_shape)
        
        # 4. 训练模型
        print("训练模型中...")
        history = self.model.train(X_train, y_train, epochs=epochs, batch_size=batch_size)
        
        # 5. 预测
        print("预测中...")
        y_pred = self.model.predict(X_test)
        
        # 6. 反归一化 - 使用收盘价的独立scaler，避免填充其他列导致的错误
        # 由于我们只预测了收盘价，使用独立的close_scaler进行反归一化
        y_test_reshaped = y_test.reshape(-1, 1)
        y_pred_reshaped = y_pred.reshape(-1, 1)
        
        # 使用收盘价的独立scaler进行反归一化，不需要填充其他列
        y_test_original = close_scaler.inverse_transform(y_test_reshaped).flatten()
        y_pred_original = close_scaler.inverse_transform(y_pred_reshaped).flatten()
        
        # 7. 评估模型
        mse = np.mean((y_pred_original - y_test_original) ** 2)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((y_pred_original - y_test_original) / y_test_original)) * 100
        
        print(f"模型评估指标 ({self.model_type}):")
        print(f"均方误差 (MSE): {mse:.4f}")
        print(f"均方根误差 (RMSE): {rmse:.4f}")
        print(f"平均绝对百分比误差 (MAPE): {mape:.4f}%")
        
        # 8. 保存模型
        model_name = f"{symbol}_{start_date}_{end_date}"
        self.model.save_model(model_name)
        
        # 9. 准备结果
        result = {
            'symbol': symbol,
            'start_date': start_date,
            'end_date': end_date,
            'model_type': self.model_type,
            'history': history,
            'y_test': y_test_original,
            'y_pred': y_pred_original,
            'mse': mse,
            'rmse': rmse,
            'mape': mape,
            'dates': cleaned_df['date'].iloc[-len(y_test_original):].values
        }
        
        return result
    
    def predict_future(self, symbol, start_date, end_date, future_days=5, seq_length=10,
                       use_rsi=True, use_macd=True, use_kdj=True):
        """
        预测未来股价
        
        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            future_days: 预测未来天数
            seq_length: 序列长度
            use_rsi: 是否使用RSI指标
            use_macd: 是否使用MACD指标
            use_kdj: 是否使用KDJ指标
            
        Returns:
            dict: 包含未来预测结果的字典
        """
        # 获取数据
        df = self.fetcher.fetch_stock_data(symbol, start_date, end_date)
        if df is None:
            print("数据获取失败，退出流程")
            return None
        
        # 数据预处理
        cleaned_df = self.preprocessor.clean_data(df)
        
        # 添加技术指标（如果使用）
        if use_rsi or use_macd or use_kdj:
            cleaned_df = self.preprocessor.add_technical_indicators(
                cleaned_df, use_rsi=use_rsi, use_macd=use_macd, use_kdj=use_kdj
            )
        
        # 归一化数据
        scaled_df, scaler, close_scaler = self.preprocessor.normalize_data(cleaned_df)
        
        # 加载模型
        model_name = f"{symbol}_{start_date}_{end_date}"
        try:
            self.model.load_model(model_name)
        except FileNotFoundError:
            print("模型不存在，开始训练...")
            # 训练模型
            X, y = self.preprocessor.create_sequences(scaled_df.values, seq_length)
            X_train, y_train, _, _ = self.preprocessor.split_data(X, y)
            input_shape = (X_train.shape[1], X_train.shape[2])
            self.model.build_model(input_shape)
            self.model.train(X_train, y_train, epochs=50, batch_size=32)
            self.model.save_model(model_name)
        
        # 准备预测数据
        last_sequence = scaled_df.values[-seq_length:].copy()
        future_predictions = []
        
        # 获取最后一个已知的特征值（用于填充其他特征）
        # 注意：这里使用最后一个已知值来填充其他特征，这是一种简化的近似方法
        # 更精确的方法需要预测所有特征，但这会使模型更复杂
        last_known_features = scaled_df.values[-1].copy()
        
        # 预测未来股价
        for _ in range(future_days):
            # 重塑输入数据
            input_data = last_sequence.reshape(1, seq_length, scaled_df.shape[1])
            
            # 预测
            next_pred = self.model.predict(input_data)[0, 0]
            future_predictions.append(next_pred)
            
            # 更新序列 - 修复：使用最后一个已知值填充其他特征，而不是置为0
            new_row = last_known_features.copy()
            new_row[0] = next_pred  # 第一列是收盘价，使用预测值
            # 其他特征保持最后一个已知值（这是一种近似方法）
            
            last_sequence = np.vstack([last_sequence[1:], new_row])
        
        # 反归一化 - 修复：使用收盘价的独立scaler，避免填充其他列导致的错误
        future_predictions_reshaped = np.array(future_predictions).reshape(-1, 1)
        # 使用收盘价的独立scaler进行反归一化
        future_predictions_original = close_scaler.inverse_transform(future_predictions_reshaped).flatten()
        
        # 生成未来日期
        last_date = pd.to_datetime(cleaned_df['date'].iloc[-1])
        future_dates = [(last_date + pd.Timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(future_days)]
        
        result = {
            'symbol': symbol,
            'model_type': self.model_type,
            'last_date': last_date.strftime('%Y-%m-%d'),
            'future_dates': future_dates,
            'future_predictions': future_predictions_original
        }
        
        print(f"预测未来 {future_days} 天的股价 ({self.model_type}):")
        for date, pred in zip(future_dates, future_predictions_original):
            print(f"{date}: {pred:.2f}")
        
        return result

if __name__ == "__main__":
    # 示例用法
    pipeline = TrainPredict()
    
    # 运行完整流程
    result = pipeline.run_pipeline('sh600000', '2020-01-01', '2023-12-31', seq_length=10, epochs=50, batch_size=32)
    
    # 预测未来
    future_result = pipeline.predict_future('sh600000', '2020-01-01', '2023-12-31', future_days=5, seq_length=10)