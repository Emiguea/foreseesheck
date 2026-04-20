import numpy as np
import pandas as pd
import os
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
    
    def run_pipeline(self, symbol, start_date, end_date, seq_length=10, epochs=100, batch_size=32,
                       use_rsi=True, use_macd=True, use_kdj=True, 
                       use_obv=True, use_volume_divergence=True,
                       test_size=0.2,
                       l2_reg=0.001, dropout_rate=0.2, hidden_units=50,
                       use_callbacks=True, patience=10, min_delta=0.0001, reduce_lr_patience=5):
        """
        完整的训练与预测流程
        
        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            seq_length: 序列长度
            epochs: 最大训练轮数（实际轮数由 EarlyStopping 决定）
            batch_size: 批次大小
            use_rsi: 是否使用RSI指标
            use_macd: 是否使用MACD指标
            use_kdj: 是否使用KDJ指标
            use_obv: 是否使用OBV（能量潮）指标
            use_volume_divergence: 是否使用量价背离特征
            test_size: 测试集比例
            l2_reg: L2 正则化系数，默认为 0.001
            dropout_rate: Dropout 层的 dropout 率，默认为 0.2
            hidden_units: LSTM/GRU/RNN 层的隐藏单元数量，默认为 50
            use_callbacks: 是否使用回调函数（EarlyStopping, ModelCheckpoint, ReduceLROnPlateau）
            patience: EarlyStopping 的耐心值，即连续多少轮没有改善就停止
            min_delta: EarlyStopping 的最小改善值
            reduce_lr_patience: ReduceLROnPlateau 的耐心值
            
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
        # 注意：技术指标的计算是基于历史数据的，不会导致数据泄露
        # 例如：第t天的RSI是基于t-14到t-1天的数据计算的
        if use_rsi or use_macd or use_kdj or use_obv or use_volume_divergence:
            print("添加技术指标中...")
            cleaned_df = self.preprocessor.add_technical_indicators(
                cleaned_df, 
                use_rsi=use_rsi, use_macd=use_macd, use_kdj=use_kdj,
                use_obv=use_obv, use_volume_divergence=use_volume_divergence
            )
            indicator_info = []
            if use_rsi: indicator_info.append("RSI")
            if use_macd: indicator_info.append("MACD")
            if use_kdj: indicator_info.append("KDJ")
            if use_obv: indicator_info.append("OBV")
            if use_volume_divergence: indicator_info.append("量价背离")
            print(f"使用技术指标: {', '.join(indicator_info)}")
            print(f"特征列: {list(cleaned_df.columns)}")
        
        # 3. 正确的归一化流程：先分割，再在训练集上fit，再transform整个数据集
        # 这样可以避免数据泄露：缩放器只在训练集上学习参数
        
        # 确定训练/测试分割点（按时间顺序）
        # 注意：需要考虑序列长度，因为测试集的第一个序列需要用到训练集末尾的数据
        total_samples = len(cleaned_df)
        # 计算原始分割点（不考虑序列长度）
        original_split_idx = int(total_samples * (1 - test_size))
        # 实际分割点：确保训练集至少包含一个完整的序列
        # 但为了简单起见，我们先分割数据，然后在训练集上fit scaler
        # 这样测试集的归一化是基于训练集的参数
        
        # 分割数据为训练集和测试集（按时间顺序）
        split_idx = int(total_samples * (1 - test_size))
        train_df = cleaned_df.iloc[:split_idx].copy()
        test_df = cleaned_df.iloc[split_idx:].copy()
        
        print(f"总样本数: {total_samples}, 训练集: {len(train_df)}, 测试集: {len(test_df)}")
        
        # 在训练集上拟合缩放器
        print("在训练集上拟合缩放器（避免数据泄露）...")
        scaler, close_scaler, feature_cols = self.preprocessor.fit_scaler(train_df)
        
        # 使用同一个缩放器转换训练集和测试集
        # 注意：这里我们转换整个数据集，因为创建序列时需要连续的数据
        # 但缩放器是在训练集上拟合的，所以不会有数据泄露
        scaled_df = self.preprocessor.transform_data(cleaned_df)
        
        print(f"特征列: {feature_cols}")
        
        # 创建序列
        X, y = self.preprocessor.create_sequences(scaled_df.values, seq_length)
        
        # 分割训练/测试序列
        # 注意：序列的数量 = 总样本数 - seq_length
        # 训练序列的数量 = 训练集样本数 - seq_length
        # 但如果我们在创建序列后分割，需要考虑序列的实际数量
        
        # 更准确的做法：根据原始数据的分割点来计算序列的分割点
        # 原始训练集包含 split_idx 个样本
        # 可以创建 split_idx - seq_length 个训练序列
        train_seq_count = split_idx - seq_length
        
        if train_seq_count <= 0:
            raise ValueError(f"训练集太小，无法创建序列。需要至少 {seq_length + 1} 个样本。")
        
        X_train, y_train = X[:train_seq_count], y[:train_seq_count]
        X_test, y_test = X[train_seq_count:], y[train_seq_count:]
        
        print(f"训练集形状: {X_train.shape}, 测试集形状: {X_test.shape}")
        
        # 3. 构建模型
        print(f"构建 {self.model_type} 模型...")
        print(f"模型参数: L2正则化={l2_reg}, Dropout={dropout_rate}, 隐藏单元={hidden_units}")
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model.build_model(
            input_shape, 
            l2_reg=l2_reg,
            dropout_rate=dropout_rate,
            hidden_units=hidden_units
        )
        
        # 4. 训练模型
        print("训练模型中...")
        model_name = f"{symbol}_{start_date}_{end_date}"
        history = self.model.train(
            X_train, y_train, 
            epochs=epochs, 
            batch_size=batch_size,
            use_callbacks=use_callbacks,
            model_name=model_name,
            patience=patience,
            min_delta=min_delta,
            reduce_lr_patience=reduce_lr_patience
        )
        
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
        
        # 8.1 保存scaler - 重要！确保训练和预测使用相同的归一化参数
        # scaler是在训练集上fit的，需要保存以便预测时使用
        # 保存路径与模型一致，方便查找
        scaler_path = os.path.join(self.model.model_dir, model_name)
        self.preprocessor.save_scaler(scaler_path)
        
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
                       use_rsi=True, use_macd=True, use_kdj=True,
                       use_obv=True, use_volume_divergence=True):
        """
        预测未来股价
        
        重要说明 - 归一化一致性：
        - 【关键修复】：训练时scaler只在训练集（前80%）上fit
        - 【关键修复】：预测时必须加载训练时保存的scaler，不能重新fit
        - 如果重新fit scaler，训练和预测使用不同的归一化参数，结果完全错误！
        
        多步预测注意事项：
        - 如果使用了技术指标进行多步预测，需要注意：
          - RSI和MACD可以只用收盘价重新计算
          - KDJ需要最高价和最低价，这在预测时是未知的
          - OBV需要成交量，这在预测时也是未知的
        - 本方法采用滚动预测策略：每步预测后，用预测的收盘价更新历史数据，
          然后重新计算技术指标（对于需要未知数据的指标使用近似方法）
        
        Args:
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            future_days: 预测未来天数
            seq_length: 序列长度
            use_rsi: 是否使用RSI指标
            use_macd: 是否使用MACD指标
            use_kdj: 是否使用KDJ指标
            use_obv: 是否使用OBV（能量潮）指标
            use_volume_divergence: 是否使用量价背离特征
            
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
        
        # 保存原始价格数据（用于重新计算技术指标）
        # 我们需要保存足够的历史数据来计算技术指标
        # RSI需要至少14天，MACD需要至少26天，KDJ需要至少9天
        # OBV是累积指标，需要整个历史数据
        history_df = cleaned_df.copy()
        
        # 添加技术指标（如果使用）
        if use_rsi or use_macd or use_kdj or use_obv or use_volume_divergence:
            print("添加技术指标中...")
            cleaned_df = self.preprocessor.add_technical_indicators(
                cleaned_df, 
                use_rsi=use_rsi, use_macd=use_macd, use_kdj=use_kdj,
                use_obv=use_obv, use_volume_divergence=use_volume_divergence
            )
            indicator_info = []
            if use_rsi: indicator_info.append("RSI")
            if use_macd: indicator_info.append("MACD")
            if use_kdj: indicator_info.append("KDJ")
            if use_obv: indicator_info.append("OBV")
            if use_volume_divergence: indicator_info.append("量价背离")
            print(f"使用技术指标: {', '.join(indicator_info)}")
            
            # 对于多步预测，如果使用了需要未知数据的指标，给出警告
            if future_days > 1:
                if use_kdj:
                    print("警告：KDJ指标需要最高价和最低价，在多步预测中使用近似方法（假设最高价=最低价=收盘价）")
                if use_obv:
                    print("警告：OBV指标需要成交量，在多步预测中使用近似方法（保持最后一个已知成交量）")
                if use_volume_divergence:
                    print("警告：量价背离特征需要成交量，在多步预测中使用近似方法（保持最后一个已知成交量）")
        
        # 加载模型和scaler
        model_name = f"{symbol}_{start_date}_{end_date}"
        scaler_path = os.path.join(self.model.model_dir, model_name)
        
        # 标记是否需要训练
        need_training = False
        
        # 尝试加载模型
        try:
            self.model.load_model(model_name)
            print(f"模型已加载: {model_name}")
        except FileNotFoundError:
            print("模型不存在，需要训练...")
            need_training = True
        
        # 尝试加载scaler
        scaler_loaded = self.preprocessor.load_scaler(scaler_path)
        
        # 如果模型不存在 或 scaler不存在，需要训练
        if need_training or not scaler_loaded:
            print("模型或scaler不存在，开始训练...")
            # 训练模型（训练时会保存模型和scaler）
            result = self.run_pipeline(
                symbol, start_date, end_date, 
                seq_length=seq_length, epochs=50, batch_size=32,
                use_rsi=use_rsi, use_macd=use_macd, use_kdj=use_kdj,
                use_obv=use_obv, use_volume_divergence=use_volume_divergence
            )
            if result is None:
                print("模型训练失败")
                return None
            
            # 重新加载scaler（训练后已保存）
            scaler_loaded = self.preprocessor.load_scaler(scaler_path)
            if not scaler_loaded:
                print("错误：训练后仍无法加载scaler")
                return None
        
        # 【关键修复】：使用加载的scaler进行transform，不重新fit！
        # 训练时scaler在训练集（前80%）上fit
        # 预测时必须使用相同的scaler进行transform
        # 如果重新fit，归一化参数不同，结果完全错误！
        
        print("\n使用训练时保存的scaler进行归一化（不重新fit）...")
        print(f"Scaler特征列: {self.preprocessor.feature_columns}")
        
        # 检查数据是否包含所有需要的列
        missing_cols = [col for col in self.preprocessor.feature_columns if col not in cleaned_df.columns]
        if missing_cols:
            print(f"警告：数据缺少以下列: {missing_cols}")
            print("这可能是因为训练时和预测时使用的技术指标不同")
            print("建议：使用与训练时相同的技术指标设置")
        
        # 使用加载的scaler进行transform
        try:
            scaled_df = self.preprocessor.transform_data(cleaned_df)
        except ValueError as e:
            print(f"归一化错误: {e}")
            print("\n可能的原因：")
            print("1. 训练时和预测时使用的技术指标不同")
            print("2. 训练时使用的特征在预测时不可用")
            print("\n建议：")
            print("1. 确保使用与训练时相同的技术指标设置")
            print("2. 或者重新训练模型，使用当前的技术指标设置")
            return None
        
        # 获取close_scaler用于反归一化
        close_scaler = self.preprocessor.close_scaler
        
        # 准备预测数据
        # 如果使用了技术指标且预测天数>1，我们需要采用滚动预测策略
        # 每步预测后，重新计算技术指标
        
        if future_days == 1 or not (use_rsi or use_macd or use_kdj or use_obv or use_volume_divergence):
            # 单步预测或不使用技术指标：直接使用最后一个序列
            last_sequence = scaled_df.values[-seq_length:].copy()
            future_predictions = []
            
            for _ in range(future_days):
                input_data = last_sequence.reshape(1, seq_length, scaled_df.shape[1])
                next_pred = self.model.predict(input_data)[0, 0]
                future_predictions.append(next_pred)
                
                # 更新序列（使用最后一个已知值填充其他特征）
                last_known_features = scaled_df.values[-1].copy() if _ == 0 else last_sequence[-1].copy()
                new_row = last_known_features.copy()
                new_row[0] = next_pred
                last_sequence = np.vstack([last_sequence[1:], new_row])
        else:
            # 多步预测且使用技术指标：采用滚动预测策略
            # 每步预测后，用预测的收盘价更新历史数据，然后重新计算技术指标
            
            future_predictions = []
            current_history = history_df.copy()  # 当前的历史数据（原始价格）
            
            for day in range(future_days):
                # 第一步：使用原始数据
                if day > 0:
                    # 后续步骤：需要用预测的收盘价更新历史数据
                    # 获取上一步的预测值（需要反归一化）
                    last_pred_scaled = future_predictions[-1]
                    last_pred_original = close_scaler.inverse_transform([[last_pred_scaled]])[0, 0]
                    
                    # 创建新的价格数据行
                    # 对于KDJ，我们需要最高价和最低价，这里使用近似方法
                    # 假设最高价=最低价=收盘价（这是一个很强的假设，但比保持原值好）
                    new_row = {
                        'open': last_pred_original,  # 近似：开盘价=收盘价
                        'close': last_pred_original,
                        'high': last_pred_original,   # 近似：最高价=收盘价
                        'low': last_pred_original,    # 近似：最低价=收盘价
                        'volume': current_history['volume'].iloc[-1]  # 使用最后一个已知成交量
                    }
                    
                    # 将新行添加到历史数据
                    new_row_df = pd.DataFrame([new_row])
                    current_history = pd.concat([current_history, new_row_df], ignore_index=True)
                
                # 重新计算技术指标
                current_with_indicators = self.preprocessor.add_technical_indicators(
                    current_history, 
                    use_rsi=use_rsi, use_macd=use_macd, use_kdj=use_kdj,
                    use_obv=use_obv, use_volume_divergence=use_volume_divergence
                )
                
                # 归一化（使用之前拟合的scaler）
                current_scaled = self.preprocessor.transform_data(current_with_indicators)
                
                # 获取最后一个序列
                last_sequence = current_scaled.values[-seq_length:].copy()
                
                # 预测
                input_data = last_sequence.reshape(1, seq_length, current_scaled.shape[1])
                next_pred = self.model.predict(input_data)[0, 0]
                future_predictions.append(next_pred)
        
        # 反归一化 - 使用收盘价的独立scaler
        future_predictions_reshaped = np.array(future_predictions).reshape(-1, 1)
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