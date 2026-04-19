import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout
from tensorflow.keras.regularizers import L2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, Callback
import os

class RNNModel:
    def __init__(self, model_dir='./models'):
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self.model = None
        self.best_model_path = None  # 记录最佳模型路径
    
    def build_model(self, input_shape, l2_reg=0.001, dropout_rate=0.2, hidden_units=50):
        """
        构建简单 RNN 模型，支持 L2 正则化
        
        Args:
            input_shape: 输入数据形状，格式为 (seq_length, feature_dim)
            l2_reg: L2 正则化系数，默认为 0.001
            dropout_rate: Dropout 层的 dropout 率，默认为 0.2
            hidden_units: SimpleRNN 层的隐藏单元数量，默认为 50
            
        Returns:
            tensorflow.keras.Model: 构建好的 RNN 模型
        """
        model = Sequential()
        
        # 第一层 SimpleRNN，返回序列，添加 L2 正则化
        model.add(SimpleRNN(
            units=hidden_units, 
            return_sequences=True, 
            input_shape=input_shape,
            kernel_regularizer=L2(l2_reg),
            recurrent_regularizer=L2(l2_reg)
        ))
        model.add(Dropout(dropout_rate))
        
        # 第二层 SimpleRNN，不返回序列，添加 L2 正则化
        model.add(SimpleRNN(
            units=hidden_units, 
            return_sequences=False,
            kernel_regularizer=L2(l2_reg),
            recurrent_regularizer=L2(l2_reg)
        ))
        model.add(Dropout(dropout_rate))
        
        # 全连接层，添加 L2 正则化
        model.add(Dense(
            units=25,
            kernel_regularizer=L2(l2_reg)
        ))
        
        # 输出层
        model.add(Dense(units=1))
        
        # 编译模型
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        self.model = model
        return model
    
    def _create_callbacks(self, model_name=None, patience=10, min_delta=0.0001, reduce_lr_patience=5):
        """
        创建回调函数列表
        
        Args:
            model_name: 模型名称，用于保存最佳模型
            patience: EarlyStopping 的耐心值
            min_delta: EarlyStopping 的最小改善值
            reduce_lr_patience: ReduceLROnPlateau 的耐心值
            
        Returns:
            list: 回调函数列表
        """
        callbacks = []
        
        # 1. EarlyStopping：当验证损失不再改善时停止训练
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=patience,
            min_delta=min_delta,
            restore_best_weights=True,  # 恢复最佳权重
            verbose=1,
            mode='min'
        )
        callbacks.append(early_stopping)
        
        # 2. ModelCheckpoint：保存最佳模型
        if model_name:
            best_model_path = os.path.join(self.model_dir, f'{model_name}_RNN_best.h5')
            self.best_model_path = best_model_path
            model_checkpoint = ModelCheckpoint(
                filepath=best_model_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1,
                mode='min'
            )
            callbacks.append(model_checkpoint)
        
        # 3. ReduceLROnPlateau：当验证损失不再改善时降低学习率
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,  # 学习率减半
            patience=reduce_lr_patience,
            min_lr=1e-7,
            verbose=1,
            mode='min'
        )
        callbacks.append(reduce_lr)
        
        return callbacks
    
    def train(self, X_train, y_train, epochs=100, batch_size=32, validation_split=0.1,
              use_callbacks=True, model_name=None, patience=10, min_delta=0.0001,
              reduce_lr_patience=5, callbacks=None):
        """
        训练模型，支持回调函数
        
        Args:
            X_train: 训练特征数据
            y_train: 训练目标数据
            epochs: 最大训练轮数（实际轮数由 EarlyStopping 决定）
            batch_size: 批次大小
            validation_split: 验证集比例
            use_callbacks: 是否使用回调函数
            model_name: 模型名称，用于保存最佳模型
            patience: EarlyStopping 的耐心值
            min_delta: EarlyStopping 的最小改善值
            reduce_lr_patience: ReduceLROnPlateau 的耐心值
            callbacks: 自定义回调函数列表
            
        Returns:
            tensorflow.keras.callbacks.History: 训练历史
        """
        if self.model is None:
            raise ValueError("模型未构建，请先调用 build_model 方法")
        
        # 准备回调函数
        training_callbacks = []
        
        if use_callbacks:
            # 创建默认回调函数
            default_callbacks = self._create_callbacks(
                model_name=model_name,
                patience=patience,
                min_delta=min_delta,
                reduce_lr_patience=reduce_lr_patience
            )
            training_callbacks.extend(default_callbacks)
        
        # 添加自定义回调函数
        if callbacks:
            training_callbacks.extend(callbacks)
        
        # 训练模型
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=training_callbacks if training_callbacks else None,
            verbose=1
        )
        
        # 打印训练信息
        if use_callbacks:
            actual_epochs = len(history.history['loss'])
            print(f"\n训练完成！实际训练轮数: {actual_epochs} / {epochs}")
            if 'val_loss' in history.history:
                best_val_loss = min(history.history['val_loss'])
                print(f"最佳验证损失: {best_val_loss:.6f}")
        
        return history
    
    def predict(self, X):
        """
        预测
        
        Args:
            X: 输入数据
            
        Returns:
            numpy.ndarray: 预测结果
        """
        if self.model is None:
            raise ValueError("模型未构建，请先调用 build_model 方法")
        
        return self.model.predict(X)
    
    def save_model(self, model_name):
        """
        保存模型
        
        Args:
            model_name: 模型名称
        """
        if self.model is None:
            raise ValueError("模型未构建，请先调用 build_model 方法")
        
        model_path = os.path.join(self.model_dir, f'{model_name}_RNN.h5')
        self.model.save(model_path)
        print(f"模型已保存到: {model_path}")
    
    def load_model(self, model_name):
        """
        加载模型
        
        Args:
            model_name: 模型名称
        """
        model_path = os.path.join(self.model_dir, f'{model_name}_RNN.h5')
        if os.path.exists(model_path):
            self.model = tf.keras.models.load_model(model_path)
            print(f"模型已加载: {model_path}")
        else:
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

if __name__ == "__main__":
    # 示例用法
    import numpy as np
    
    # 模拟数据
    seq_length = 10
    feature_dim = 2
    X_train = np.random.random((1000, seq_length, feature_dim))
    y_train = np.random.random((1000, 1))
    
    # 构建模型
    model = RNNModel()
    model.build_model((seq_length, feature_dim))
    
    # 训练模型
    history = model.train(X_train, y_train, epochs=10, batch_size=32)
    
    # 保存模型
    model.save_model('test_model')
    
    # 加载模型
    model.load_model('test_model')
    
    # 预测
    X_test = np.random.random((10, seq_length, feature_dim))
    predictions = model.predict(X_test)
    print(f"预测结果形状: {predictions.shape}")
    print(f"预测结果示例:\n{predictions[:3]}")
