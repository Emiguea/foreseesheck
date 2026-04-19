import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout
import os

class RNNModel:
    def __init__(self, model_dir='./models'):
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self.model = None
    
    def build_model(self, input_shape):
        """
        构建简单 RNN 模型
        
        Args:
            input_shape: 输入数据形状，格式为 (seq_length, feature_dim)
            
        Returns:
            tensorflow.keras.Model: 构建好的 RNN 模型
        """
        model = Sequential()
        
        # 第一层 SimpleRNN，返回序列
        model.add(SimpleRNN(units=50, return_sequences=True, input_shape=input_shape))
        model.add(Dropout(0.2))
        
        # 第二层 SimpleRNN，不返回序列
        model.add(SimpleRNN(units=50, return_sequences=False))
        model.add(Dropout(0.2))
        
        # 全连接层
        model.add(Dense(units=25))
        
        # 输出层
        model.add(Dense(units=1))
        
        # 编译模型
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, epochs=50, batch_size=32, validation_split=0.1):
        """
        训练模型
        
        Args:
            X_train: 训练特征数据
            y_train: 训练目标数据
            epochs: 训练轮数
            batch_size: 批次大小
            validation_split: 验证集比例
            
        Returns:
            tensorflow.keras.callbacks.History: 训练历史
        """
        if self.model is None:
            raise ValueError("模型未构建，请先调用 build_model 方法")
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
        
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
