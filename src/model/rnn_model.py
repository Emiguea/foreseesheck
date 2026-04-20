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
        # 使用TensorFlow 2.x推荐的SavedModel格式（目录格式）
        if model_name:
            best_model_path = os.path.join(self.model_dir, f'{model_name}_RNN_best')
            self.best_model_path = best_model_path
            model_checkpoint = ModelCheckpoint(
                filepath=best_model_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1,
                mode='min',
                save_weights_only=False  # 保存完整模型（架构+权重+优化器）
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
    
    def _detect_callback_types(self, callbacks):
        """
        检测用户传入的回调函数类型，避免与默认回调冲突
        
        Args:
            callbacks: 用户传入的回调函数列表
            
        Returns:
            dict: 包含各类型回调是否存在的字典
        """
        callback_types = {
            'EarlyStopping': False,
            'ModelCheckpoint': False,
            'ReduceLROnPlateau': False
        }
        
        if callbacks is None:
            return callback_types
        
        for callback in callbacks:
            callback_class = callback.__class__.__name__
            if callback_class == 'EarlyStopping':
                callback_types['EarlyStopping'] = True
            elif callback_class == 'ModelCheckpoint':
                callback_types['ModelCheckpoint'] = True
            elif callback_class == 'ReduceLROnPlateau':
                callback_types['ReduceLROnPlateau'] = True
        
        return callback_types
    
    def _create_safe_callbacks(self, model_name=None, patience=10, min_delta=0.0001,
                                 reduce_lr_patience=5, user_callbacks=None):
        """
        创建安全的回调函数列表，避免与用户回调冲突
        
        策略：
        1. 如果用户传入了某种类型的回调，就不添加默认的相同类型回调
        2. 用户的回调始终优先
        3. 只添加用户没有传入的默认回调类型
        
        Args:
            model_name: 模型名称，用于保存最佳模型
            patience: EarlyStopping 的耐心值
            min_delta: EarlyStopping 的最小改善值
            reduce_lr_patience: ReduceLROnPlateau 的耐心值
            user_callbacks: 用户传入的回调函数列表
            
        Returns:
            list: 安全的回调函数列表
        """
        # 检测用户传入的回调类型
        callback_types = self._detect_callback_types(user_callbacks)
        
        callbacks = []
        
        # 1. EarlyStopping：只有用户没有传入时才添加
        if not callback_types['EarlyStopping']:
            early_stopping = EarlyStopping(
                monitor='val_loss',
                patience=patience,
                min_delta=min_delta,
                restore_best_weights=True,
                verbose=1,
                mode='min'
            )
            callbacks.append(early_stopping)
            print(f"已添加默认 EarlyStopping (patience={patience}, min_delta={min_delta})")
        else:
            print("用户已传入 EarlyStopping，跳过默认 EarlyStopping")
        
        # 2. ModelCheckpoint：只有用户没有传入时才添加
        if not callback_types['ModelCheckpoint'] and model_name:
            best_model_path = os.path.join(self.model_dir, f'{model_name}_RNN_best')
            self.best_model_path = best_model_path
            model_checkpoint = ModelCheckpoint(
                filepath=best_model_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1,
                mode='min',
                save_weights_only=False
            )
            callbacks.append(model_checkpoint)
            print(f"已添加默认 ModelCheckpoint (保存到: {best_model_path})")
        else:
            if callback_types['ModelCheckpoint']:
                print("用户已传入 ModelCheckpoint，跳过默认 ModelCheckpoint")
            elif not model_name:
                print("未提供模型名称，跳过 ModelCheckpoint")
        
        # 3. ReduceLROnPlateau：只有用户没有传入时才添加
        if not callback_types['ReduceLROnPlateau']:
            reduce_lr = ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=reduce_lr_patience,
                min_lr=1e-7,
                verbose=1,
                mode='min'
            )
            callbacks.append(reduce_lr)
            print(f"已添加默认 ReduceLROnPlateau (patience={reduce_lr_patience}, factor=0.5)")
        else:
            print("用户已传入 ReduceLROnPlateau，跳过默认 ReduceLROnPlateau")
        
        return callbacks
    
    def train(self, X_train, y_train, epochs=100, batch_size=32, validation_split=0.1,
              use_callbacks=True, model_name=None, patience=10, min_delta=0.0001,
              reduce_lr_patience=5, callbacks=None):
        """
        训练模型，支持回调函数
        
        重要：回调冲突检测
        - 如果用户传入了 EarlyStopping/ModelCheckpoint/ReduceLROnPlateau，
          就不添加默认的相同类型回调，避免冲突
        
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
            # 使用新的安全回调创建方法，避免与用户回调冲突
            default_callbacks = self._create_safe_callbacks(
                model_name=model_name,
                patience=patience,
                min_delta=min_delta,
                reduce_lr_patience=reduce_lr_patience,
                user_callbacks=callbacks
            )
            training_callbacks.extend(default_callbacks)
        
        # 添加自定义回调函数（始终添加在默认回调之后）
        # 这样用户的回调可以覆盖默认回调的某些行为
        if callbacks:
            training_callbacks.extend(callbacks)
            print(f"已添加 {len(callbacks)} 个用户自定义回调")
        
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
    
    def save_model(self, model_name, use_saved_model=True):
        """
        保存模型
        
        Args:
            model_name: 模型名称
            use_saved_model: 是否使用TensorFlow推荐的SavedModel格式（目录格式），默认为True
        """
        if self.model is None:
            raise ValueError("模型未构建，请先调用 build_model 方法")
        
        if use_saved_model:
            # 使用TensorFlow 2.x推荐的SavedModel格式（目录格式）
            model_path = os.path.join(self.model_dir, f'{model_name}_RNN')
            # 注意：SavedModel格式保存为目录，不是文件
            self.model.save(model_path, save_format='tf')
        else:
            # 使用旧的HDF5格式（不推荐，但保留以兼容旧代码）
            model_path = os.path.join(self.model_dir, f'{model_name}_RNN.h5')
            self.model.save(model_path, save_format='h5')
        
        print(f"模型已保存到: {model_path}")
    
    def load_model(self, model_name, load_best_first=True):
        """
        加载模型，自动检测SavedModel格式或HDF5格式
        
        重要：模型优先级：
        - 默认优先加载 _best 版本（验证损失最小的模型）
        - 因为训练过程中 ModelCheckpoint 保存的是验证损失最小的模型
        - 而 save_model 保存的是最后一轮的模型（可能过拟合）
        
        Args:
            model_name: 模型名称
            load_best_first: 是否优先加载最佳模型（_best版本），默认为True
        
        加载优先级（load_best_first=True）：
        1. {model_name}_RNN_best（SavedModel格式）→ 最佳模型，验证损失最小
        2. {model_name}_RNN_best.h5（HDF5格式）
        3. {model_name}_RNN（SavedModel格式）→ 最终模型
        4. {model_name}_RNN.h5（HDF5格式）
        5. {model_name}（SavedModel格式，通用模型，不带_RNN后缀）
        6. {model_name}.h5（HDF5格式，通用模型）
        """
        # 检查最佳模型路径（带_RNN_best后缀）
        best_saved_model_path = os.path.join(self.model_dir, f'{model_name}_RNN_best')
        best_saved_model_pb = os.path.join(best_saved_model_path, 'saved_model.pb')
        best_h5_model_path = os.path.join(self.model_dir, f'{model_name}_RNN_best.h5')
        
        # 检查最终模型路径（带_RNN后缀）
        saved_model_path = os.path.join(self.model_dir, f'{model_name}_RNN')
        saved_model_pb = os.path.join(saved_model_path, 'saved_model.pb')
        h5_model_path = os.path.join(self.model_dir, f'{model_name}_RNN.h5')
        
        # 检查通用模型路径（不带_RNN后缀）
        generic_saved_model_path = os.path.join(self.model_dir, model_name)
        generic_saved_model_pb = os.path.join(generic_saved_model_path, 'saved_model.pb')
        generic_h5_model_path = os.path.join(self.model_dir, f'{model_name}.h5')
        
        if load_best_first:
            # 优先加载最佳模型
            if os.path.exists(best_saved_model_path) and os.path.exists(best_saved_model_pb):
                self.model = tf.keras.models.load_model(best_saved_model_path)
                print(f"模型已加载 (SavedModel格式，最佳模型): {best_saved_model_path}")
                print("注意：加载的是验证损失最小的最佳模型")
            elif os.path.exists(best_h5_model_path):
                self.model = tf.keras.models.load_model(best_h5_model_path)
                print(f"模型已加载 (HDF5格式，最佳模型，不推荐): {best_h5_model_path}")
                print("注意：加载的是验证损失最小的最佳模型")
            elif os.path.exists(saved_model_path) and os.path.exists(saved_model_pb):
                self.model = tf.keras.models.load_model(saved_model_path)
                print(f"模型已加载 (SavedModel格式): {saved_model_path}")
                print("警告：未找到最佳模型，已加载最终模型（可能过拟合）")
            elif os.path.exists(h5_model_path):
                self.model = tf.keras.models.load_model(h5_model_path)
                print(f"模型已加载 (HDF5格式，不推荐): {h5_model_path}")
                print("警告：未找到最佳模型，已加载最终模型（可能过拟合）")
            elif os.path.exists(generic_saved_model_path) and os.path.exists(generic_saved_model_pb):
                self.model = tf.keras.models.load_model(generic_saved_model_path)
                print(f"模型已加载 (SavedModel格式，通用模型): {generic_saved_model_path}")
                print("警告：未找到RNN模型，已加载通用模型")
            elif os.path.exists(generic_h5_model_path):
                self.model = tf.keras.models.load_model(generic_h5_model_path)
                print(f"模型已加载 (HDF5格式，通用模型，不推荐): {generic_h5_model_path}")
                print("警告：未找到RNN模型，已加载通用模型")
            else:
                raise FileNotFoundError(f"模型文件不存在: {model_name} (已检查SavedModel和HDF5格式)")
        else:
            # 不优先加载最佳模型（兼容旧行为）
            if os.path.exists(saved_model_path) and os.path.exists(saved_model_pb):
                self.model = tf.keras.models.load_model(saved_model_path)
                print(f"模型已加载 (SavedModel格式): {saved_model_path}")
            elif os.path.exists(h5_model_path):
                self.model = tf.keras.models.load_model(h5_model_path)
                print(f"模型已加载 (HDF5格式，不推荐): {h5_model_path}")
            elif os.path.exists(best_saved_model_path) and os.path.exists(best_saved_model_pb):
                self.model = tf.keras.models.load_model(best_saved_model_path)
                print(f"模型已加载 (SavedModel格式，最佳模型): {best_saved_model_path}")
            elif os.path.exists(best_h5_model_path):
                self.model = tf.keras.models.load_model(best_h5_model_path)
                print(f"模型已加载 (HDF5格式，最佳模型，不推荐): {best_h5_model_path}")
            elif os.path.exists(generic_saved_model_path) and os.path.exists(generic_saved_model_pb):
                self.model = tf.keras.models.load_model(generic_saved_model_path)
                print(f"模型已加载 (SavedModel格式，通用模型): {generic_saved_model_path}")
            elif os.path.exists(generic_h5_model_path):
                self.model = tf.keras.models.load_model(generic_h5_model_path)
                print(f"模型已加载 (HDF5格式，通用模型，不推荐): {generic_h5_model_path}")
            else:
                raise FileNotFoundError(f"模型文件不存在: {model_name} (已检查SavedModel和HDF5格式)")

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
