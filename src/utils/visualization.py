import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import datetime
import os

class Visualization:
    def __init__(self, output_dir='./output'):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
    
    def plot_training_history(self, history, save_name=None):
        """
        绘制训练历史
        
        Args:
            history: 训练历史对象
            save_name: 保存文件名
        """
        plt.figure(figsize=(12, 6))
        
        # 绘制损失曲线
        plt.plot(history.history['loss'], label='训练损失')
        plt.plot(history.history['val_loss'], label='验证损失')
        
        plt.title('模型训练损失')
        plt.xlabel('轮数')
        plt.ylabel('损失')
        plt.legend()
        plt.grid(True)
        
        if save_name:
            save_path = os.path.join(self.output_dir, f'{save_name}_training_history.png')
            plt.savefig(save_path)
            print(f"训练历史图已保存到: {save_path}")
        
        plt.show()
    
    def plot_prediction(self, dates, y_test, y_pred, symbol, save_name=None):
        """
        绘制预测结果
        
        Args:
            dates: 日期数组
            y_test: 真实值
            y_pred: 预测值
            symbol: 股票代码
            save_name: 保存文件名
        """
        plt.figure(figsize=(14, 7))
        
        # 转换日期格式
        dates = pd.to_datetime(dates)
        
        # 绘制真实值和预测值
        plt.plot(dates, y_test, label='真实收盘价', color='blue')
        plt.plot(dates, y_pred, label='预测收盘价', color='red', linestyle='--')
        
        plt.title(f'{symbol} 股价预测结果')
        plt.xlabel('日期')
        plt.ylabel('收盘价')
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        
        if save_name:
            save_path = os.path.join(self.output_dir, f'{save_name}_prediction.png')
            plt.savefig(save_path)
            print(f"预测结果图已保存到: {save_path}")
        
        plt.tight_layout()
        plt.show()
    
    def plot_future_prediction(self, historical_data, future_dates, future_predictions, symbol, save_name=None):
        """
        绘制未来预测
        
        Args:
            historical_data: 历史数据 DataFrame
            future_dates: 未来日期数组
            future_predictions: 未来预测值
            symbol: 股票代码
            save_name: 保存文件名
        """
        plt.figure(figsize=(14, 7))
        
        # 绘制历史数据
        plt.plot(pd.to_datetime(historical_data['date']), historical_data['close'], label='历史收盘价', color='blue')
        
        # 绘制未来预测
        future_dates = pd.to_datetime(future_dates)
        plt.plot(future_dates, future_predictions, label='未来预测收盘价', color='green', linestyle='--', marker='o')
        
        # 标记预测开始点
        last_date = pd.to_datetime(historical_data['date'].iloc[-1])
        last_price = historical_data['close'].iloc[-1]
        plt.scatter(last_date, last_price, color='red', s=100, zorder=5)
        
        plt.title(f'{symbol} 未来股价预测')
        plt.xlabel('日期')
        plt.ylabel('收盘价')
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        
        if save_name:
            save_path = os.path.join(self.output_dir, f'{save_name}_future_prediction.png')
            plt.savefig(save_path)
            print(f"未来预测图已保存到: {save_path}")
        
        plt.tight_layout()
        plt.show()
    
    def plot_error_metrics(self, metrics, save_name=None):
        """
        绘制误差指标
        
        Args:
            metrics: 包含误差指标的字典
            save_name: 保存文件名
        """
        plt.figure(figsize=(10, 6))
        
        # 提取指标
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())
        
        # 绘制条形图
        plt.bar(metric_names, metric_values, color=['blue', 'green', 'red'])
        
        # 添加数值标签
        for i, v in enumerate(metric_values):
            plt.text(i, v, f'{v:.4f}', ha='center', va='bottom')
        
        plt.title('模型误差指标')
        plt.ylabel('值')
        plt.grid(True, axis='y')
        
        if save_name:
            save_path = os.path.join(self.output_dir, f'{save_name}_error_metrics.png')
            plt.savefig(save_path)
            print(f"误差指标图已保存到: {save_path}")
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # 示例用法
    import numpy as np
    import pandas as pd
    from datetime import datetime, timedelta
    
    # 模拟数据
    dates = pd.date_range('2023-01-01', '2023-12-31')
    y_test = np.random.randn(len(dates)) * 10 + 100
    y_pred = y_test + np.random.randn(len(dates)) * 2
    
    # 模拟历史数据
    historical_data = pd.DataFrame({
        'date': dates,
        'close': y_test
    })
    
    # 模拟未来数据
    future_dates = [dates[-1] + timedelta(days=i+1) for i in range(5)]
    future_predictions = y_test[-5:] + np.random.randn(5) * 2
    
    # 模拟指标
    metrics = {
        'MSE': 10.2345,
        'RMSE': 3.1991,
        'MAPE': 2.5678
    }
    
    # 模拟训练历史
    class MockHistory:
        def __init__(self):
            self.history = {
                'loss': np.random.randn(50) * 0.1 + 0.5,
                'val_loss': np.random.randn(50) * 0.1 + 0.6
            }
    
    history = MockHistory()
    
    # 测试可视化
    viz = Visualization()
    viz.plot_training_history(history, 'test')
    viz.plot_prediction(dates, y_test, y_pred, 'sh600000', 'test')
    viz.plot_future_prediction(historical_data, future_dates, future_predictions, 'sh600000', 'test')
    viz.plot_error_metrics(metrics, 'test')