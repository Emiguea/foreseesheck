import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from src.data.data_fetcher import DataFetcher
from src.model.train_predict import TrainPredict
from src.utils.visualization import Visualization

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

class StockPredictionApp:
    def __init__(self):
        self.fetcher = DataFetcher()
        self.pipeline = TrainPredict()
        self.viz = Visualization()
        self.stock_list = None
    
    def load_stock_list(self):
        """
        加载股票列表
        """
        if self.stock_list is None:
            self.stock_list = self.fetcher.get_stock_list()
        return self.stock_list
    
    def run(self):
        """
        运行应用
        """
        # 设置页面配置
        st.set_page_config(
            page_title="股票价格预测系统",
            page_icon="📈",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # 添加自定义 CSS
        st.markdown("""
        <style>
        .main {
            background-color: #f0f2f6;
        }
        .stButton>button {
            width: 100%;
            height: 40px;
            font-size: 16px;
            font-weight: bold;
        }
        .stDateInput>div>div>input {
            font-family: 'SimHei', sans-serif;
        }
        </style>
        """, unsafe_allow_html=True)
        
        st.title('📈 股票价格预测系统')
        st.write('使用 LSTM 神经网络预测股票未来价格')
        
        # 侧边栏设置
        st.sidebar.header('参数设置')
        
        # 股票选择
        stock_list = self.load_stock_list()
        if stock_list is not None:
            stock_options = {f"{row['code']} - {row['name']}": row['code'] for _, row in stock_list.iterrows()}
            selected_stock = st.sidebar.selectbox('选择股票', list(stock_options.keys()))
            stock_code = stock_options[selected_stock]
        else:
            stock_code = st.sidebar.text_input('股票代码', 'sh600000')
        
        # 日期范围 - 使用中文界面
        st.sidebar.markdown("### 日期范围")
        
        # 使用自定义日期选择器，通过选择年份、月份、日期来实现中文界面
        st.sidebar.markdown("#### 开始日期")
        start_year = st.sidebar.selectbox('年', range(2010, 2025), index=10)  # 默认2020年
        start_month = st.sidebar.selectbox('月', range(1, 13), index=0)  # 默认1月
        start_day = st.sidebar.selectbox('日', range(1, 32), index=0)  # 默认1日
        
        st.sidebar.markdown("#### 结束日期")
        end_year = st.sidebar.selectbox('年', range(2010, 2025), index=13)  # 默认2023年
        end_month = st.sidebar.selectbox('月', range(1, 13), index=11)  # 默认12月
        end_day = st.sidebar.selectbox('日', range(1, 32), index=30)  # 默认31日
        
        # 构建日期对象
        start_date = datetime(start_year, start_month, start_day)
        end_date = datetime(end_year, end_month, end_day)
        
        # 模型参数
        st.sidebar.markdown("### 模型参数")
        seq_length = st.sidebar.slider('序列长度', 5, 30, 10)
        epochs = st.sidebar.slider('训练轮数', 10, 100, 50)
        batch_size = st.sidebar.slider('批次大小', 16, 128, 32)
        future_days = st.sidebar.slider('预测未来天数', 1, 10, 5)
        
        # 主界面 - 使用三列布局，中间留空作为分隔
        col1, _, col2 = st.columns([1, 0.1, 1])
        
        with col1:
            st.subheader('模型训练')
            st.write('点击下方按钮开始训练模型，训练完成后将显示评估指标和预测结果。')
            
            # 改进按钮样式
            if st.button('🚀 开始训练', key='train_button'):
                with st.spinner('正在训练模型...'):
                    result = self.pipeline.run_pipeline(
                        stock_code, 
                        start_date.strftime('%Y-%m-%d'), 
                        end_date.strftime('%Y-%m-%d'),
                        seq_length=seq_length,
                        epochs=epochs,
                        batch_size=batch_size
                    )
                    
                    if result:
                        st.success('模型训练完成！')
                        
                        # 显示评估指标
                        st.subheader('模型评估指标')
                        metrics = {
                            'MSE': result['mse'],
                            'RMSE': result['rmse'],
                            'MAPE': result['mape']
                        }
                        st.table(pd.DataFrame.from_dict(metrics, orient='index', columns=['值']))
                        
                        # 绘制预测结果
                        st.subheader('预测结果')
                        self.viz.plot_prediction(
                            result['dates'],
                            result['y_test'],
                            result['y_pred'],
                            stock_code
                        )
                        st.pyplot()
                        
                        # 绘制训练历史
                        st.subheader('训练历史')
                        self.viz.plot_training_history(result['history'])
                        st.pyplot()
        
        with col2:
            st.subheader('未来预测')
            st.write('点击下方按钮预测未来股价，预测完成后将显示未来几天的股价预测结果。')
            
            # 改进按钮样式
            if st.button('🔮 预测未来', key='predict_button'):
                with st.spinner('正在预测未来股价...'):
                    future_result = self.pipeline.predict_future(
                        stock_code, 
                        start_date.strftime('%Y-%m-%d'), 
                        end_date.strftime('%Y-%m-%d'),
                        future_days=future_days,
                        seq_length=seq_length
                    )
                    
                    if future_result:
                        st.success('未来股价预测完成！')
                        
                        # 显示未来预测结果
                        st.subheader('未来股价预测')
                        future_df = pd.DataFrame({
                            '日期': future_result['future_dates'],
                            '预测收盘价': future_result['future_predictions']
                        })
                        st.table(future_df)
                        
                        # 获取历史数据用于绘图
                        df = self.fetcher.fetch_stock_data(
                            stock_code, 
                            start_date.strftime('%Y-%m-%d'), 
                            end_date.strftime('%Y-%m-%d')
                        )
                        
                        if df is not None:
                            # 绘制未来预测图
                            st.subheader('未来预测趋势')
                            self.viz.plot_future_prediction(
                                df,
                                future_result['future_dates'],
                                future_result['future_predictions'],
                                stock_code
                            )
                            st.pyplot()
        
        # 显示数据信息 - 放在底部
        st.markdown("---")
        if st.checkbox('显示历史数据'):
            df = self.fetcher.fetch_stock_data(
                stock_code, 
                start_date.strftime('%Y-%m-%d'), 
                end_date.strftime('%Y-%m-%d')
            )
            if df is not None:
                st.subheader('历史数据')
                st.dataframe(df.tail(20))

if __name__ == "__main__":
    app = StockPredictionApp()
    app.run()