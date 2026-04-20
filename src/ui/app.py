import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import pickle
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 缓存文件路径
STOCK_LIST_CACHE = 'stock_list_cache.pkl'
CACHE_DIR = './cache'
os.makedirs(CACHE_DIR, exist_ok=True)
STOCK_LIST_CACHE_PATH = os.path.join(CACHE_DIR, STOCK_LIST_CACHE)

# 导入模块（延迟导入，提高启动速度）
@st.cache_resource
def get_fetcher():
    from src.data.data_fetcher import DataFetcher
    return DataFetcher()

def get_pipeline(model_type='LSTM'):
    from src.model.train_predict import TrainPredict
    return TrainPredict(model_type=model_type)

@st.cache_resource
def get_visualization():
    from src.utils.visualization import Visualization
    return Visualization()

# 使用 Streamlit 缓存装饰器
@st.cache_data
def get_stock_options():
    """
    获取股票选项，使用缓存
    """
    fetcher = get_fetcher()
    # 尝试从缓存加载
    if os.path.exists(STOCK_LIST_CACHE_PATH):
        try:
            with open(STOCK_LIST_CACHE_PATH, 'rb') as f:
                stock_list = pickle.load(f)
            if stock_list is not None:
                return {f"{row['code']} - {row['name']}": row['code'] for _, row in stock_list.iterrows()}
        except:
            pass
    
    # 缓存不存在或加载失败，从API获取
    stock_list = fetcher.get_stock_list()
    
    # 保存到缓存
    if stock_list is not None:
        try:
            with open(STOCK_LIST_CACHE_PATH, 'wb') as f:
                pickle.dump(stock_list, f)
            return {f"{row['code']} - {row['name']}": row['code'] for _, row in stock_list.iterrows()}
        except:
            pass
    
    return None

class StockPredictionApp:
    def __init__(self):
        self.fetcher = get_fetcher()
        self.viz = get_visualization()
        self.stock_list = None
    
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
        </style>
        """, unsafe_allow_html=True)
        
        st.title('📈 股票价格预测系统')
        st.write('使用 LSTM、GRU 或 RNN 神经网络预测股票未来价格')
        
        # 侧边栏设置
        st.sidebar.header('参数设置')
        
        # 模型类型选择
        st.sidebar.markdown("### 模型类型")
        model_type = st.sidebar.radio(
            '选择模型类型',
            ['LSTM', 'GRU', 'RNN'],
            index=0,
            help='选择要使用的神经网络模型类型'
        )
        
        # 股票选择 - 使用缓存
        stock_options = get_stock_options()
        if stock_options is not None:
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
        epochs = st.sidebar.slider('最大训练轮数', 50, 500, 100, help='实际训练轮数由早停机制决定')
        batch_size = st.sidebar.slider('批次大小', 16, 128, 32)
        future_days = st.sidebar.slider('预测未来天数', 1, 10, 5)
        
        # 正则化参数
        st.sidebar.markdown("### 正则化参数")
        use_l2_reg = st.sidebar.checkbox('启用 L2 正则化', value=True)
        l2_reg = st.sidebar.number_input(
            'L2 正则化系数', 
            min_value=0.0001, 
            max_value=0.1, 
            value=0.001, 
            format='%f',
            disabled=not use_l2_reg,
            help='防止过拟合，值越大正则化越强'
        ) if use_l2_reg else 0.0
        
        dropout_rate = st.sidebar.slider(
            'Dropout 率', 
            0.0, 0.5, 0.2, 0.05,
            help='随机丢弃神经元比例，防止过拟合'
        )
        
        hidden_units = st.sidebar.selectbox(
            '隐藏单元数量',
            [32, 50, 64, 100, 128],
            index=1,
            help='LSTM/GRU/RNN 层的神经元数量'
        )
        
        # 早停参数
        st.sidebar.markdown("### 早停参数")
        use_callbacks = st.sidebar.checkbox('启用早停机制', value=True, help='当验证损失不再改善时停止训练')
        
        if use_callbacks:
            patience = st.sidebar.slider(
                '早停耐心值', 
                3, 30, 10,
                help='连续多少轮没有改善就停止训练'
            )
            
            min_delta = st.sidebar.selectbox(
                '最小改善值',
                [0.00001, 0.0001, 0.001, 0.01],
                index=1,
                format_func=lambda x: f'{x:.5f}',
                help='损失值需要改善多少才认为是有效的'
            )
            
            reduce_lr_patience = st.sidebar.slider(
                '学习率调整耐心值', 
                2, 15, 5,
                help='连续多少轮没有改善就降低学习率'
            )
        else:
            patience = 10
            min_delta = 0.0001
            reduce_lr_patience = 5
        
        # 技术指标选择
        st.sidebar.markdown("### 技术指标")
        st.sidebar.markdown("选择用于预测的技术指标")
        
        # 价格动量指标
        st.sidebar.markdown("#### 价格动量指标")
        use_rsi = st.sidebar.checkbox('RSI（相对强弱指标）', value=True)
        use_macd = st.sidebar.checkbox('MACD（指数平滑异同移动平均线）', value=True)
        use_kdj = st.sidebar.checkbox('KDJ（随机指标）', value=True)
        
        # 成交量指标
        st.sidebar.markdown("#### 成交量指标")
        use_obv = st.sidebar.checkbox('OBV（能量潮指标）', value=True, help='将成交量与价格变动联系起来的指标')
        use_volume_divergence = st.sidebar.checkbox('量价背离特征', value=True, help='价格与成交量之间的不一致关系')
        
        # 显示当前使用的特征信息
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 当前特征")
        feature_info = "基础特征: 收盘价、成交量"
        
        # 价格动量指标
        if use_rsi or use_macd or use_kdj:
            feature_info += "\n价格动量指标: "
            if use_rsi: feature_info += "RSI "
            if use_macd: feature_info += "MACD "
            if use_kdj: feature_info += "KDJ"
        
        # 成交量指标
        if use_obv or use_volume_divergence:
            feature_info += "\n成交量指标: "
            if use_obv: feature_info += "OBV "
            if use_volume_divergence: feature_info += "量价背离"
        
        st.sidebar.info(feature_info)
        
        # 主界面 - 使用三列布局，中间留空作为分隔
        col1, _, col2 = st.columns([1, 0.1, 1])
        
        with col1:
            st.subheader(f'{model_type} 模型训练')
            st.write('点击下方按钮开始训练模型，训练完成后将显示评估指标和预测结果。')
            
            # 改进按钮样式
            if st.button('🚀 开始训练', key='train_button'):
                with st.spinner(f'正在训练 {model_type} 模型...'):
                    # 根据选择的模型类型创建pipeline
                    pipeline = get_pipeline(model_type=model_type)
                    result = pipeline.run_pipeline(
                        stock_code, 
                        start_date.strftime('%Y-%m-%d'),
                        end_date.strftime('%Y-%m-%d'),
                        seq_length=seq_length,
                        epochs=epochs,
                        batch_size=batch_size,
                        use_rsi=use_rsi,
                        use_macd=use_macd,
                        use_kdj=use_kdj,
                        use_obv=use_obv,
                        use_volume_divergence=use_volume_divergence,
                        l2_reg=l2_reg,
                        dropout_rate=dropout_rate,
                        hidden_units=hidden_units,
                        use_callbacks=use_callbacks,
                        patience=patience,
                        min_delta=min_delta,
                        reduce_lr_patience=reduce_lr_patience
                    )
                    
                    if result:
                        st.success(f'{model_type} 模型训练完成！')
                        
                        # 显示模型类型
                        st.info(f'当前使用的模型类型: {model_type}')
                        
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
            st.subheader(f'{model_type} 未来预测')
            st.write('点击下方按钮预测未来股价，预测完成后将显示未来几天的股价预测结果。')
            
            # 改进按钮样式
            if st.button('🔮 预测未来', key='predict_button'):
                with st.spinner(f'正在使用 {model_type} 预测未来股价...'):
                    # 根据选择的模型类型创建pipeline
                    pipeline = get_pipeline(model_type=model_type)
                    future_result = pipeline.predict_future(
                        stock_code,
                        start_date.strftime('%Y-%m-%d'),
                        end_date.strftime('%Y-%m-%d'),
                        future_days=future_days,
                        seq_length=seq_length,
                        use_rsi=use_rsi,
                        use_macd=use_macd,
                        use_kdj=use_kdj,
                        use_obv=use_obv,
                        use_volume_divergence=use_volume_divergence
                    )
                    
                    if future_result:
                        st.success(f'{model_type} 未来股价预测完成！')
                        
                        # 显示模型类型
                        st.info(f'当前使用的模型类型: {model_type}')
                        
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