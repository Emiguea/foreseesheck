# 股票预测系统

使用 Python 和 LSTM 神经网络开发的股票价格预测系统。

## 功能特点

- **数据获取**：使用 akshare 库获取股票历史数据（收盘价、最高价、最低价、成交量）
- **数据处理**：数据清洗、归一化、构建时间序列样本
- **模型训练**：使用 LSTM 神经网络进行训练
- **预测回测**：预测未来股价并验证历史表现
- **结果可视化**：使用 matplotlib 可视化预测结果和模型性能
- **用户界面**：使用 streamlit 构建友好的操作界面

## 技术栈

- Python 3.7+
- akshare（数据获取）
- pandas（数据处理）
- tensorflow（LSTM 模型）
- matplotlib（可视化）
- streamlit（用户界面）

## 项目结构

```
foreseesheck/
├── src/
│   ├── data/              # 数据处理模块
│   │   ├── data_fetcher.py       # 数据获取
│   │   └── data_preprocessor.py  # 数据预处理
│   ├── model/             # 模型模块
│   │   ├── lstm_model.py         # LSTM 模型定义
│   │   └── train_predict.py      # 训练与预测流程
│   ├── utils/             # 工具模块
│   │   └── visualization.py      # 结果可视化
│   └── ui/                # 用户界面模块
│       └── app.py                # Streamlit 应用
├── main.py               # 主脚本
├── requirements.txt      # 依赖包
└── README.md             # 项目说明
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行应用

```bash
# 方法 1
streamlit run src/ui/app.py

# 方法 2
python main.py run
```

## 使用说明

1. **选择股票**：从下拉菜单中选择股票或直接输入股票代码
2. **设置参数**：
   - 日期范围：选择历史数据的起止日期
   - 序列长度：使用过去多少天的数据预测未来
   - 训练轮数：模型训练的轮数
   - 批次大小：训练时的批次大小
   - 预测未来天数：要预测的未来天数
3. **开始训练**：点击按钮开始训练模型
4. **预测未来**：点击按钮预测未来股价
5. **查看结果**：查看预测结果、训练历史和模型评估指标

## 注意事项

- 首次运行时，akshare 会下载股票列表数据，可能需要一些时间
- 模型训练时间取决于数据量和参数设置，请耐心等待
- 股票价格预测仅供参考，不构成投资建议

## 示例

![示例界面](https://trae-api-cn.mchost.guru/api/ide/v1/text_to_image?prompt=stock%20prediction%20system%20interface%20with%20streamlit&image_size=landscape_16_9)

## 许可证

MIT