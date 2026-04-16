#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
股票预测系统主脚本
"""

import os
import sys
from src.ui.app import StockPredictionApp

def main():
    """
    主函数
    """
    print("启动股票预测系统...")
    print("请在浏览器中打开 Streamlit 应用")
    print("\n使用方法:")
    print("1. 安装依赖: pip install -r requirements.txt")
    print("2. 运行应用: streamlit run src/ui/app.py")
    print("\n或者直接运行此脚本:")
    print("streamlit run main.py")

if __name__ == "__main__":
    # 检查是否直接运行此脚本
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        # 运行 Streamlit 应用
        os.system("streamlit run src/ui/app.py")
    else:
        main()