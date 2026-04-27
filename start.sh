#!/bin/bash
# 梨花授粉状态智能识别与标注系统 - 启动脚本

echo "========================================"
echo "  梨花授粉状态智能识别与标注系统"
echo "========================================"
echo ""

# 进入后端目录
cd "$(dirname "$0")/backend"

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo "[错误] 未检测到 Python3，请先安装 Python 3.8+"
    exit 1
fi

# 安装依赖
python3 -c "import fastapi" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "[信息] 正在安装依赖..."
    pip3 install -r requirements.txt --break-system-packages
    echo ""
fi

# 启动后端服务
echo "[信息] 正在启动后端服务..."
echo "[信息] 后端地址: http://localhost:8000"
echo "[信息] API文档: http://localhost:8000/docs"
echo ""
echo "请在浏览器中打开 frontend/index.html 文件使用系统"
echo ""

python3 -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
