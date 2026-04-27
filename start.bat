@echo off
chcp 65001 >nul
title 梨花授粉系统 - 后端服务
color 0A

echo.
echo ========================================
echo   梨花授粉状态智能识别与标注系统
echo ========================================
echo.

:: 检查 Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未检测到 Python，请先安装 Python 3.9+
    pause
    exit /b 1
)

:: 强制进入后端目录（%~dp0 = 本脚本所在目录）
cd /d "%~dp0backend"
if %errorlevel% neq 0 (
    echo [错误] 无法进入后端目录
    pause
    exit /b 1
)
echo [信息] 工作目录: %cd%

:: 检查依赖
python -c "import fastapi" >nul 2>&1
if %errorlevel% neq 0 (
    echo [信息] 首次运行，正在安装依赖...
    python -m pip install -r requirements.txt
    echo.
)

echo [信息] 正在启动后端服务...
echo [信息] 后端地址: http://localhost:8000
echo [信息] API文档: http://localhost:8000/docs
echo.
echo ========================================
echo   后端服务已启动！
echo   此窗口请勿关闭
echo   关闭后将停止服务
echo ========================================
echo.

:: 自动打开前端页面
start "" "%~dp0frontend\index.html"

:: 启动后端
:: 使用 python main.py（更可靠，不依赖 uvicorn 命令行）
python main.py
