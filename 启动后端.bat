@echo off
chcp 65001 >nul
title 梨花授粉状态智能识别与标注系统 - 后端服务
echo ========================================
echo   梨花授粉状态智能识别与标注系统
echo ========================================
echo.

:: 检查 Python 是否安装
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未检测到 Python，请先安装 Python 3.8+
    pause
    exit /b 1
)

:: 进入后端目录
cd /d "%~dp0backend"

:: 检查是否已安装依赖
python -c "import fastapi" >nul 2>&1
if %errorlevel% neq 0 (
    echo [信息] 正在安装依赖...
    python -m pip install -r requirements.txt
    echo.
)

:: 启动后端服务
echo [信息] 正在启动后端服务...
echo [信息] 后端地址: http://localhost:8000
echo [信息] API文档: http://localhost:8000/docs
echo.
echo [提示] 此窗口请勿关闭，关闭后服务将停止
echo [提示] 启动完成后请打开前端页面
echo.

:: 等待服务启动
start http://localhost:8000/docs

:: 使用 python -m uvicorn 启动（避免直接调用 uvicorn 可能的问题）
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
