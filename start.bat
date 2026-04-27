@echo off
chcp 65001 >nul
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
    pip install -r requirements.txt --break-system-packages
    echo.
)

:: 启动后端服务
echo [信息] 正在启动后端服务...
echo [信息] 后端地址: http://localhost:8000
echo [信息] API文档: http://localhost:8000/docs
echo.
echo 请在浏览器中打开 frontend/index.html 文件使用系统
echo.
start http://localhost:8000/docs
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
pause
