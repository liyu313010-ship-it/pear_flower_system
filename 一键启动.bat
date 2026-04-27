@echo off
chcp 65001 >nul
title 梨花授粉系统 - 一键启动
color 0A

echo.
echo ========================================
echo   梨花授粉状态智能识别与标注系统
echo   一键启动脚本
echo ========================================
echo.

:: 检查 Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未检测到 Python
    pause
    exit /b 1
)

echo [1/3] 启动后端服务...
cd /d "%~dp0backend"

:: 后台启动后端（新窗口）
set BACKEND_DIR=%~dp0backend
start "梨花授粉 - 后端服务" cmd /k "cd /d %BACKEND_DIR% && echo [梨花授粉] 后端启动中... && python main.py"

echo [2/3] 等待后端启动...
timeout /t 3 /nobreak >nul

:: 打开前端页面
echo [3/3] 打开前端页面...
start "" "%~dp0frontend\index.html"

echo.
echo ========================================
echo   启动完成！
echo ========================================
echo.
echo   后端服务: http://localhost:8000
echo   API文档:  http://localhost:8000/docs
echo   前端页面: 已自动打开
echo.
echo   提示:
echo   - 后端服务在独立的命令行窗口中运行
echo   - 关闭后端窗口即可停止服务
echo   - 关闭前端浏览器标签页不影响后端
echo.
echo ========================================

timeout /t 3 /nobreak >nul
