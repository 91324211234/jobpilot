@echo off
chcp 65001 >nul
echo ====================================================
echo   正在启动 JobPilot AI · 智能靶向求职陪跑平台
echo   启动后请用浏览器打开: http://localhost:8501
echo ====================================================
cd /d "%~dp0"
D:\Anaconda3\python.exe -m streamlit run app.py --server.port 8501
pause
