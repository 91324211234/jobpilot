@echo off
chcp 65001 >nul
echo ====================================================
echo   正在启动 JobPilot AI · 智能靶向求职陪跑平台
echo   启动后请用浏览器打开: http://localhost:8501
echo ====================================================
cd /d "%~dp0"
start "" /b cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8501"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
) else if exist "..\jobpilot\.venv\Scripts\python.exe" (
    "..\jobpilot\.venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
) else (
    python -m streamlit run app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
)
pause
