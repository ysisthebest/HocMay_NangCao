@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ========================================================
echo   CardioScreen 70K - Sang loc Nguy co Tim mach (MLP)
echo   Dang khoi dong may chu tai http://127.0.0.1:5000 ...
echo ========================================================
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:5000"
python app.py
pause
