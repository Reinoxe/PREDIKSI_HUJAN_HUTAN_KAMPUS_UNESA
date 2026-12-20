@echo off
setlocal
cd /d "%~dp0"
title Web Wrapper Prediksi Hujan Juanda

if not exist ".streamlit" mkdir ".streamlit"
if exist ".streamlit\config.toml" goto run

> ".streamlit\config.toml" echo [theme]
>> ".streamlit\config.toml" echo base = "light"
>> ".streamlit\config.toml" echo primaryColor = "#1F6FB5"
>> ".streamlit\config.toml" echo backgroundColor = "#F2F6F8"
>> ".streamlit\config.toml" echo secondaryBackgroundColor = "#E3EBF0"
>> ".streamlit\config.toml" echo textColor = "#14283A"
>> ".streamlit\config.toml" echo.
>> ".streamlit\config.toml" echo [browser]
>> ".streamlit\config.toml" echo gatherUsageStats = false

:run
python -m streamlit run app.py
pause
