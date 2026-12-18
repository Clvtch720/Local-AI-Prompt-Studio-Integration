@echo off
cd /d "%~dp0..\desktop"
if not exist node_modules npm install
npm start
pause
