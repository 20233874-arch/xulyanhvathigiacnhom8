@echo off
setlocal
if not exist "%~dp0runtime\pythonw.exe" (
    echo Hay giai nen toan bo tep ZIP truoc khi mo phan mem.
    pause
    exit /b 1
)
if not exist "%~dp0app\phan_mem.pyw" (
    echo Khong tim thay ma nguon. Hay giai nen toan bo tep ZIP.
    pause
    exit /b 1
)
set "TCL_LIBRARY=%~dp0runtime\tcl\tcl8.6"
set "TK_LIBRARY=%~dp0runtime\tcl\tk8.6"
start "" "%~dp0runtime\pythonw.exe" -B "%~dp0app\phan_mem.pyw"
