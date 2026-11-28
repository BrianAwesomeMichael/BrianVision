@echo off
rem Makes Maya 2026 find BrianVision on this PC: copies BrianVision.mod (which points at the
rem build folder C:\build\BrianVision\maya\BrianVision) into your Maya modules folder.
rem To undo: delete BrianVision.mod from that folder.

set MOD=C:\build\BrianVision\maya\BrianVision.mod
if not exist "%MOD%" (
    echo Build BrianVision first: %MOD% not found.
    pause
    exit /b 1
)
for /f "usebackq delims=" %%D in (`powershell -NoProfile -Command "[Environment]::GetFolderPath('MyDocuments')"`) do set DOCS=%%D
set DEST=%DOCS%\maya\modules
if not exist "%DEST%" mkdir "%DEST%"
copy /y "%MOD%" "%DEST%\BrianVision.mod" >nul
echo Installed: %DEST%\BrianVision.mod
echo Start Maya 2026, then Windows ^> Settings/Preferences ^> Plug-in Manager ^> tick BrianVision.mll (Loaded, and Auto load).
pause
