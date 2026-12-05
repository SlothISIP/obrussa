@echo off
set REPO_ROOT=%~dp0
set REPO_ROOT=%REPO_ROOT:~0,-1%
set PATH=%REPO_ROOT%\.deps\occt\Library\bin;%USERPROFILE%\miniconda3\Library\bin;%PATH%
set QT_PLUGIN_PATH=%USERPROFILE%\miniconda3\Library\lib\qt6\plugins
set QT_OPENGL=desktop
"%REPO_ROOT%\build\ui\obrussa-cad.exe" %*
exit /b %ERRORLEVEL%
