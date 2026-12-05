@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
set CMAKE=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe
set NINJA=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe
set CMAKE_BUILD_PARALLEL_LEVEL=%NUMBER_OF_PROCESSORS: =%
set CMAKE_PREFIX_PATH=%USERPROFILE%\miniconda3\Library
set REPO_ROOT=%~dp0
set REPO_ROOT=%REPO_ROOT:~0,-1%
set PATH=%REPO_ROOT%\.deps\occt\Library\bin;%PATH%
"%CMAKE%" -S "%REPO_ROOT%" -B "%REPO_ROOT%\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM="%NINJA%" -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_PREFIX_PATH="%CMAKE_PREFIX_PATH%"
if errorlevel 1 exit /b 1
"%CMAKE%" --build "%REPO_ROOT%\build"
if errorlevel 1 exit /b 1
"%REPO_ROOT%\build\tests\obrussa-kernel-tests.exe" > "%REPO_ROOT%\build\kernel_tests_ci.log" 2>&1
if errorlevel 1 exit /b %ERRORLEVEL%
"%REPO_ROOT%\build\tests\obrussa-kernel-tests.exe" "[g10]" > "%REPO_ROOT%\build\kernel_tests_nightly.log" 2>&1
exit /b %ERRORLEVEL%
