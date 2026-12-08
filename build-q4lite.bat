@echo off
rem fork: strata-q4-lite (Qwen4-35B-A3B .strata host) for this PC's RTX 5060 Ti (sm_120) + RTX 3060 Ti (sm_86)
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;%PATH%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "V=%~dp0.venv\Scripts"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "PATH=%CUDA_PATH%\bin;%PATH%"
"%V%\cmake.exe" -S "%~dp0engine\src\q4lite" -B "%~dp0build-q4lite" -G Ninja "-DCMAKE_MAKE_PROGRAM=%V%\ninja.exe" -DCMAKE_BUILD_TYPE=Release "-DQ4LITE_CUDA_ARCH=86;120" -DQ4LITE_VENDORED_ZSTD=ON -DQ4LITE_BW_Q4=ON "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%/bin/nvcc.exe" || exit /b 1
"%V%\cmake.exe" --build "%~dp0build-q4lite" --target strata-q4-lite -j 12 || exit /b 1
