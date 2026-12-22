@echo off
rem fork: the main strata engine in the Qwen4-35B-A3B shape (q4_lite) for this PC (RTX 5060 Ti sm_120 + RTX 3060 Ti sm_86)
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;%PATH%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "V=%~dp0.venv\Scripts"
"%V%\cmake.exe" -S "%~dp0engine" -B "%~dp0build-qwen4-main" -G Ninja "-DCMAKE_MAKE_PROGRAM=%V%\ninja.exe" -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_INKLING2=OFF "-DCMAKE_CUDA_ARCHITECTURES=86;120" "-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.4/bin/nvcc.exe" %* || exit /b 1
"%V%\cmake.exe" --build "%~dp0build-qwen4-main" --target strata -j 12 || exit /b 1
