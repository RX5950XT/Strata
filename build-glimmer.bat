@echo off
rem fork: build strata-glimmer (Muse-Glimmer 1.5 30B engine) for this PC's cards (RTX 5060 Ti sm_120 + RTX 3060 Ti sm_86)
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;%PATH%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "V=%~dp0.venv\Scripts"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "PATH=%CUDA_PATH%\bin;%PATH%"
"%V%\cmake.exe" -S "%~dp0engine\src\glimmer" -B "%~dp0build-glimmer" -G Ninja "-DCMAKE_MAKE_PROGRAM=%V%\ninja.exe" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=86;120" -DSTRATA_GLIMMER_AVX2=ON "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%/bin/nvcc.exe" || exit /b 1
"%V%\cmake.exe" --build "%~dp0build-glimmer" --target strata-glimmer -j 10 || exit /b 1
