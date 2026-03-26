@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ==============================================
REM setting.bat
REM - Tạo conda env + cài thư viện cần thiết
REM - Dùng cho Windows
REM
REM Usage:
REM   setting.bat            (tự hỏi CPU/GPU)
REM   setting.bat cpu
REM   setting.bat gpu
REM
REM Ghi chú:
REM - Script này KHÔNG cài Miniconda/Anaconda giúp được.
REM   Nếu máy chưa có conda, hãy cài Miniconda trước:
REM   https://docs.conda.io/en/latest/miniconda.html
REM ==============================================

cd /d "%~dp0"

where conda >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Khong tim thay conda. Hay cai Miniconda/Anaconda truoc.
  echo         Sau do mo terminal moi va chay lai setting.bat
  exit /b 1
)

set ENV_NAME=falldetect
set PY_VER=3.10

set TARGET=%~1
if /I "%TARGET%"=="" (
  echo Chon kieu cai PyTorch:
  echo   1^) CPU (khong can NVIDIA)
  echo   2^) GPU (NVIDIA + CUDA)
  set /p CHOICE="Nhap 1 hoac 2: "
  if "%CHOICE%"=="2" (
    set TARGET=gpu
  ) else (
    set TARGET=cpu
  )
)

echo.
echo [INFO] Tao/Cap nhat conda env: %ENV_NAME% (python=%PY_VER%)

REM Tạo env nếu chưa có
conda env list | findstr /I /C:"%ENV_NAME%" >nul
if errorlevel 1 (
  conda create -y -n %ENV_NAME% python=%PY_VER%
  if errorlevel 1 exit /b 1
) else (
  echo [INFO] Env %ENV_NAME% da ton tai. Se tiep tuc cai deps...
)

call conda activate %ENV_NAME%
if errorlevel 1 (
  echo [ERROR] Activate env that bai.
  exit /b 1
)

REM Cập nhật pip
python -m pip install -U pip setuptools wheel

echo.
echo [INFO] Cai cac thu vien co ban...
python -m pip install -U numpy scipy tqdm matplotlib
python -m pip install -U opencv-python
python -m pip install -U ultralytics

echo.
echo [INFO] Cai PyTorch (%TARGET%)...
if /I "%TARGET%"=="gpu" (
  REM Khuyen nghi: CUDA 12.1 (phu hop nhieu GPU gan day)
  REM Neu may khong co NVIDIA hoac cai fail, hay chay lai: setting.bat cpu
  conda install -y pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
  if errorlevel 1 (
    echo [WARN] Cai GPU bi loi. Thu chuyen sang CPU: setting.bat cpu
    exit /b 1
  )
) else (
  REM CPU-only
  conda install -y pytorch torchvision torchaudio cpuonly -c pytorch
  if errorlevel 1 (
    echo [WARN] Cai CPU qua conda bi loi. Thu pip CPU...
    python -m pip install -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    if errorlevel 1 exit /b 1
  )
)

echo.
echo [INFO] Kiem tra nhanh torch + cuda...
python -c "import torch; print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available())"

echo.
echo [OK] Setup xong.
echo Goi y chay:
echo   run.bat eval
echo   run.bat demo

endlocal
