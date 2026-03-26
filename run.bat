@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ==============================================
REM run.bat
REM - Chay train/eval/demo cho project TrainFalldetect
REM
REM Usage:
REM   run.bat train
REM   run.bat eval
REM   run.bat demo_cam
REM   run.bat demo_video path\to\video.mp4
REM ==============================================

cd /d "%~dp0"

where conda >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Khong tim thay conda. Hay chay setting.bat truoc ^(sau khi cai Miniconda^).
  exit /b 1
)

set ENV_NAME=falldetect
call conda activate %ENV_NAME%
if errorlevel 1 (
  echo [ERROR] Khong activate duoc env %ENV_NAME%. Hay chay setting.bat.
  exit /b 1
)

REM Workaround loi OpenMP (Windows)
set KMP_DUPLICATE_LIB_OK=TRUE

set CMD=%~1
if /I "%CMD%"=="" set CMD=help

REM Default paths
set OUT_DIR=%cd%\outputs\acc_run4_pw2
set SAVE_PATH=%OUT_DIR%\best_pose_seq_model.pt
set REPORT_PATH=%OUT_DIR%\final_report.json

if /I "%CMD%"=="help" (
  echo.
  echo Commands:
  echo   run.bat train
  echo   run.bat eval
  REM eval_alarm deprecated; use run.bat eval
  echo   run.bat demo_cam
  echo   run.bat demo_video path\to\video.mp4
  echo.
  echo Files:
  echo   setting.bat  ^(tao env + cai deps^)
  exit /b 0
)

if /I "%CMD%"=="train" (
  echo.
  echo [INFO] Train -> %OUT_DIR%
  if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

  set OUTPUT_DIR=%OUT_DIR%
  set SAVE_PATH=%SAVE_PATH%
  set REPORT_PATH=%REPORT_PATH%

  REM Option: tune pos_weight (da dung trong acc_run2)
  if "%POS_WEIGHT%"=="" set POS_WEIGHT=2.0

  python -u train_eval_pose_seq.py
  exit /b %ERRORLEVEL%
)

if /I "%CMD%"=="eval" (
  echo.
  echo [INFO] Eval ALARM latch - production
  echo        ckpt=%SAVE_PATH%
  echo        THR=0.60  ON_COUNT=2  MEAN_GATE=0.13
  set SAVE_PATH=%SAVE_PATH%
  set THR=0.60
  set ON_COUNT=2
  set MEAN_GATE=0.13
  python -u eval_alarm_video_npz.py
  exit /b %ERRORLEVEL%
)

REM eval_alarm removed: use `run.bat eval`

if /I "%CMD%"=="demo_cam" (
  echo.
  echo [INFO] Realtime demo webcam - production: pose-gate + alarm latch
  python realtime_demo.py --ckpt_main "%SAVE_PATH%" --ckpt_alarm "%OUT_DIR%\best_pose_seq_model_best_alarm_f2.pt" --alarm_thr 0.60 --alarm_on_count 2 --alarm_mean_gate 0.13
  exit /b %ERRORLEVEL%
)

if /I "%CMD%"=="demo_video" (
  set VID=%~2
  if "%VID%"=="" (
    echo [ERROR] Thieu duong dan video.
    echo Vi du: run.bat demo_video path\to\video.mp4
    exit /b 1
  )
  echo.
  echo [INFO] Offline demo video=%VID% - production: pose-gate + alarm latch
  python realtime_demo.py --video "%VID%" --ckpt_main "%SAVE_PATH%" --ckpt_alarm "%OUT_DIR%\best_pose_seq_model_best_alarm_f2.pt" --alarm_thr 0.60 --alarm_on_count 2 --alarm_mean_gate 0.13 --summary_only
  exit /b %ERRORLEVEL%
)

echo [ERROR] Lenh khong hop le: %CMD%
exit /b 1
