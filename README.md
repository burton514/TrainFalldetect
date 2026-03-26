# TrainFalldetect (Production)

Fall detection từ pose-sequence (YOLOv8-pose → pose npz → CNN+BiLSTM+Attention) + **alarm latch** ở mức video để giảm false alarm.

Mục tiêu triển khai thực tế: ưu tiên ổn định, tránh spike 1–2 window làm báo FALL sai.

---

## 1) Cấu trúc thư mục (giữ lại tối thiểu)

- `dataset/` (video `.mp4` theo split)
  - `train/normal`, `train/fall`
  - `val/normal`, `val/fall`
  - `test/normal`, `test/fall`
- `pose_npz/` (pose đã extract theo split)
  - `train/normal|fall/*.npz`
  - `val/normal|fall/*.npz`
  - `test/normal|fall/*.npz`
- `outputs/acc_run4_pw2/`
  - `best_pose_seq_model.pt`
  - `best_pose_seq_model_best_alarm_f2.pt`
  - `final_report.json`
- Scripts (production):
  - `train_eval_pose_seq.py`
  - `eval_alarm_video_npz.py`
  - `realtime_demo.py`
  - `config_pose_seq.py`, `dataset_pose_seq_splits_npz.py`, `model_pose_seq.py`
- YOLO pose model:
  - `yolov8s-pose.pt`

---

## 2) Setup môi trường (Windows + conda)

Repo này chạy tốt trên env conda `falldetect`.

```bat
cd /d C:\Users\Admin\Desktop\TrainFalldetect
setting.bat
```

---

## 3) Train (reproduce bản production)

```bat
cd /d C:\Users\Admin\Desktop\TrainFalldetect
mkdir outputs\acc_run4_pw2

call C:\Users\Admin\anaconda3\Scripts\activate.bat falldetect
set KMP_DUPLICATE_LIB_OK=TRUE

set OUTPUT_DIR=%cd%\outputs\acc_run4_pw2
set SAVE_PATH=%OUTPUT_DIR%\best_pose_seq_model.pt
set REPORT_PATH=%OUTPUT_DIR%\final_report.json

REM pos_weight đang dùng cho bản production
set POS_WEIGHT=2.0

python -u train_eval_pose_seq.py
```

Artifacts:
- `outputs/acc_run4_pw2/best_pose_seq_model.pt`
- `outputs/acc_run4_pw2/best_pose_seq_model_best_alarm_f2.pt`
- `outputs/acc_run4_pw2/final_report.json`

---

## 4) Eval production (VIDEO-LEVEL Alarm latch)

Alarm latch để giảm FP do spike ngẫu nhiên (pose lỗi/occlusion).

**Cấu hình đang dùng:**
- `alarm_thr = 0.60`
- `alarm_on_count = 2`
- `alarm_mean_gate = 0.13`

Chạy eval:
```bat
cd /d C:\Users\Admin\Desktop\TrainFalldetect
call C:\Users\Admin\anaconda3\Scripts\activate.bat falldetect
set KMP_DUPLICATE_LIB_OK=TRUE

set SAVE_PATH=%cd%\outputs\acc_run4_pw2\best_pose_seq_model.pt
set THR=0.60
set ON_COUNT=2
set MEAN_GATE=0.13

python -u eval_alarm_video_npz.py
```

---

## 5) Demo realtime / offline

### Webcam
```bat
cd /d C:\Users\Admin\Desktop\TrainFalldetect
call C:\Users\Admin\anaconda3\Scripts\activate.bat falldetect
set KMP_DUPLICATE_LIB_OK=TRUE

python realtime_demo.py --ckpt_main outputs\acc_run4_pw2\best_pose_seq_model.pt \
  --alarm_thr 0.60 --alarm_on_count 2 --alarm_mean_gate 0.13 --alarm_latch_only
```

### Offline video
```bat
python realtime_demo.py --video path\to\video.mp4 --ckpt_main outputs\acc_run4_pw2\best_pose_seq_model.pt \
  --alarm_thr 0.60 --alarm_on_count 2 --alarm_mean_gate 0.13 --alarm_latch_only --summary_only
```

---

## 6) Quick commands

Dùng `run.bat` cho nhanh:
- `run.bat train`
- `run.bat eval`  (eval alarm latch)
- `run.bat demo_cam`
- `run.bat demo_video path\to\video.mp4`
