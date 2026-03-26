# Changelog

## 2026-03-23
- Realtime: bổ sung **pose-gate** cho alarm latch khi KHÔNG dùng `--alarm_latch_only` để giảm false FALL khi ngồi xuống nhanh.
- Train: chạy lại model và cập nhật artifacts production trong `outputs/acc_run4_pw2/` bằng checkpoint từ `outputs/acc_run9_retrain_gate/`.
- Verified: `eval_alarm_video_npz.py` với THR=0.60, ON_COUNT=2, MEAN_GATE=0.13 cho ra metrics như trước.
