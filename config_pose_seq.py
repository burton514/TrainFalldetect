from dataclasses import dataclass, field
import os


@dataclass
class CFG:
    # ===================== PATHS =====================
    root_dir: str = field(default_factory=lambda: os.path.dirname(os.path.abspath(__file__)))
    dataset_root: str = ""
    poses_root: str = ""
    yolo_model_path: str = ""
    output_dir: str = ""
    save_path: str = ""
    report_path: str = ""

    # ===================== DATA =====================
    fps_target: int = 15
    num_kp: int = 17
    # Input channels per keypoint.
    # 3 = (x,y,conf). We extend with kinematic "IMU-like" features derived from pose:
    # dx,dy, ddx,ddy, plus broadcasted torso_angle and body_height.
    in_ch: int = 9
    seq_len: int = 30
    stride: int = 2
    norm_conf_thr: float = 0.05
    norm_clip_xy: float = 3.0
    # norm_mode: "frame" (cũ) hoặc "seq" (mới, giữ động học tốt hơn cho fall detection)
    norm_mode: str = "seq"

    # ===================== TRAIN =====================
    seed: int = 42
    epochs: int = 100
    batch_size: int = 24
    num_workers: int = 0
    lr: float = 1.5e-4
    weight_decay: float = 2e-3
    dropout: float = 0.50
    input_dropout: float = 0.16
    attn_dropout: float = 0.20
    grad_clip: float = 5.0
    early_stop_patience: int = 10
    early_stop_min_delta: float = 1e-4
    monitor_metric: str = "val_alarm_acc"       # ưu tiên giảm báo động giả ở video-level
    monitor_mode: str = "max"                   # min cho loss, max cho metric

    # ===================== LOSS =====================
    use_focal: bool = False
    focal_gamma: float = 2.0
    label_smoothing: float = 0.02

    # ===================== LR SCHEDULER =====================
    scheduler_enable: bool = True
    scheduler_factor: float = 0.5
    scheduler_patience: int = 1
    scheduler_min_lr: float = 5e-6

    # ===================== AUGMENT =====================
    aug_enable: bool = True
    aug_jitter_std: float = 0.020
    aug_shift_std: float = 0.025
    aug_scale_min: float = 0.88
    aug_scale_max: float = 1.12
    aug_rot_deg: float = 15.0
    aug_time_warp_p: float = 0.45
    aug_kp_drop_p: float = 0.20
    aug_hflip_p: float = 0.50
    aug_time_mask_p: float = 0.35
    aug_time_mask_max: int = 5
    aug_conf_noise_std: float = 0.03
    aug_limb_drop_p: float = 0.25
    aug_limb_drop_max_frames: int = 8
    aug_freeze_p: float = 0.15
    aug_freeze_max_frames: int = 4

    # ===================== MODEL =====================
    cnn_ch: int = 32
    lstm_h: int = 48
    lstm_layers: int = 1
    head_hidden: int = 64

    # ===================== SAMPLING =====================
    use_weighted_sampler: bool = False

    # ===================== THRESHOLD SEARCH =====================
    search_threshold_on_val: bool = True
    thr_beta: float = 2.0
    thr_min: float = 0.15
    thr_max: float = 0.70
    thr_steps: int = 23
    alarm_on_count: int = 2

    # ===================== POSITIVE WINDOW MINING =====================
    pos_window_mining: bool = True
    pos_keep_ratio: float = 0.25
    pos_keep_min: int = 6
    pos_expand_radius: int = 1
    normal_keep_every: int = 2
    train_start_jitter: int = 1

    # ===================== HARD NEGATIVE MINING (NORMAL windows) =====================
    # Dùng model hiện có để chọn các window NORMAL khó (p cao) đưa vào train.
    hard_negative_mining: bool = False  # tạm tắt; bật lại khi cần hard negative mining sau khi đã có model ổn
    hn_keep_ratio: float = 0.25   # giữ top 25% NORMAL windows khó nhất theo từng video
    hn_keep_min: int = 8          # tối thiểu mỗi video NORMAL giữ lại bao nhiêu window
    hn_ckpt_path: str = "best_pose_seq_model.pt"  # ckpt dùng để mine hard negatives (đường dẫn tương đối từ root_dir)

    # ===================== RUNTIME FALL RULES =====================
    runtime_thr_high: float = -1.0  # <0 => tự đọc từ checkpoint
    runtime_thr_low_ratio: float = 0.65
    runtime_mean_gate_ratio: float = 0.65
    runtime_very_high_p: float = 0.85

    def __post_init__(self):
        # Allow overrides via environment variables so we can run multiple seeds/splits
        # without editing files each time.
        env_dataset_root = os.getenv("DATASET_ROOT", "").strip()
        env_poses_root = os.getenv("POSES_ROOT", "").strip()
        env_output_dir = os.getenv("OUTPUT_DIR", "").strip()
        env_save_path = os.getenv("SAVE_PATH", "").strip()
        env_report_path = os.getenv("REPORT_PATH", "").strip()
        env_seed = os.getenv("SEED", "").strip()

        if not self.dataset_root:
            self.dataset_root = os.path.join(self.root_dir, "dataset")
        if env_dataset_root:
            self.dataset_root = env_dataset_root

        if not self.poses_root:
            self.poses_root = os.path.join(self.root_dir, "pose_npz")
        if env_poses_root:
            self.poses_root = env_poses_root

        if not self.yolo_model_path:
            self.yolo_model_path = os.path.join(self.root_dir, "yolov8s-pose.pt")

        if not self.output_dir:
            self.output_dir = self.root_dir
        if env_output_dir:
            self.output_dir = env_output_dir

        if env_seed:
            try:
                self.seed = int(env_seed)
            except Exception:
                pass

        if not self.save_path:
            self.save_path = os.path.join(self.output_dir, "best_pose_seq_model.pt")
        if env_save_path:
            self.save_path = env_save_path

        if not self.report_path:
            self.report_path = os.path.join(self.output_dir, "final_report_15fps.json")
        if env_report_path:
            self.report_path = env_report_path
