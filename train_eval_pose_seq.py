import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import asdict, is_dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from config_pose_seq import CFG
from dataset_pose_seq_splits_npz import PoseSeqDatasetNPZ
from model_pose_seq import CNN_BiLSTM_Attn


# ============================================================
# TRAIN / EVAL - REWRITE TO GIẢM OVERFIT + GIỮ FORM LOG CŨ
# - log mỗi epoch có: loss / accuracy / val_loss / val_accuracy
# - monitor mặc định: val_loss
# - early stopping: val_loss
# - lưu 2 checkpoint: best main + best alarm_f2
# ============================================================


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def smooth_labels(y: torch.Tensor, eps: float) -> torch.Tensor:
    if eps <= 0:
        return y
    return y * (1.0 - eps) + 0.5 * eps


class FocalBCEWithLogits(nn.Module):
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=self.pos_weight,
        )
        p = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, p, 1.0 - p)
        focal = (1.0 - pt).pow(self.gamma)
        return (focal * bce).mean()


def unpack_batch(batch):
    if isinstance(batch, dict):
        x = batch.get("x", batch.get("pose", batch.get("input")))
        y = batch.get("y", batch.get("label", batch.get("target")))
        if x is None or y is None:
            raise ValueError("Batch dict must contain x/y or pose/label.")
        return x, y

    if isinstance(batch, (list, tuple)):
        if len(batch) < 2:
            raise ValueError("Batch tuple/list must contain at least (x, y).")
        return batch[0], batch[1]

    raise TypeError(f"Unsupported batch type: {type(batch)}")


def to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


@torch.no_grad()
def evaluate_epoch(model, loader, device, criterion, label_smoothing=0.0, acc_thr=0.5):
    model.eval()
    all_probs, all_labels = [], []
    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0

    for batch in loader:
        x, y = unpack_batch(batch)
        x = x.float().to(device, non_blocking=True)
        y = y.float().view(-1).to(device, non_blocking=True)
        y_eval = y

        logits, _ = model(x)
        loss = criterion(logits, y_eval)
        probs = torch.sigmoid(logits)
        preds = (probs >= acc_thr).float()

        bs = y.numel()
        total_loss += float(loss.item()) * bs
        total_correct += float((preds == y).sum().item())
        total_samples += bs

        all_probs.append(probs.detach().cpu().numpy().reshape(-1))
        all_labels.append(y.detach().cpu().numpy().reshape(-1))

    if total_samples == 0:
        return {
            "loss": 0.0,
            "accuracy": 0.0,
            "probs": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.float32),
        }

    probs = np.concatenate(all_probs, axis=0).astype(np.float32)
    labels = np.concatenate(all_labels, axis=0).astype(np.float32)
    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "probs": probs,
        "labels": labels,
    }


def train_one_epoch(model, loader, device, optimizer, criterion, cfg: CFG, acc_thr=0.5):
    model.train()
    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0

    for batch in loader:
        x, y = unpack_batch(batch)
        x = x.float().to(device, non_blocking=True)
        y = y.float().view(-1).to(device, non_blocking=True)
        y_s = smooth_labels(y, cfg.label_smoothing)

        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = criterion(logits, y_s)
        loss.backward()

        if float(getattr(cfg, "grad_clip", 0.0)) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))

        optimizer.step()

        with torch.no_grad():
            probs = torch.sigmoid(logits)
            preds = (probs >= acc_thr).float()
            bs = y.numel()
            total_loss += float(loss.item()) * bs
            total_correct += float((preds == y).sum().item())
            total_samples += bs

    if total_samples == 0:
        return 0.0, 0.0
    return total_loss / total_samples, total_correct / total_samples


def confusion_from_probs(p: np.ndarray, y: np.ndarray, thr: float):
    pred = (p >= thr).astype(np.float32)
    y = y.astype(np.float32)
    tp = float((pred * y).sum())
    fp = float((pred * (1.0 - y)).sum())
    fn = float(((1.0 - pred) * y).sum())
    tn = float(((1.0 - pred) * (1.0 - y)).sum())
    return tp, fp, fn, tn


def metrics_from_cm(tp, fp, fn, tn, beta=2.0):
    denom = max(tp + fp + fn + tn, 1e-9)
    acc = (tp + tn) / denom
    prec = tp / max(tp + fp, 1e-9)
    rec = tp / max(tp + fn, 1e-9)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
    b2 = beta * beta
    fbeta = (1.0 + b2) * prec * rec / max(b2 * prec + rec, 1e-9)
    posrate = (tp + fp) / denom
    spec = tn / max(tn + fp, 1e-9)
    return acc, prec, rec, f1, fbeta, posrate, spec


def extract_index_item(item):
    if isinstance(item, dict):
        video_id = str(item.get("pose_path", item.get("path", item.get("video", item.get("video_id", "unknown")))))
        start = int(item.get("start", item.get("start_idx", item.get("offset", 0))))
        label = int(item.get("label", item.get("y", item.get("target", 0))))
        return video_id, start, label

    if isinstance(item, (tuple, list)):
        if len(item) >= 3:
            return str(item[0]), int(item[1]), int(item[2])
        if len(item) == 2:
            return str(item[0]), 0, int(item[1])
        if len(item) == 1:
            return str(item[0]), 0, 0

    return str(item), 0, 0


def get_dataset_index(dataset):
    for attr in ["index", "indices", "samples", "items", "inds"]:
        if hasattr(dataset, attr):
            return list(getattr(dataset, attr))
    return list(range(len(dataset)))


class AlarmLatch:
    def __init__(self, on_count=2, off_count=999999):
        self.on_count = int(on_count)
        self.off_count = int(off_count)
        self.pos_streak = 0
        self.neg_streak = 0
        self.latched = False

    def step(self, p: float, thr: float):
        cur = 1 if p >= thr else 0
        if cur == 1:
            self.pos_streak += 1
            self.neg_streak = 0
        else:
            self.neg_streak += 1
            self.pos_streak = 0

        if (not self.latched) and (self.pos_streak >= self.on_count):
            self.latched = True
        if self.latched and (self.neg_streak >= self.off_count):
            self.latched = False
        return self.latched


def group_by_video(dataset, probs: np.ndarray, labels: np.ndarray):
    index_items = get_dataset_index(dataset)
    groups = defaultdict(list)
    n = min(len(index_items), len(probs), len(labels))
    for i in range(n):
        vid, start, _ = extract_index_item(index_items[i])
        groups[vid].append((int(start), float(probs[i]), int(labels[i])))
    for vid in groups:
        groups[vid].sort(key=lambda x: x[0])
    return groups


def evaluate_alarm_metrics(dataset, probs: np.ndarray, labels: np.ndarray, thr: float, on_count: int = 2):
    groups = group_by_video(dataset, probs, labels)
    tp = fp = fn = tn = 0.0

    for _, items in groups.items():
        ys = np.array([it[2] for it in items], dtype=np.int32)
        ps = np.array([it[1] for it in items], dtype=np.float32)
        y_vid = int(ys.max() > 0) if len(ys) else 0

        latch = AlarmLatch(on_count=on_count, off_count=999999)
        pred_vid = 0
        for p in ps:
            if latch.step(float(p), thr):
                pred_vid = 1
                break

        if pred_vid == 1 and y_vid == 1:
            tp += 1.0
        elif pred_vid == 1 and y_vid == 0:
            fp += 1.0
        elif pred_vid == 0 and y_vid == 1:
            fn += 1.0
        else:
            tn += 1.0

    acc, prec, rec, f1, f2, posrate, spec = metrics_from_cm(tp, fp, fn, tn, beta=2.0)
    return {
        "alarm_accuracy": float(acc),
        "alarm_precision": float(prec),
        "alarm_recall": float(rec),
        "alarm_f1": float(f1),
        "alarm_f2": float(f2),
        "alarm_posrate": float(posrate),
        "alarm_specificity": float(spec),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "num_videos": int(len(groups)),
    }


def build_rank_key(seq_m: dict, alarm_m: dict):
    return (
        float(alarm_m["alarm_f2"]),
        float(alarm_m["alarm_recall"]),
        float(alarm_m["alarm_precision"]),
        float(seq_m["rec"]),
        float(seq_m["f2"]),
        float(seq_m["prec"]),
        float(seq_m["acc"]),
    )


def find_best_threshold(dataset, p: np.ndarray, y: np.ndarray, cfg: CFG):
    thr_min = float(getattr(cfg, "thr_min", 0.15))
    thr_max = float(getattr(cfg, "thr_max", 0.70))
    thr_steps = int(getattr(cfg, "thr_steps", 23))
    beta = float(getattr(cfg, "thr_beta", 2.0))
    on_count = int(getattr(cfg, "alarm_on_count", 2))

    if len(p) == 0:
        zero_seq = {"acc": 0.0, "prec": 0.0, "rec": 0.0, "f1": 0.0, "f2": 0.0, "posrate": 0.0, "specificity": 0.0, "tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0}
        zero_alarm = {"alarm_accuracy": 0.0, "alarm_precision": 0.0, "alarm_recall": 0.0, "alarm_f1": 0.0, "alarm_f2": 0.0, "alarm_posrate": 0.0, "alarm_specificity": 0.0, "tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0, "num_videos": 0}
        return 0.5, zero_seq, zero_alarm

    best_thr = 0.5
    best_key = None
    best_seq = None
    best_alarm = None

    for thr in np.linspace(thr_min, thr_max, thr_steps):
        tp, fp, fn, tn = confusion_from_probs(p, y, float(thr))
        seq_acc, seq_prec, seq_rec, seq_f1, seq_f2, seq_posrate, seq_spec = metrics_from_cm(tp, fp, fn, tn, beta=beta)
        seq_m = {
            "acc": float(seq_acc),
            "prec": float(seq_prec),
            "rec": float(seq_rec),
            "f1": float(seq_f1),
            "f2": float(seq_f2),
            "posrate": float(seq_posrate),
            "specificity": float(seq_spec),
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
            "tn": float(tn),
        }
        alarm_m = evaluate_alarm_metrics(dataset, p, y, float(thr), on_count=on_count)
        rank_key = build_rank_key(seq_m, alarm_m)
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_thr = float(thr)
            best_seq = seq_m
            best_alarm = alarm_m

    return best_thr, best_seq, best_alarm


def build_weighted_sampler(train_ds):
    index_items = get_dataset_index(train_ds)
    labels = np.array([extract_index_item(it)[2] for it in index_items], dtype=np.int32)
    pos = int(labels.sum())
    neg = int(len(labels) - pos)
    w_pos = (neg / max(pos, 1)) if pos > 0 else 1.0
    weights = np.where(labels == 1, w_pos, 1.0).astype(np.float32)
    return WeightedRandomSampler(weights.tolist(), num_samples=len(weights), replacement=True)


def compute_pos_weight(train_ds, device):
    index_items = get_dataset_index(train_ds)
    labels = np.array([extract_index_item(it)[2] for it in index_items], dtype=np.int32)
    pos = int(labels.sum())
    neg = int(len(labels) - pos)
    if pos <= 0:
        return None
    return torch.tensor([neg / max(pos, 1)], dtype=torch.float32, device=device)


def make_loader(dataset, cfg: CFG, shuffle=False, sampler=None):
    return DataLoader(
        dataset,
        batch_size=int(cfg.batch_size),
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=int(getattr(cfg, "num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def keras_bar(cur_step: int, total_steps: int, width: int = 30):
    total_steps = max(int(total_steps), 1)
    cur_step = int(min(max(cur_step, 0), total_steps))
    filled = int(width * cur_step / total_steps)
    if filled <= 0:
        return ">" + "." * (width - 1)
    if filled >= width:
        return "=" * width
    return "=" * (filled - 1) + ">" + "." * (width - filled)


def format_metric(v):
    if v is None:
        return "None"
    if isinstance(v, (int, float, np.floating)):
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return f"{float(v):.5f}"
    return str(v)


def is_improved(current: float, best: float, mode: str, min_delta: float):
    if best is None:
        return True
    if mode == "min":
        return current < (best - min_delta)
    return current > (best + min_delta)


def cfg_to_dict(cfg: CFG):
    if is_dataclass(cfg):
        return asdict(cfg)
    return dict(vars(cfg))


def main():
    cfg = CFG()
    set_seed(int(cfg.seed))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device={device}")

    train_ds = PoseSeqDatasetNPZ(cfg, split="train", training=True)
    val_ds = PoseSeqDatasetNPZ(cfg, split="val", training=False)
    test_ds = PoseSeqDatasetNPZ(cfg, split="test", training=False)

    print(f"[INFO] train_seqs={len(train_ds)} | val_seqs={len(val_ds)} | test_seqs={len(test_ds)}")
    print(f"[INFO] save_path={cfg.save_path}")

    sampler = build_weighted_sampler(train_ds) if bool(getattr(cfg, "use_weighted_sampler", False)) else None
    train_loader = make_loader(train_ds, cfg, shuffle=(sampler is None), sampler=sampler)
    val_loader = make_loader(val_ds, cfg, shuffle=False, sampler=None)
    test_loader = make_loader(test_ds, cfg, shuffle=False, sampler=None)

    model = CNN_BiLSTM_Attn(cfg).to(device)
    pos_weight = compute_pos_weight(train_ds, device)

    # Allow overriding pos_weight from env for better control of FP/FN trade-off.
    # POS_WEIGHT="none" disables pos_weight.
    env_pw = os.getenv("POS_WEIGHT", "").strip()
    if env_pw:
        if env_pw.lower() in ("none", "null", "off", "false", "0"):
            pos_weight = None
        else:
            try:
                pos_weight = torch.tensor([float(env_pw)], dtype=torch.float32, device=device)
            except Exception:
                pass

    print(f"[INFO] sampler={sampler is not None} | pos_weight={(None if pos_weight is None else float(pos_weight.item()))}")

    if bool(getattr(cfg, "use_focal", False)):
        criterion = FocalBCEWithLogits(gamma=float(cfg.focal_gamma), pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    eval_criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
    )
    scheduler = None
    if bool(getattr(cfg, "scheduler_enable", False)):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(getattr(cfg, "scheduler_factor", 0.5)),
            patience=int(getattr(cfg, "scheduler_patience", 2)),
            min_lr=float(getattr(cfg, "scheduler_min_lr", 1e-6)),
        )

    monitor_metric = str(getattr(cfg, "monitor_metric", "val_loss"))
    monitor_mode = str(getattr(cfg, "monitor_mode", "min" if "loss" in monitor_metric else "max")).lower()
    min_delta = float(getattr(cfg, "early_stop_min_delta", 1e-4))
    patience = int(getattr(cfg, "early_stop_patience", 5))

    best_main_value = None
    best_main_epoch = 0
    best_main_thr = 0.5
    best_alarm_f2 = -float("inf")
    best_alarm_epoch = 0
    no_improve = 0
    best_main_metrics = None
    best_alarm_metrics = None

    best_alarm_path = os.path.splitext(cfg.save_path)[0] + "_best_alarm_f2.pt"

    for ep in range(1, int(cfg.epochs) + 1):
        t0 = time.time()
        total_steps = max(len(train_loader), 1)

        train_loss, train_acc = train_one_epoch(model, train_loader, device, optimizer, criterion, cfg, acc_thr=0.5)
        val_out = evaluate_epoch(model, val_loader, device, eval_criterion, label_smoothing=0.0, acc_thr=0.5)

        val_probs = val_out["probs"]
        val_labels = val_out["labels"]
        if bool(getattr(cfg, "search_threshold_on_val", True)):
            thr, val_seq_m, val_alarm_m = find_best_threshold(val_ds, val_probs, val_labels, cfg)
        else:
            thr = 0.5
            tp, fp, fn, tn = confusion_from_probs(val_probs, val_labels, thr)
            seq_acc, seq_prec, seq_rec, seq_f1, seq_f2, seq_posrate, seq_spec = metrics_from_cm(tp, fp, fn, tn, beta=float(cfg.thr_beta))
            val_seq_m = {
                "acc": float(seq_acc), "prec": float(seq_prec), "rec": float(seq_rec), "f1": float(seq_f1), "f2": float(seq_f2),
                "posrate": float(seq_posrate), "specificity": float(seq_spec), "tp": float(tp), "fp": float(fp), "fn": float(fn), "tn": float(tn),
            }
            val_alarm_m = evaluate_alarm_metrics(val_ds, val_probs, val_labels, thr, on_count=int(cfg.alarm_on_count))

        metrics_for_monitor = {
            "val_loss": float(val_out["loss"]),
            "val_accuracy": float(val_out["accuracy"]),
            "val_alarm_acc": float(val_alarm_m.get("alarm_accuracy", 0.0)),
            "val_alarm_prec": float(val_alarm_m.get("alarm_precision", 0.0)),
            "val_alarm_rec": float(val_alarm_m.get("alarm_recall", 0.0)),
            "val_alarm_f2": float(val_alarm_m.get("alarm_f2", 0.0)),
        }
        if scheduler is not None:
            scheduler.step(float(val_out["loss"]))
        current_main_value = metrics_for_monitor[monitor_metric]

        bar = keras_bar(total_steps, total_steps)
        step_ms = 1000.0 * (time.time() - t0) / max(total_steps, 1)

        print(f"Epoch {ep}/{int(cfg.epochs)}")
        print(f"{total_steps}/{total_steps} [{bar}] - ETA: 0s - loss: {train_loss:.4f} - accuracy: {train_acc:.4f}")

        improved = is_improved(current_main_value, best_main_value, monitor_mode, min_delta)
        if improved:
            prev_text = "inf" if best_main_value is None and monitor_mode == "min" else "-inf" if best_main_value is None else format_metric(best_main_value)
            print(
                f"Epoch {ep}: {monitor_metric} improved from {prev_text} to {format_metric(current_main_value)}, "
                f"saving model to {cfg.save_path}"
            )

            best_main_value = float(current_main_value)
            best_main_epoch = ep
            best_main_thr = float(thr)
            no_improve = 0
            best_main_metrics = {
                "train_loss": float(train_loss),
                "train_accuracy": float(train_acc),
                "val_loss": float(val_out["loss"]),
                "val_accuracy": float(val_out["accuracy"]),
                "best_thr": float(thr),
                "val_seq": val_seq_m,
                "val_alarm": val_alarm_m,
            }

            torch.save(
                {
                    "epoch": ep,
                    "model": model.state_dict(),
                    "cfg": cfg_to_dict(cfg),
                    "monitor_metric": monitor_metric,
                    "monitor_mode": monitor_mode,
                    "monitor_value": float(current_main_value),
                    "best_thr": float(thr),
                    "val_loss": float(val_out["loss"]),
                    "val_accuracy": float(val_out["accuracy"]),
                    "val_seq": val_seq_m,
                    "val_alarm": val_alarm_m,
                },
                cfg.save_path,
            )
        else:
            no_improve += 1
            prev_text = format_metric(best_main_value)
            print(f"Epoch {ep}: {monitor_metric} did not improve from {prev_text}")

        if float(val_alarm_m["alarm_f2"]) > best_alarm_f2 + 1e-9:
            best_alarm_f2 = float(val_alarm_m["alarm_f2"])
            best_alarm_epoch = ep
            best_alarm_metrics = {
                "val_loss": float(val_out["loss"]),
                "val_accuracy": float(val_out["accuracy"]),
                "best_thr": float(thr),
                "val_seq": val_seq_m,
                "val_alarm": val_alarm_m,
            }
            torch.save(
                {
                    "epoch": ep,
                    "model": model.state_dict(),
                    "cfg": cfg_to_dict(cfg),
                    "monitor_metric": "val_alarm_f2",
                    "monitor_mode": "max",
                    "monitor_value": float(val_alarm_m["alarm_f2"]),
                    "best_thr": float(thr),
                    "val_loss": float(val_out["loss"]),
                    "val_accuracy": float(val_out["accuracy"]),
                    "val_seq": val_seq_m,
                    "val_alarm": val_alarm_m,
                },
                best_alarm_path,
            )

        epoch_sec = time.time() - t0
        print(
            f"{total_steps}/{total_steps} [==============================] - {int(round(epoch_sec))}s {step_ms:.0f}ms/step "
            f"- loss: {train_loss:.4f} - accuracy: {train_acc:.4f} - val_loss: {val_out['loss']:.4f} - val_accuracy: {val_out['accuracy']:.4f}"
        )
        print(
            f"Epoch {ep:03d}/{int(cfg.epochs):03d} - loss: {train_loss:.4f} - accuracy: {train_acc:.4f} "
            f"- val_loss: {val_out['loss']:.4f} - val_accuracy: {val_out['accuracy']:.4f}"
        )
        lr_now = optimizer.param_groups[0]["lr"]
        gap_loss = float(val_out['loss']) - float(train_loss)
        gap_acc = float(train_acc) - float(val_out['accuracy'])
        print(
            f"           val_seq_recall_fall: {val_seq_m['rec']:.4f} - val_alarm_acc: {val_alarm_m['alarm_accuracy']:.4f} "
            f"- val_alarm_recall: {val_alarm_m['alarm_recall']:.4f} - val_alarm_prec: {val_alarm_m['alarm_precision']:.4f} "
            f"- val_alarm_f2: {val_alarm_m['alarm_f2']:.4f} - thr: {thr:.2f} - lr: {lr_now:.2e}"
        )
        print(f"           generalization_gap: loss={gap_loss:+.4f} acc={gap_acc:+.4f}")

        if no_improve >= patience:
            print(
                f"[INFO] Early stopping at epoch {ep} | best_{monitor_metric}={format_metric(best_main_value)} "
                f"| best_thr={best_main_thr:.2f}"
            )
            break

    if not os.path.exists(cfg.save_path):
        raise FileNotFoundError(f"Best checkpoint was not saved: {cfg.save_path}")

    best_ckpt = torch.load(cfg.save_path, map_location=device)
    model.load_state_dict(best_ckpt["model"])
    model.eval()

    test_out = evaluate_epoch(model, test_loader, device, eval_criterion, label_smoothing=0.0, acc_thr=0.5)
    test_thr = float(best_ckpt.get("best_thr", best_main_thr))
    tp, fp, fn, tn = confusion_from_probs(test_out["probs"], test_out["labels"], test_thr)
    test_seq_acc, test_seq_prec, test_seq_rec, test_seq_f1, test_seq_f2, test_seq_posrate, test_seq_spec = metrics_from_cm(
        tp, fp, fn, tn, beta=float(cfg.thr_beta)
    )
    test_alarm = evaluate_alarm_metrics(test_ds, test_out["probs"], test_out["labels"], test_thr, on_count=int(cfg.alarm_on_count))

    print("\n[TEST RESULT]")
    print(
        f"loss: {test_out['loss']:.4f} - accuracy: {test_out['accuracy']:.4f} - alarm_accuracy: {test_alarm['alarm_accuracy']:.4f} "
        f"- alarm_recall: {test_alarm['alarm_recall']:.4f} - alarm_prec: {test_alarm['alarm_precision']:.4f} "
        f"- alarm_f2: {test_alarm['alarm_f2']:.4f} - thr: {test_thr:.2f}"
    )
    print(
        f"sequence@thr confusion: TP={int(tp)} FP={int(fp)} FN={int(fn)} TN={int(tn)} | "
        f"seq_acc={test_seq_acc:.4f} seq_rec={test_seq_rec:.4f} seq_prec={test_seq_prec:.4f} seq_f2={test_seq_f2:.4f}"
    )
    print(
        f"alarm confusion: TP={int(test_alarm['tp'])} FP={int(test_alarm['fp'])} FN={int(test_alarm['fn'])} TN={int(test_alarm['tn'])}"
    )

    report = {
        "cfg": cfg_to_dict(cfg),
        "device": device,
        "monitor_metric": monitor_metric,
        "monitor_mode": monitor_mode,
        "best_main_epoch": int(best_main_epoch),
        "best_main_value": None if best_main_value is None else float(best_main_value),
        "best_main_thr": float(best_main_thr),
        "best_alarm_epoch": int(best_alarm_epoch),
        "best_alarm_f2": None if best_alarm_f2 == -float("inf") else float(best_alarm_f2),
        "best_main_metrics": best_main_metrics,
        "best_alarm_metrics": best_alarm_metrics,
        "test": {
            "loss": float(test_out["loss"]),
            "accuracy": float(test_out["accuracy"]),
            "thr": float(test_thr),
            "seq": {
                "acc": float(test_seq_acc),
                "prec": float(test_seq_prec),
                "rec": float(test_seq_rec),
                "f1": float(test_seq_f1),
                "f2": float(test_seq_f2),
                "posrate": float(test_seq_posrate),
                "specificity": float(test_seq_spec),
                "tp": float(tp),
                "fp": float(fp),
                "fn": float(fn),
                "tn": float(tn),
            },
            "alarm": test_alarm,
        },
        "paths": {
            "best_main": cfg.save_path,
            "best_alarm_f2": best_alarm_path,
            "report": cfg.report_path,
        },
    }

    os.makedirs(os.path.dirname(cfg.report_path) or ".", exist_ok=True)
    with open(cfg.report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[DONE] best saved: {cfg.save_path}")
    print(f"[DONE] best alarm_f2 saved: {best_alarm_path}")
    print(f"[DONE] final report: {cfg.report_path}")


if __name__ == "__main__":
    main()
