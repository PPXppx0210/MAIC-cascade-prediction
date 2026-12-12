from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time

from utils.student import LABELS

DEFAULT_TEACHER_MODEL = "/mnt/sda/ppx/huggingface/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796"
DEFAULT_STUDENT_MODEL = "/mnt/sda/ppx/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987"
PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
PACKAGE_ROOT = os.path.abspath(os.path.join(PACKAGE_DIR, '..'))
DEFAULT_DATA_INPUT = os.path.join(PACKAGE_DIR, 'toutiao_json_full.jsonl')
DEFAULT_CHECKPOINT_ROOT = os.path.join(PACKAGE_ROOT, 'checkpoints')


# One-shot DKD student distillation
def parse_args():
    parser = argparse.ArgumentParser(description="Train the distilled interest classifier with LoRA teacher one-shot DKD.")
    parser.add_argument("--root", type=str, default=os.path.abspath(os.path.dirname(__file__)))
    parser.add_argument("--output-dir", type=str, default=os.path.abspath(os.path.dirname(__file__)))
    parser.add_argument("--checkpoint-root", type=str, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--teacher-lora-dir", type=str, default="teacher_qwen7b_lora_cls/best")
    parser.add_argument("--teacher-classifier-head", type=str, default=None)
    parser.add_argument("--teacher-max-length", type=int, default=128)
    parser.add_argument("--teacher-torch-dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--teacher-device", type=str, default=None)
    parser.add_argument("--teacher-batch-size", type=int, default=32)
    parser.add_argument("--student-model", type=str, default=DEFAULT_STUDENT_MODEL)
    parser.add_argument("--student-device", type=str, default=None)
    parser.add_argument("--data-input", type=str, default=DEFAULT_DATA_INPUT)
    parser.add_argument("--train-full", type=str, default="train.jsonl")
    parser.add_argument("--val", type=str, default="val.jsonl")
    parser.add_argument("--test", type=str, default="test.jsonl")
    parser.add_argument("--use-existing-split", action="store_true")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--save-dir", type=str, default="student_qwen05b_distill_lora_teacher_oneshot_dkd")
    parser.add_argument("--test-metrics-output", type=str, default=None)
    parser.add_argument("--num-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--infer-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lambda-kd", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--kd-weight-mode", type=str, default="teacher_correct_floor", choices=["none", "teacher_gold_prob", "teacher_gold_prob_norm", "teacher_gold_prob_floor", "teacher_correct", "teacher_correct_floor"])
    parser.add_argument("--kd-weight-floor", type=float, default=0.2)
    parser.add_argument("--kd-weight-clip-min", type=float, default=0.25)
    parser.add_argument("--kd-weight-clip-max", type=float, default=2.0)
    parser.add_argument("--monitor-metric", type=str, default="val_acc", choices=["val_ce_loss", "val_acc"])
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--adamw-foreach", action="store_true")
    parser.add_argument("--dkd-alpha", type=float, default=1.0)
    parser.add_argument("--dkd-beta", type=float, default=2.0)
    parser.add_argument("--inner-patience", type=int, default=5)
    parser.add_argument("--inner-min-delta", type=float, default=1e-4)
    parser.add_argument("--inner-min-epochs", type=int, default=1)
    parser.add_argument("--oneshot-budget", type=int, default=60000)
    parser.add_argument("--oneshot-candidate-size", type=int, default=120000)
    parser.add_argument("--oneshot-min-per-class", type=int, default=100)
    parser.add_argument("--oneshot-highconf-ratio", type=float, default=0.4)
    parser.add_argument("--oneshot-boundary-ratio", type=float, default=0.4)
    parser.add_argument("--oneshot-balanced-ratio", type=float, default=0.2)
    parser.add_argument("--oneshot-student-error-ratio", type=float, default=0.0)
    parser.add_argument("--oneshot-selection-strategy", type=str, default="legacy", choices=["legacy", "active"])
    parser.add_argument("--oneshot-uncertainty-ratio", type=float, default=0.2)
    parser.add_argument("--oneshot-disagreement-ratio", type=float, default=0.25)
    parser.add_argument("--oneshot-teacher-wrong-ratio", type=float, default=0.1)
    parser.add_argument("--oneshot-use-student-scorer", action="store_true")
    parser.add_argument("--oneshot-student-ckpt", type=str, default=None)
    return parser.parse_args()


# Random seed control
def set_random_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def resolve_input_path(path, root):
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(root, path))


def resolve_output_path(path, output_dir):
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(output_dir, path))


def count_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def validate_existing_split(train_file, val_file, test_file):
    missing = [path for path in (train_file, val_file, test_file) if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError("split file not found: " + ", ".join(missing))
    counts = [count_jsonl(path) for path in (train_file, val_file, test_file)]
    if any(count == 0 for count in counts):
        raise RuntimeError(f"split files must be non-empty: train={counts[0]}, val={counts[1]}, test={counts[2]}")


def format_duration(seconds):
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


# LoRA teacher scoring
def build_teacher_scorer(args):
    from utils.teacher_classifier import TeacherClassifierScorer
    if not args.teacher_lora_dir:
        raise ValueError("--teacher-lora-dir is required")
    return TeacherClassifierScorer(model_path=args.teacher_model, lora_adapter_path=args.teacher_lora_dir, classifier_head_path=args.teacher_classifier_head, device=args.teacher_device, max_length=args.teacher_max_length, torch_dtype=args.teacher_torch_dtype)


# Student DKD training
def run_student_training(args, train_file, val_file, save_dir):
    from utils import b4
    return b4.retrain_round(model_path=args.student_model, train_file=train_file, val_file=val_file, save_dir=save_dir, init_checkpoint=None, num_epochs=args.num_epochs, batch_size=args.batch_size, lr=args.learning_rate, warmup_ratio=args.warmup_ratio, lambda_kd=args.lambda_kd, temperature=args.temperature, distill_loss_type="dkd", freeze_backbone=args.freeze_backbone, student_device=args.student_device, abkd_alpha_min=0.0, abkd_alpha_max=1.0, abkd_beta_min=0.0, abkd_beta_max=1.0, inner_patience=args.inner_patience, inner_min_delta=args.inner_min_delta, inner_min_epochs=args.inner_min_epochs, adamw_foreach=args.adamw_foreach, kd_weight_mode=args.kd_weight_mode, kd_weight_floor=args.kd_weight_floor, kd_weight_clip_min=args.kd_weight_clip_min, kd_weight_clip_max=args.kd_weight_clip_max, dkd_alpha=args.dkd_alpha, dkd_beta=args.dkd_beta, monitor_metric=args.monitor_metric)


def sync_global_best_checkpoint(current_best_dir, global_best_dir):
    if not os.path.isdir(current_best_dir):
        raise FileNotFoundError(current_best_dir)
    if os.path.isdir(global_best_dir):
        shutil.rmtree(global_best_dir)
    shutil.move(current_best_dir, global_best_dir)


def remove_checkpoint_dir(path):
    if os.path.isdir(path):
        shutil.rmtree(path)


def main():
    from utils import b4, data_io, oneshot_distill
    args = parse_args()
    set_random_seed(args.seed)
    started = time.time()
    args.root = os.path.abspath(args.root)
    output_dir = os.path.abspath(args.output_dir)
    checkpoint_root = os.path.abspath(os.path.expanduser(args.checkpoint_root))
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_root, exist_ok=True)
    args.teacher_lora_dir = resolve_output_path(args.teacher_lora_dir, checkpoint_root)
    if args.teacher_classifier_head:
        args.teacher_classifier_head = resolve_output_path(args.teacher_classifier_head, output_dir)
    if args.oneshot_student_ckpt:
        args.oneshot_student_ckpt = resolve_output_path(args.oneshot_student_ckpt, checkpoint_root)
    data_input = resolve_input_path(args.data_input, args.root)
    train_full = resolve_output_path(args.train_full, output_dir)
    val_file = resolve_output_path(args.val, output_dir)
    test_file = resolve_output_path(args.test, output_dir)
    save_dir = resolve_output_path(args.save_dir, checkpoint_root)
    oneshot_dir = os.path.join(save_dir, "one_shot")
    oneshot_scored = os.path.join(oneshot_dir, "candidate_scored.jsonl")
    oneshot_train = os.path.join(oneshot_dir, "one_shot_distill_set.jsonl")
    oneshot_stats = os.path.join(oneshot_dir, "selection_stats.json")
    global_best_dir = os.path.join(save_dir, "global_best")
    global_best_ckpt = os.path.join(global_best_dir, "student_model.pt")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(oneshot_dir, exist_ok=True)
    with open(os.path.join(save_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    if args.use_existing_split:
        validate_existing_split(train_full, val_file, test_file)
    else:
        # Fixed 8:1:1 split
        split_seed = args.split_seed if args.split_seed is not None else args.seed
        set_random_seed(split_seed)
        data_io.split_train_val_test(data_input, train_full, val_file, test_file, LABELS, args.val_ratio, args.test_ratio)
        set_random_seed(args.seed)
    teacher_scorer = build_teacher_scorer(args)
    # One-shot distillation subset selection
    oneshot_file, stats = oneshot_distill.build_oneshot_distill_set(train_file=train_full, output_file=oneshot_train, scored_output_file=oneshot_scored, stats_output_file=oneshot_stats, teacher_scorer=teacher_scorer, labels=LABELS, student_base_path=args.student_model, student_ckpt=args.oneshot_student_ckpt, student_device=args.student_device, teacher_temperature=args.temperature, teacher_batch_size=args.teacher_batch_size, student_batch_size=args.infer_batch_size, budget=args.oneshot_budget, candidate_size=args.oneshot_candidate_size, min_per_class=args.oneshot_min_per_class, highconf_ratio=args.oneshot_highconf_ratio, boundary_ratio=args.oneshot_boundary_ratio, student_error_ratio=args.oneshot_student_error_ratio, balanced_ratio=args.oneshot_balanced_ratio, seed=args.seed, selection_strategy=args.oneshot_selection_strategy, uncertainty_ratio=args.oneshot_uncertainty_ratio, disagreement_ratio=args.oneshot_disagreement_ratio, teacher_wrong_ratio=args.oneshot_teacher_wrong_ratio, use_student_scorer=args.oneshot_use_student_scorer)
    best_dir = os.path.join(save_dir, "best")
    remove_checkpoint_dir(best_dir)
    # Distilled interest classifier training
    best_val_loss, best_val_acc = run_student_training(args, oneshot_file, val_file, save_dir)
    sync_global_best_checkpoint(best_dir, global_best_dir)
    metrics_path = resolve_output_path(args.test_metrics_output, output_dir) if args.test_metrics_output else os.path.join(save_dir, "test_metrics.json")
    # Interest classifier evaluation
    metrics = b4.evaluate_checkpoint(args.student_model, global_best_ckpt, test_file, args.batch_size, args.student_device, save_metrics_path=None)
    metrics.update({"train_runtime_seconds": time.time() - started, "train_runtime_hms": format_duration(time.time() - started), "teacher_type": "classifier_lora", "teacher_lora_dir": args.teacher_lora_dir, "best_val_ce_loss": best_val_loss, "best_val_acc": best_val_acc, "distill_loss_type": "dkd", "kd_weight_mode": args.kd_weight_mode, "monitor_metric": args.monitor_metric, "oneshot_budget": args.oneshot_budget, "oneshot_candidate_size": args.oneshot_candidate_size, "oneshot_selected": stats.get("total_selected"), "oneshot_source_counts": stats.get("source_counts"), "batch_size": args.batch_size})
    os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("Final test:", metrics, flush=True)


if __name__ == "__main__":
    main()
