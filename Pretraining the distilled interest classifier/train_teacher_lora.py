from __future__ import annotations
import argparse
import os
import sys
import time
import traceback
DEFAULT_TEACHER_MODEL = '/mnt/sda/ppx/huggingface/hub/models--Qwen--Qwen2.5-7B/snapshots/d149729398750b98c0af14eb82c78cfe92750796'
PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
PACKAGE_ROOT = os.path.abspath(os.path.join(PACKAGE_DIR, '..'))
DEFAULT_CHECKPOINT_ROOT = os.environ.get('TOPICGPT_CHECKPOINT_ROOT', os.path.join(PACKAGE_ROOT, 'checkpoints'))

# LoRA teacher classifier
def parse_args():
    src_dir = os.path.abspath(os.path.dirname(__file__))
    parser = argparse.ArgumentParser(description='Train a Qwen2.5-7B LoRA classification teacher.')
    parser.add_argument('--teacher-model', type=str, default=DEFAULT_TEACHER_MODEL)
    parser.add_argument('--train-file', type=str, default=os.path.join(src_dir, 'train.jsonl'))
    parser.add_argument('--val-file', type=str, default=os.path.join(src_dir, 'val.jsonl'))
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--checkpoint-root', type=str, default=DEFAULT_CHECKPOINT_ROOT, help='root directory for large model checkpoints')
    parser.add_argument('--teacher-device', type=str, default='cuda:0')
    parser.add_argument('--num-epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=0.0002)
    parser.add_argument('--warmup-ratio', type=float, default=0.03)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--padding-side', type=str, default='right', choices=['left', 'right'])
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lora-alpha', type=int, default=32)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument('--lora-target-modules', type=str, default='q_proj,k_proj,v_proj,o_proj', help='comma-separated module names for LoRA injection')
    parser.add_argument('--torch-dtype', type=str, default='auto', choices=['auto', 'bfloat16', 'float16', 'float32'])
    parser.add_argument('--disable-gradient-checkpointing', action='store_true')
    parser.add_argument('--patience', type=int, default=2)
    parser.add_argument('--min-delta', type=float, default=0.0001)
    parser.add_argument('--adamw-foreach', action='store_true')
    parser.add_argument('--log-every-steps', type=int, default=200, help='print training and validation progress every N optimizer/batch steps; set 0 to disable')
    return parser.parse_args()

def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    (hours, rem) = divmod(total, 3600)
    (minutes, secs) = divmod(rem, 60)
    return f'{hours:02d}:{minutes:02d}:{secs:02d}'

def main():
    args = parse_args()
    from utils.teacher_classifier import train_teacher_lora
    # LoRA teacher training
    checkpoint_root = os.path.abspath(os.path.expanduser(args.checkpoint_root))
    os.makedirs(checkpoint_root, exist_ok=True)
    if args.output_dir is None:
        args.output_dir = os.path.join(checkpoint_root, 'teacher_qwen7b_lora_cls')
    elif not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(checkpoint_root, args.output_dir)
    else:
        args.output_dir = os.path.abspath(args.output_dir)
    print(f'checkpoint_root: {checkpoint_root}', flush=True)
    print(f'output_dir: {args.output_dir}', flush=True)
    metrics = train_teacher_lora(model_path=args.teacher_model, train_file=args.train_file, val_file=args.val_file, output_dir=args.output_dir, teacher_device=args.teacher_device, num_epochs=args.num_epochs, batch_size=args.batch_size, gradient_accumulation_steps=args.gradient_accumulation_steps, lr=args.learning_rate, warmup_ratio=args.warmup_ratio, max_length=args.max_length, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, lora_target_modules=args.lora_target_modules, torch_dtype=args.torch_dtype, gradient_checkpointing=not args.disable_gradient_checkpointing, patience=args.patience, min_delta=args.min_delta, adamw_foreach=args.adamw_foreach, log_every_steps=args.log_every_steps, seed=args.seed, padding_side=args.padding_side)
    print('Teacher LoRA train:', metrics, flush=True)
if __name__ == '__main__':
    entry_start = time.time()
    exit_code = 0
    try:
        main()
    except SystemExit as exc:
        exit_code = exc.code if isinstance(exc.code, int) else 1
    except BaseException:
        exit_code = 1
        traceback.print_exc()
    finally:
        elapsed = time.time() - entry_start
        print(f'Process total_runtime_seconds: {elapsed:.1f}', flush=True)
        print(f'Process total_runtime_hms: {format_duration(elapsed)}', flush=True)
    sys.exit(exit_code)
