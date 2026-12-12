from __future__ import annotations
import argparse
import importlib.util
import os
import random
import sys
import time
import traceback
LABELS = ['story', 'culture', 'entertainment', 'sports', 'finance', 'house', 'car', 'education', 'technology', 'military', 'travel', 'world', 'stock', 'agriculture', 'game']

# Distilled interest classifier data split
def parse_args():
    src_dir = os.path.abspath(os.path.dirname(__file__))
    repo_root = os.path.abspath(os.path.join(src_dir, '..'))
    parser = argparse.ArgumentParser(description='Create a fixed stratified train/val/test split.')
    parser.add_argument('--root', type=str, default=repo_root, help='repository root for relative input paths')
    parser.add_argument('--data-input', type=str, default=os.path.join(src_dir, 'toutiao_json_full.jsonl'), help='source jsonl file with text and label_name fields')
    parser.add_argument('--output-dir', type=str, default=src_dir, help='directory for train.jsonl, val.jsonl, and test.jsonl')
    parser.add_argument('--train-full', type=str, default='train.jsonl')
    parser.add_argument('--val', type=str, default='val.jsonl')
    parser.add_argument('--test', type=str, default='test.jsonl')
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--test-ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42, help='fixed split seed')
    return parser.parse_args()

def resolve_input_path(path: str, root: str) -> str:
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(root, path))

def resolve_output_path(path: str, output_dir: str) -> str:
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(output_dir, path))

# Random seed control
def set_split_seed(seed: int):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass

def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    (hours, rem) = divmod(total, 3600)
    (minutes, secs) = divmod(rem, 60)
    return f'{hours:02d}:{minutes:02d}:{secs:02d}'

def main():
    args = parse_args()
    args.root = os.path.abspath(args.root)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    data_io_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'utils', 'data_io.py')
    spec = importlib.util.spec_from_file_location('topicgpt_data_io', data_io_path)
    data_io = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data_io)
    data_input = resolve_input_path(args.data_input, args.root)
    train_file = resolve_output_path(args.train_full, output_dir)
    val_file = resolve_output_path(args.val, output_dir)
    test_file = resolve_output_path(args.test, output_dir)
    print('Fixed split config:', flush=True)
    print('data_input:', data_input, flush=True)
    print('train:', train_file, flush=True)
    print('val:', val_file, flush=True)
    print('test:', test_file, flush=True)
    print('seed:', args.seed, flush=True)
    print('val_ratio:', args.val_ratio, flush=True)
    print('test_ratio:', args.test_ratio, flush=True)
    # Fixed 8:1:1 split
    set_split_seed(args.seed)
    data_io.split_train_val_test(input_file=data_input, train_file=train_file, val_file=val_file, test_file=test_file, labels=LABELS, val_ratio=args.val_ratio, test_ratio=args.test_ratio)
    print('Fixed split done.', flush=True)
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
