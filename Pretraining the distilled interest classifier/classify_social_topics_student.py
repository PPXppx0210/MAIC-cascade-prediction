from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
import traceback
from typing import Dict, Iterable, List
import torch
from tqdm import tqdm
from transformers import AutoTokenizer
from utils.student import CODE_TO_LABEL, LABELS, NUM_LABELS, QwenStudentClassifier
DEFAULT_STUDENT_MODEL = '/mnt/sda/ppx/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987'
PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
PACKAGE_ROOT = os.path.abspath(os.path.join(PACKAGE_DIR, '..'))
DEFAULT_CHECKPOINT_ROOT = os.environ.get('TOPICGPT_CHECKPOINT_ROOT', os.path.join(PACKAGE_ROOT, 'checkpoints'))
DEFAULT_DATA_ROOT = PACKAGE_ROOT
DEFAULT_CHECKPOINT = 'student_qwen05b_distill_lora_teacher_oneshot_dkd/global_best/student_model.pt'
LABEL_TO_CODE = {label: code for (code, label) in CODE_TO_LABEL.items()}

# Distilled interest classifier inference
def parse_args():
    parser = argparse.ArgumentParser(description='Classify social short texts with a trained distilled student topic classifier and write compact JSONL outputs for IHD-style downstream graph construction.')
    parser.add_argument('--student-model', type=str, default=DEFAULT_STUDENT_MODEL)
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--checkpoint-root', type=str, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument('--student-device', type=str, default='cuda:1')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--topic-id-scheme', type=str, default='index', choices=['index', 'toutiao_code'], help='index writes model-internal contiguous ids 0..14; toutiao_code writes the original Toutiao category code such as 100/101/...')
    parser.add_argument('--twitter-input', type=str, default=os.path.join(DEFAULT_DATA_ROOT, 'result_twitter.jsonl'))
    parser.add_argument('--weibo-input', type=str, default=os.path.join(DEFAULT_DATA_ROOT, 'result_weibo.jsonl'))
    parser.add_argument('--twitter-output', type=str, default=os.path.join(DEFAULT_DATA_ROOT, 'result_twitter_student_topic_qwen05b_oneshot_dkd.jsonl'))
    parser.add_argument('--weibo-output', type=str, default=os.path.join(DEFAULT_DATA_ROOT, 'result_weibo_student_topic_qwen05b_oneshot_dkd.jsonl'))
    return parser.parse_args()

def format_duration(seconds: float) -> str:
    total = int(round(seconds))
    (hours, rem) = divmod(total, 3600)
    (minutes, secs) = divmod(rem, 60)
    return f'{hours:02d}:{minutes:02d}:{secs:02d}'

def resolve_checkpoint(path: str, checkpoint_root: str) -> str:
    if os.path.isabs(path):
        return os.path.abspath(path)
    return os.path.abspath(os.path.join(os.path.expanduser(checkpoint_root), path))

def load_state_dict_safely(path: str):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')

def iter_jsonl(path: str) -> Iterable[Dict]:
    with open(path, 'r', encoding='utf-8') as f:
        for (line_no, line) in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'invalid JSON at {path}:{line_no}') from exc

def topic_id(label_idx: int, scheme: str):
    if scheme == 'toutiao_code':
        return int(LABEL_TO_CODE[LABELS[label_idx]])
    return int(label_idx)

def build_output_row(item: Dict, probs: torch.Tensor, scheme: str) -> Dict:
    (sorted_probs, sorted_idx) = torch.sort(probs, descending=True)
    top1_idx = int(sorted_idx[0].item())
    top2_idx = int(sorted_idx[1].item()) if sorted_idx.numel() > 1 else top1_idx
    top1_prob = float(sorted_probs[0].item())
    top2_prob = float(sorted_probs[1].item()) if sorted_probs.numel() > 1 else top1_prob
    entropy = -float(torch.sum(probs * torch.log(probs.clamp_min(1e-12))).item())
    entropy_norm = entropy / math.log(NUM_LABELS)
    return {'id': item.get('id'), 'ts': item.get('ts'), 'text': item.get('text'), 'label': item.get('label'), 'student_topic': LABELS[top1_idx], 'student_topic_id': topic_id(top1_idx, scheme), 'student_top1_prob': top1_prob, 'student_top2_topic': LABELS[top2_idx], 'student_top2_topic_id': topic_id(top2_idx, scheme), 'student_top2_prob': top2_prob, 'student_margin': top1_prob - top2_prob, 'student_entropy': entropy, 'student_entropy_norm': entropy_norm}

@torch.no_grad()
def classify_file(input_path: str, output_path: str, classifier, tokenizer, device: torch.device, batch_size: int, max_length: int, topic_id_scheme: str) -> Dict:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f'input file not found: {input_path}')
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    if hasattr(classifier, 'eval'):
        classifier.eval()
    total = 0
    start_time = time.time()
    batch: List[Dict] = []

    def flush_batch(out_f):
        nonlocal total, batch
        if not batch:
            return
        texts = [str(item.get('text') or '') for item in batch]
        enc = tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors='pt')
        input_ids = enc['input_ids'].to(device)
        attention_mask = enc['attention_mask'].to(device)
        probs = classifier.predict_probs(texts, input_ids=input_ids, attention_mask=attention_mask, labels=LABELS, batch_size=batch_size)
        for (item, row_probs) in zip(batch, probs):
            out_f.write(json.dumps(build_output_row(item, row_probs, topic_id_scheme), ensure_ascii=False) + '\n')
            total += 1
        batch = []
    with open(output_path, 'w', encoding='utf-8') as out_f:
        for item in tqdm(iter_jsonl(input_path), desc=f'classify {os.path.basename(input_path)}'):
            batch.append(item)
            if len(batch) >= batch_size:
                flush_batch(out_f)
        flush_batch(out_f)
    runtime = time.time() - start_time
    return {'input': input_path, 'output': output_path, 'count': total, 'runtime_seconds': runtime, 'runtime_hms': format_duration(runtime)}

class StudentTopicClassifier:

    def __init__(self, model: QwenStudentClassifier):
        self.model = model

    def eval(self):
        self.model.eval()

    @torch.no_grad()
    def predict_probs(self, texts, input_ids, attention_mask, labels, batch_size):
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return torch.softmax(logits, dim=-1).detach().cpu()

# Student checkpoint loading
def load_student_classifier(args):
    checkpoint_path = resolve_checkpoint(args.checkpoint, args.checkpoint_root)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'checkpoint not found: {checkpoint_path}')
    tokenizer = AutoTokenizer.from_pretrained(args.student_model, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device(args.student_device if args.student_device else 'cuda' if torch.cuda.is_available() else 'cpu')
    model = QwenStudentClassifier(args.student_model, num_labels=NUM_LABELS, use_lora=False)
    state = load_state_dict_safely(checkpoint_path)
    model.load_state_dict(state, strict=True)
    model.to(device)
    return (StudentTopicClassifier(model), tokenizer, device, checkpoint_path)

def main():
    args = parse_args()
    # Cascade post interest assignment
    (classifier, tokenizer, device, checkpoint_path) = load_student_classifier(args)
    print('student_model:', args.student_model, flush=True)
    print('checkpoint:', checkpoint_path, flush=True)
    print('device:', device, flush=True)
    print('topic_id_scheme:', args.topic_id_scheme, flush=True)
    summaries = []
    summaries.append(classify_file(input_path=args.twitter_input, output_path=args.twitter_output, classifier=classifier, tokenizer=tokenizer, device=device, batch_size=args.batch_size, max_length=args.max_length, topic_id_scheme=args.topic_id_scheme))
    summaries.append(classify_file(input_path=args.weibo_input, output_path=args.weibo_output, classifier=classifier, tokenizer=tokenizer, device=device, batch_size=args.batch_size, max_length=args.max_length, topic_id_scheme=args.topic_id_scheme))
    print('classification_done:', json.dumps(summaries, ensure_ascii=False), flush=True)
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

