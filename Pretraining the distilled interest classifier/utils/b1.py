import os
import json
import torch
import numpy as np
from typing import List, Dict
from tqdm import tqdm
from transformers import AutoTokenizer
from .selection import compute_difficulty_score
from .diagnostics import report_model_device
from .student import QwenStudentClassifier, NUM_LABELS
LABELS = ['story', 'culture', 'entertainment', 'sports', 'finance', 'house', 'car', 'education', 'technology', 'military', 'travel', 'world', 'stock', 'agriculture', 'game']
LABEL2ID = {x: i for (i, x) in enumerate(LABELS)}

def load_state_dict_safely(path: str):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')

class PoolInfer:

    def __init__(self, student_base_path: str, student_ckpt: str, device: str=None, max_length: int=128):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.student_base_path = student_base_path
        self.student_ckpt = student_ckpt
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(student_base_path, trust_remote_code=True, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = QwenStudentClassifier(student_base_path, num_labels=NUM_LABELS)
        if student_ckpt and os.path.exists(student_ckpt):
            state = load_state_dict_safely(student_ckpt)
            self.model.load_state_dict(state, strict=True)
        try:
            self.model.to(self.device)
        except Exception:
            self.model.to('cpu')
        self.model.eval()
        try:
            report_model_device(self.model, name='student_model')
        except Exception:
            pass

    @torch.no_grad()
    def infer(self, data: List[Dict], batch_size: int=16, return_probs: bool=False):
        results = []
        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]
            texts = [x['text'] for x in batch]
            enc = self.tokenizer(texts, truncation=True, padding=True, max_length=self.max_length, return_tensors='pt')
            input_ids = enc['input_ids'].to(next(self.model.parameters()).device)
            attention_mask = enc['attention_mask'].to(next(self.model.parameters()).device)
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            for (idx, item) in enumerate(batch):
                top1 = probs[idx].max()
                top1_idx = int(probs[idx].argmax())
                sorted_idx = np.argsort(-probs[idx])
                top2_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else top1_idx
                top2 = float(probs[idx][top2_idx])
                prob_gap = float(probs[idx][top1_idx] - probs[idx][top2_idx])
                is_error = int(top1_idx != LABEL2ID.get(item.get('label_name')))
                res = {'id': item.get('id'), 'text': item.get('text'), 'label': item.get('label'), 'label_name': item.get('label_name'), 'student_pred_label': LABELS[top1_idx], 'top1_prob': float(top1), 'top2_prob': float(top2), 'top2_pred_label': LABELS[top2_idx], 'prob_gap': prob_gap, 'is_error': is_error}
                if return_probs:
                    label_probs = {LABELS[j]: float(probs[idx][j]) for j in range(len(LABELS))}
                    entropy = -float(np.sum(probs[idx] * np.log(np.clip(probs[idx], 1e-12, 1.0))))
                    max_entropy = float(np.log(max(2, len(LABELS))))
                    res['student_probs'] = label_probs
                    res['student_entropy'] = entropy / max_entropy
                    res['student_gold_prob'] = float(probs[idx][LABEL2ID.get(item.get('label_name'), top1_idx)])
                res['difficulty_score'] = compute_difficulty_score(res)
                results.append(res)
        return results

def build_unselected_pool(train_full_file: str, current_distill_file: str):
    train_full = []
    if os.path.exists(train_full_file):
        with open(train_full_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    train_full.append(json.loads(line))
    distill_set = []
    if os.path.exists(current_distill_file):
        with open(current_distill_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    distill_set.append(json.loads(line))
    distill_keys = set((x['id'] for x in distill_set if 'id' in x))
    pool = [x for x in train_full if x.get('id') not in distill_keys and x.get('label_name') in LABEL2ID]
    return pool

def infer_pool_and_save(student_base_path: str, student_ckpt: str, train_full_file: str, current_distill_file: str, output_pool_scored: str, device: str=None, batch_size: int=16):
    pool = build_unselected_pool(train_full_file, current_distill_file)
    inferer = PoolInfer(student_base_path, student_ckpt, device=device)
    scored = inferer.infer(pool, batch_size=batch_size)
    with open(output_pool_scored, 'w', encoding='utf-8') as f:
        for item in scored:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    return scored
