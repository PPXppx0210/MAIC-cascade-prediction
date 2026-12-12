import os
import json
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset
from typing import List, Dict, Optional
from transformers import AutoModel
LABELS = ['story', 'culture', 'entertainment', 'sports', 'finance', 'house', 'car', 'education', 'technology', 'military', 'travel', 'world', 'stock', 'agriculture', 'game']
NUM_LABELS = len(LABELS)
CODE_TO_LABEL = {'100': 'story', '101': 'culture', '102': 'entertainment', '103': 'sports', '104': 'finance', '106': 'house', '107': 'car', '108': 'education', '109': 'technology', '110': 'military', '112': 'travel', '113': 'world', '114': 'stock', '115': 'agriculture', '116': 'game'}

def pool_last_non_padding_hidden(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.to(device=last_hidden.device, dtype=torch.bool)
    positions = torch.arange(last_hidden.size(1), device=last_hidden.device).unsqueeze(0)
    positions = positions.expand(mask.size(0), -1)
    last_token_indices = positions.masked_fill(~mask, -1).argmax(dim=1).clamp_min(0)
    batch_indices = torch.arange(last_hidden.size(0), device=last_hidden.device)
    return last_hidden[batch_indices, last_token_indices]

def soft_dict_to_vector(sd: Dict, label_order: Optional[List[str]]=None):
    if label_order is None:
        label_order = LABELS
    vec = [0.0] * len(label_order)
    for (k, v) in sd.items():
        key = k
        if isinstance(k, int):
            key = str(k)
        if key in label_order:
            idx = label_order.index(key)
            vec[idx] = float(v)
            continue
        s = str(key)
        if s in CODE_TO_LABEL:
            lname = CODE_TO_LABEL[s]
            if lname in label_order:
                idx = label_order.index(lname)
                vec[idx] = float(v)
                continue
        try:
            ii = int(s)
            if 0 <= ii < len(label_order):
                vec[ii] = float(v)
                continue
        except Exception:
            pass
    return vec

class DistillDataset(Dataset):

    def __init__(self, path: str, tokenizer, max_length: int=128):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        if not os.path.exists(path):
            return
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                soft = item.get('soft_label')
                if isinstance(soft, dict):
                    item['soft_label'] = soft
                self.samples.append(item)
        LABEL2ID = {x: i for (i, x) in enumerate(LABELS)}
        cleaned = []
        for item in self.samples:
            raw_hard = item.get('hard_label', None)
            raw_label = item.get('label', None)
            raw_label_name = item.get('label_name', None)
            normalized = None
            if raw_hard is not None:
                try:
                    v = int(raw_hard)
                    if 0 <= v < len(LABELS):
                        normalized = v
                except Exception:
                    normalized = None
            if normalized is None and raw_label is not None:
                if isinstance(raw_label, str) and raw_label in LABEL2ID:
                    normalized = LABEL2ID[raw_label]
                else:
                    try:
                        v = int(raw_label)
                        if 0 <= v < len(LABELS):
                            normalized = v
                        else:
                            s = str(raw_label)
                            if s in CODE_TO_LABEL:
                                normalized = LABEL2ID[CODE_TO_LABEL[s]]
                    except Exception:
                        s = str(raw_label)
                        if s in CODE_TO_LABEL:
                            normalized = LABEL2ID[CODE_TO_LABEL[s]]
            if normalized is None and raw_label_name is not None:
                if isinstance(raw_label_name, str) and raw_label_name in LABEL2ID:
                    normalized = LABEL2ID[raw_label_name]
                else:
                    s = str(raw_label_name)
                    if s in CODE_TO_LABEL:
                        normalized = LABEL2ID[CODE_TO_LABEL[s]]
            if normalized is None:
                raise ValueError(f"Invalid label for sample id={item.get('id')}: hard_label={raw_hard}, label={raw_label}, label_name={raw_label_name}")
            item['hard_label'] = int(normalized)
            cleaned.append(item)
        self.samples = cleaned
        raw_scores = []
        for item in self.samples:
            if item.get('difficulty_score') is None:
                raw_scores.append(None)
            else:
                try:
                    raw_scores.append(float(item.get('difficulty_score')))
                except Exception:
                    raw_scores.append(None)
        observed_scores = [score for score in raw_scores if score is not None]
        if observed_scores:
            min_score = min(observed_scores)
            max_score = max(observed_scores)
            score_range = max_score - min_score
            for (item, score) in zip(self.samples, raw_scores):
                if score is None or score_range <= 0:
                    item['difficulty_score_norm'] = 0.5
                else:
                    item['difficulty_score_norm'] = (score - min_score) / score_range
        else:
            for item in self.samples:
                item['difficulty_score_norm'] = 0.5

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        text = item['text']
        hard_label = item.get('hard_label')
        return {'hard_label': int(hard_label) if hard_label is not None else -1, 'soft_label': item.get('soft_label'), 'difficulty_score': float(item.get('difficulty_score', 0.0)), 'difficulty_score_norm': float(item.get('difficulty_score_norm', 0.0)), 'kd_weight_override': item.get('kd_weight_override', None), 'text': text}

class Collator:

    def __init__(self, tokenizer, max_length: int=128):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[Dict]):
        texts = [x['text'] for x in batch]
        padded = self.tokenizer(texts, truncation=True, max_length=self.max_length, padding=True, return_tensors='pt')
        hard_labels = torch.tensor([x['hard_label'] for x in batch], dtype=torch.long)
        softs_raw = [x['soft_label'] for x in batch]
        vecs = []
        import numpy as _np
        for (i, s) in enumerate(softs_raw):
            if isinstance(s, dict):
                vec = soft_dict_to_vector(s)
            elif s is None:
                hl = int(batch[i].get('hard_label', -1))
                v = [0.0] * NUM_LABELS
                if 0 <= hl < NUM_LABELS:
                    v[hl] = 1.0
                vec = v
            elif isinstance(s, (_np.ndarray, list, tuple)):
                arr = _np.array(s, dtype='float32')
                if arr.ndim == 1 and arr.shape[0] == NUM_LABELS:
                    vec = arr.tolist()
                elif arr.size == NUM_LABELS:
                    vec = arr.reshape(NUM_LABELS).tolist()
                elif arr.size == 1:
                    hl = int(batch[i].get('hard_label', -1))
                    v = [0.0] * NUM_LABELS
                    if 0 <= hl < NUM_LABELS:
                        v[hl] = float(arr.item())
                    vec = v
                else:
                    vec = [0.0] * NUM_LABELS
            elif isinstance(s, (int, float)):
                hl = int(batch[i].get('hard_label', -1))
                v = [0.0] * NUM_LABELS
                if 0 <= hl < NUM_LABELS:
                    v[hl] = float(s)
                vec = v
            else:
                vec = [0.0] * NUM_LABELS
            vecs.append(vec)
        soft_labels = torch.tensor(vecs, dtype=torch.float32)
        difficulty_scores = torch.tensor([x.get('difficulty_score', 0.0) for x in batch], dtype=torch.float32)
        difficulty_scores_norm = torch.tensor([x.get('difficulty_score_norm', 0.0) for x in batch], dtype=torch.float32)
        kd_weight_overrides = []
        for x in batch:
            value = x.get('kd_weight_override', None)
            if value is None:
                kd_weight_overrides.append(1.0)
            else:
                try:
                    kd_weight_overrides.append(float(value))
                except Exception:
                    kd_weight_overrides.append(1.0)
        kd_weight_overrides = torch.tensor(kd_weight_overrides, dtype=torch.float32)
        return {'input_ids': padded['input_ids'], 'attention_mask': padded['attention_mask'], 'hard_labels': hard_labels, 'soft_labels': soft_labels, 'difficulty_scores': difficulty_scores, 'difficulty_scores_norm': difficulty_scores_norm, 'kd_weight_overrides': kd_weight_overrides, 'texts': [x['text'] for x in batch]}

def parse_lora_target_modules(value):
    if value is None:
        return ['q_proj', 'k_proj', 'v_proj', 'o_proj']
    if isinstance(value, str):
        return [x.strip() for x in value.split(',') if x.strip()]
    return list(value)

def temporary_patch_torch_distributed_tensor_for_peft():

    def noop():
        return None
    try:
        if not hasattr(torch, 'distributed') or hasattr(torch.distributed, 'tensor'):
            return noop
        try:
            import importlib
            module = importlib.import_module('torch.distributed.tensor')
            torch.distributed.tensor = module
            return noop
        except Exception:

            class _DummyDTensor:
                pass
            torch.distributed.tensor = types.SimpleNamespace(DTensor=_DummyDTensor)

            def restore():
                try:
                    if isinstance(getattr(torch.distributed, 'tensor', None), types.SimpleNamespace):
                        delattr(torch.distributed, 'tensor')
                except Exception:
                    pass
            return restore
    except Exception:
        return noop

def ensure_peft_available():
    try:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError("student LoRA training requires the 'peft' package. Install peft in the topicGPT environment before using --tuning-method lora.") from exc
    return (LoraConfig, PeftModel, TaskType, get_peft_model)

class QwenStudentClassifier(nn.Module):

    def __init__(self, model_path: str, num_labels: int, use_lora: bool=False, lora_r: int=16, lora_alpha: int=32, lora_dropout: float=0.05, lora_target_modules=None):
        super().__init__()
        self.use_lora = bool(use_lora)
        backbone = AutoModel.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        hidden_size = int(backbone.config.hidden_size)
        if self.use_lora:
            (LoraConfig, _, TaskType, get_peft_model) = ensure_peft_available()
            lora_config = LoraConfig(r=int(lora_r), lora_alpha=int(lora_alpha), target_modules=parse_lora_target_modules(lora_target_modules), lora_dropout=float(lora_dropout), bias='none', task_type=TaskType.FEATURE_EXTRACTION)
            restore_dtensor = temporary_patch_torch_distributed_tensor_for_peft()
            try:
                backbone = get_peft_model(backbone, lora_config)
            finally:
                restore_dtensor()
            try:
                backbone.print_trainable_parameters()
            except Exception:
                pass
        self.backbone = backbone
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        pooled = pool_last_non_padding_hidden(last_hidden, attention_mask)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits

def compute_ce_loss(student_logits, hard_labels):
    return F.cross_entropy(student_logits, hard_labels)

def compute_kl_distill_loss(student_logits, teacher_probs, temperature=1.0, reduction='mean'):
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = teacher_probs.float().clamp_min(1e-08)
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True).clamp_min(1e-08)
    loss = F.kl_div(student_log_probs, teacher_probs, reduction='none').sum(dim=-1) * temperature ** 2
    if reduction == 'none':
        return loss
    return loss.mean()

def compute_abkd_distill_loss(student_logits, teacher_probs, difficulty_scores, temperature=1.0, alpha_min=0.0, alpha_max=1.0, beta_min=0.0, beta_max=1.0, reduction='mean', eps=1e-08):
    logits_for_loss = student_logits.float()
    teacher_probs = teacher_probs.float().clamp_min(eps)
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    student_probs = F.softmax(logits_for_loss / temperature, dim=-1).clamp_min(eps)
    student_probs = student_probs / student_probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    difficulty_scores = difficulty_scores.to(device=student_logits.device, dtype=logits_for_loss.dtype)
    difficulty_scores = difficulty_scores.clamp(0.0, 1.0)
    alpha = alpha_max - difficulty_scores * (alpha_max - alpha_min)
    beta = beta_min + difficulty_scores * (beta_max - beta_min)
    alpha = alpha.to(device=student_logits.device, dtype=logits_for_loss.dtype)
    beta = beta.to(device=student_logits.device, dtype=logits_for_loss.dtype)
    p = teacher_probs.to(dtype=logits_for_loss.dtype)
    q = student_probs.to(dtype=logits_for_loss.dtype)
    alpha_u = alpha.unsqueeze(-1)
    beta_u = beta.unsqueeze(-1)
    ab_sum = (alpha + beta).clamp_min(eps)
    ab_sum_u = ab_sum.unsqueeze(-1)
    ab_terms = p.pow(alpha_u) * q.pow(beta_u) - alpha_u / ab_sum_u * p.pow(ab_sum_u) - beta_u / ab_sum_u * q.pow(ab_sum_u)
    ab_loss = -(ab_terms.sum(dim=-1) / (alpha * beta).clamp_min(eps))
    fkl = (p * (p.log() - q.log())).sum(dim=-1)
    rkl = (q * (q.log() - p.log())).sum(dim=-1)
    alpha_zero = alpha.abs() <= eps
    beta_zero = beta.abs() <= eps
    ab_loss = torch.where(alpha_zero & ~beta_zero, rkl, ab_loss)
    ab_loss = torch.where(beta_zero & ~alpha_zero, fkl, ab_loss)
    ab_loss = torch.where(alpha_zero & beta_zero, torch.zeros_like(ab_loss), ab_loss)
    ab_loss = ab_loss * temperature ** 2
    if reduction == 'none':
        return ab_loss
    return ab_loss.mean()

def compute_dkd_distill_loss(student_logits, teacher_probs, hard_labels, temperature=1.0, alpha=1.0, beta=2.0, reduction='mean', eps=1e-08):
    logits_for_loss = student_logits.float()
    teacher_probs = teacher_probs.float().clamp_min(eps)
    teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    hard_labels = hard_labels.to(device=student_logits.device, dtype=torch.long)
    valid = (hard_labels >= 0) & (hard_labels < student_logits.size(1))
    safe_labels = hard_labels.clamp(0, student_logits.size(1) - 1)
    student_probs = F.softmax(logits_for_loss / temperature, dim=-1).clamp_min(eps)
    student_probs = student_probs / student_probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    target_mask = torch.zeros_like(student_probs)
    target_mask.scatter_(1, safe_labels.unsqueeze(1), 1.0)
    target_mask = target_mask * valid.to(dtype=target_mask.dtype).unsqueeze(1)
    non_target_mask = 1.0 - target_mask
    teacher_target = (teacher_probs * target_mask).sum(dim=-1, keepdim=True)
    student_target = (student_probs * target_mask).sum(dim=-1, keepdim=True)
    teacher_binary = torch.cat([teacher_target, 1.0 - teacher_target], dim=-1).clamp_min(eps)
    student_binary = torch.cat([student_target, 1.0 - student_target], dim=-1).clamp_min(eps)
    target_loss = F.kl_div(student_binary.log(), teacher_binary, reduction='none').sum(dim=-1)
    teacher_non_target = (teacher_probs * non_target_mask).clamp_min(eps)
    teacher_non_target = teacher_non_target / teacher_non_target.sum(dim=-1, keepdim=True).clamp_min(eps)
    student_non_target = (student_probs * non_target_mask).clamp_min(eps)
    student_non_target = student_non_target / student_non_target.sum(dim=-1, keepdim=True).clamp_min(eps)
    non_target_loss = F.kl_div(student_non_target.log(), teacher_non_target, reduction='none').sum(dim=-1)
    loss = (float(alpha) * target_loss + float(beta) * non_target_loss) * temperature ** 2
    loss = loss * valid.to(dtype=loss.dtype)
    if reduction == 'none':
        return loss
    return loss.mean()

def compute_kd_sample_weights(teacher_probs, hard_labels, mode='none', eps=1e-08, floor=0.2, clip_min=0.25, clip_max=2.0):
    mode = str(mode or 'none').lower()
    if mode in ('none', 'fixed', 'constant'):
        return torch.ones(teacher_probs.size(0), device=teacher_probs.device, dtype=teacher_probs.dtype)
    supported_modes = ('teacher_gold_prob', 'gold_prob', 'gold', 'teacher_gold_prob_norm', 'gold_prob_norm', 'gold_norm', 'teacher_gold_prob_floor', 'gold_prob_floor', 'gold_floor', 'teacher_correct', 'teacher_correct_hard', 'teacher_correct_floor')
    if mode not in supported_modes:
        raise ValueError(f'unsupported kd sample weight mode: {mode}')
    probs = teacher_probs.float().clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(eps)
    hard_labels = hard_labels.to(device=probs.device, dtype=torch.long)
    valid = (hard_labels >= 0) & (hard_labels < probs.size(1))
    safe_labels = hard_labels.clamp(0, probs.size(1) - 1)
    gold_probs = probs.gather(1, safe_labels.unsqueeze(1)).squeeze(1)
    if mode in ('teacher_correct', 'teacher_correct_hard', 'teacher_correct_floor'):
        teacher_pred = probs.argmax(dim=-1)
        teacher_correct = (teacher_pred == safe_labels) & valid
        if mode == 'teacher_correct_floor':
            weights = torch.where(teacher_correct, torch.ones_like(gold_probs), torch.full_like(gold_probs, float(floor)))
        else:
            weights = teacher_correct.to(dtype=gold_probs.dtype)
    elif mode in ('teacher_gold_prob_norm', 'gold_prob_norm', 'gold_norm'):
        raw_weights = torch.where(valid, gold_probs, torch.zeros_like(gold_probs))
        mean_weight = raw_weights[valid].mean() if valid.any() else raw_weights.mean()
        weights = raw_weights / mean_weight.clamp_min(eps)
        weights = weights.clamp(float(clip_min), float(clip_max))
    elif mode in ('teacher_gold_prob_floor', 'gold_prob_floor', 'gold_floor'):
        weights = float(floor) + (1.0 - float(floor)) * gold_probs
    else:
        weights = gold_probs
    weights = torch.where(valid, weights, torch.zeros_like(weights))
    return weights.detach()

def compute_distillation_loss(student_logits, teacher_probs, loss_type='kl', temperature=1.0, reduction='mean', **kwargs):
    loss_name = str(loss_type).lower()
    if loss_name == 'kl':
        return compute_kl_distill_loss(student_logits, teacher_probs, temperature=temperature, reduction=reduction)
    elif loss_name in ('dkd', 'decoupled', 'decoupled_kd'):
        hard_labels = kwargs.get('hard_labels')
        if hard_labels is None:
            raise ValueError('DKD loss requires hard_labels for each sample.')
        return compute_dkd_distill_loss(student_logits, teacher_probs, hard_labels=hard_labels, temperature=temperature, alpha=kwargs.get('dkd_alpha', 1.0), beta=kwargs.get('dkd_beta', 2.0), reduction=reduction)
    elif loss_name in ('abkd', 'alpha_beta', 'alpha-beta'):
        difficulty_scores = kwargs.get('difficulty_scores')
        if difficulty_scores is None:
            raise ValueError('ABKD loss requires difficulty_scores for each sample.')
        return compute_abkd_distill_loss(student_logits, teacher_probs, difficulty_scores=difficulty_scores, temperature=temperature, alpha_min=kwargs.get('alpha_min', 0.0), alpha_max=kwargs.get('alpha_max', 1.0), beta_min=kwargs.get('beta_min', 0.0), beta_max=kwargs.get('beta_max', 1.0), reduction=reduction)
    else:
        raise NotImplementedError

def save_checkpoint(model, tokenizer, save_dir, epoch, metrics):
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f'epoch_{epoch}')
    os.makedirs(save_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_path, 'student_model.pt'))
    tokenizer.save_pretrained(save_path)
    with open(os.path.join(save_path, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(save_path, 'label_mapping.json'), 'w', encoding='utf-8') as f:
        json.dump({'num_labels': model.classifier.out_features}, f, ensure_ascii=False, indent=2)

def save_best_checkpoint(model, tokenizer, save_dir, metrics):
    best_dir = os.path.join(save_dir, 'best')
    os.makedirs(best_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(best_dir, 'student_model.pt'))
    tokenizer.save_pretrained(best_dir)
    with open(os.path.join(best_dir, 'best_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
