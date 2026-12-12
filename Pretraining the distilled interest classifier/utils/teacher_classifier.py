from __future__ import annotations
import json
import math
import os
import random
import time
import types
from collections import defaultdict
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from .diagnostics import report_model_device
from .student import Collator, DistillDataset, LABELS, NUM_LABELS, pool_last_non_padding_hidden
CLASSIFIER_HEAD_NAME = 'teacher_classifier_head.pt'
CLASSIFIER_CONFIG_NAME = 'teacher_classifier_config.json'

def load_state_dict_safely(path: str):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')

def resolve_device(device: str=None):
    if device is None:
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    try:
        return torch.device(device)
    except Exception:
        return torch.device('cpu')

def resolve_torch_dtype(dtype_name: str='auto', device: torch.device=None):
    dtype_name = str(dtype_name or 'auto').lower()
    if dtype_name == 'float32':
        return torch.float32
    if dtype_name in ('float16', 'fp16'):
        return torch.float16
    if dtype_name in ('bfloat16', 'bf16'):
        return torch.bfloat16
    if device is not None and device.type.startswith('cuda') and torch.cuda.is_available():
        return torch.bfloat16
    return torch.float32

def set_training_seed(seed: Optional[int]):
    if seed is None or int(seed) < 0:
        return None
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed

def normalize_padding_side(padding_side: Optional[str]) -> str:
    padding_side = str(padding_side or 'right').lower()
    if padding_side not in ('left', 'right'):
        padding_side = 'right'
    return padding_side

def parse_target_modules(value):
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
        raise ImportError("classifier_lora teacher requires the 'peft' package. Install it in the topicGPT environment before training or loading a LoRA teacher.") from exc
    return (LoraConfig, PeftModel, TaskType, get_peft_model)

class QwenTeacherClassifier(nn.Module):

    def __init__(self, model_path: str, num_labels: int=NUM_LABELS, lora_adapter_path: str=None, use_lora: bool=False, train_adapter: bool=True, lora_r: int=16, lora_alpha: int=32, lora_dropout: float=0.05, lora_target_modules=None, torch_dtype=None, gradient_checkpointing: bool=False, freeze_backbone_without_lora: bool=True):
        super().__init__()
        self.model_path = model_path
        self.num_labels = int(num_labels)
        self.lora_adapter_path = lora_adapter_path
        self.use_lora = bool(use_lora or lora_adapter_path)
        load_kwargs = {'trust_remote_code': True, 'local_files_only': True}
        if torch_dtype is not None:
            load_kwargs['torch_dtype'] = torch_dtype
        backbone = AutoModel.from_pretrained(model_path, **load_kwargs)
        hidden_size = int(backbone.config.hidden_size)
        if gradient_checkpointing and hasattr(backbone, 'gradient_checkpointing_enable'):
            if hasattr(backbone.config, 'use_cache'):
                backbone.config.use_cache = False
            backbone.gradient_checkpointing_enable()
        if lora_adapter_path:
            (_, PeftModel, _, _) = ensure_peft_available()
            restore_dtensor = temporary_patch_torch_distributed_tensor_for_peft()
            try:
                backbone = PeftModel.from_pretrained(backbone, lora_adapter_path, is_trainable=bool(train_adapter))
            finally:
                restore_dtensor()
        elif use_lora:
            (LoraConfig, _, TaskType, get_peft_model) = ensure_peft_available()
            if gradient_checkpointing and hasattr(backbone, 'enable_input_require_grads'):
                backbone.enable_input_require_grads()
            lora_config = LoraConfig(r=int(lora_r), lora_alpha=int(lora_alpha), target_modules=parse_target_modules(lora_target_modules), lora_dropout=float(lora_dropout), bias='none', task_type=TaskType.FEATURE_EXTRACTION)
            restore_dtensor = temporary_patch_torch_distributed_tensor_for_peft()
            try:
                backbone = get_peft_model(backbone, lora_config)
            finally:
                restore_dtensor()
            try:
                backbone.print_trainable_parameters()
            except Exception:
                pass
        elif freeze_backbone_without_lora:
            for param in backbone.parameters():
                param.requires_grad = False
        self.backbone = backbone
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, self.num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        pooled = pool_last_non_padding_hidden(last_hidden, attention_mask)
        pooled = self.dropout(pooled)
        pooled = pooled.to(dtype=self.classifier.weight.dtype)
        return self.classifier(pooled)

def save_teacher_classifier_checkpoint(model: QwenTeacherClassifier, tokenizer, save_dir: str, metrics: Dict, label_order: Optional[List[str]]=None):
    os.makedirs(save_dir, exist_ok=True)
    if hasattr(model.backbone, 'save_pretrained'):
        model.backbone.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    torch.save(model.classifier.state_dict(), os.path.join(save_dir, CLASSIFIER_HEAD_NAME))
    config = {'base_model': model.model_path, 'num_labels': model.num_labels, 'labels': label_order or LABELS, 'classifier_head': CLASSIFIER_HEAD_NAME, 'padding_side': getattr(tokenizer, 'padding_side', None), 'metrics': metrics}
    with open(os.path.join(save_dir, CLASSIFIER_CONFIG_NAME), 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

def load_teacher_classifier_head(model: QwenTeacherClassifier, classifier_head_path: str):
    if not os.path.exists(classifier_head_path):
        raise FileNotFoundError(f'teacher classifier head not found: {classifier_head_path}')
    state = load_state_dict_safely(classifier_head_path)
    model.classifier.load_state_dict(state, strict=True)

def train_teacher_lora(model_path: str, train_file: str, val_file: str, output_dir: str, teacher_device: str=None, num_epochs: int=3, batch_size: int=1, gradient_accumulation_steps: int=16, lr: float=0.0002, warmup_ratio: float=0.03, max_length: int=128, lora_r: int=16, lora_alpha: int=32, lora_dropout: float=0.05, lora_target_modules=None, torch_dtype: str='auto', gradient_checkpointing: bool=True, patience: int=2, min_delta: float=0.0001, adamw_foreach: bool=False, log_every_steps: int=200, seed: Optional[int]=42, padding_side: str='right'):
    seed = set_training_seed(seed)
    device = resolve_device(teacher_device)
    dtype = resolve_torch_dtype(torch_dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = normalize_padding_side(padding_side)
    train_dataset = DistillDataset(train_file, tokenizer, max_length=max_length)
    val_dataset = DistillDataset(val_file, tokenizer, max_length=max_length)
    collator = Collator(tokenizer, max_length=max_length)
    train_generator = None
    if seed is not None:
        train_generator = torch.Generator()
        train_generator.manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collator, generator=train_generator)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    model = QwenTeacherClassifier(model_path=model_path, num_labels=NUM_LABELS, use_lora=True, train_adapter=True, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, lora_target_modules=lora_target_modules, torch_dtype=dtype, gradient_checkpointing=gradient_checkpointing)
    model.to(device)
    try:
        report_model_device(model.backbone, name='teacher_classifier_backbone')
    except Exception:
        pass
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, foreach=adamw_foreach)
    update_steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, gradient_accumulation_steps)))
    total_steps = update_steps_per_epoch * max(1, int(num_epochs))
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    best_val_loss = float('inf')
    best_val_acc = -1.0
    epochs_without_improvement = 0
    best_dir = os.path.join(output_dir, 'best')
    print(f'Teacher LoRA classifier training start: train_samples={len(train_dataset)}, val_samples={len(val_dataset)}, epochs={num_epochs}, batch_size={batch_size}, grad_accum={gradient_accumulation_steps}, updates_per_epoch={update_steps_per_epoch}, log_every_steps={log_every_steps}, seed={seed}, padding_side={tokenizer.padding_side}, device={device}, dtype={dtype}', flush=True)
    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        total_correct = 0
        total_count = 0
        optimizer_steps = 0
        last_log_time = epoch_start
        last_log_count = 0
        for (step, batch) in enumerate(train_loader, start=1):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            hard_labels = batch['hard_labels'].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = F.cross_entropy(logits, hard_labels)
            (loss / max(1, gradient_accumulation_steps)).backward()
            preds = logits.argmax(dim=-1)
            total_loss += loss.item()
            total_correct += (preds == hard_labels).sum().item()
            total_count += hard_labels.size(0)
            should_step = step % max(1, gradient_accumulation_steps) == 0 or step == len(train_loader)
            if should_step:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                optimizer_steps += 1
                if log_every_steps > 0 and (optimizer_steps % log_every_steps == 0 or step == len(train_loader)):
                    now = time.time()
                    epoch_elapsed = now - epoch_start
                    interval_elapsed = max(now - last_log_time, 1e-08)
                    interval_count = total_count - last_log_count
                    samples_per_sec = total_count / max(epoch_elapsed, 1e-08)
                    interval_samples_per_sec = interval_count / interval_elapsed
                    progress = step / max(1, len(train_loader))
                    eta_seconds = epoch_elapsed * (1.0 / max(progress, 1e-08) - 1.0)
                    current_lr = scheduler.get_last_lr()[0] if scheduler.get_last_lr() else lr
                    print(f'Teacher LoRA epoch {epoch}/{num_epochs} progress: micro_step={step}/{len(train_loader)} opt_step={optimizer_steps}/{update_steps_per_epoch} samples={total_count}/{len(train_dataset)} progress={progress * 100:.2f}% loss={total_loss / max(1, step):.6f} acc={total_correct / max(1, total_count):.4f} lr={current_lr:.3e} samples_per_sec={samples_per_sec:.2f} interval_samples_per_sec={interval_samples_per_sec:.2f} elapsed={epoch_elapsed:.1f}s eta={eta_seconds:.1f}s', flush=True)
                    last_log_time = now
                    last_log_count = total_count
        train_metrics = {'loss': total_loss / max(1, len(train_loader)), 'acc': total_correct / max(1, total_count), 'optimizer_steps': optimizer_steps}
        val_metrics = evaluate_teacher_classifier_model(model=model, data_loader=val_loader, device=device, log_every_steps=max(1, int(log_every_steps)) if log_every_steps > 0 else 0, prefix=f'Teacher LoRA valid epoch {epoch}/{num_epochs}')
        monitor_value = val_metrics['ce_loss']
        improved = monitor_value < best_val_loss - min_delta
        if improved:
            best_val_loss = monitor_value
            best_val_acc = val_metrics['acc']
            epochs_without_improvement = 0
            checkpoint_metrics = {'epoch': epoch, 'train': train_metrics, 'valid': val_metrics}
            save_teacher_classifier_checkpoint(model, tokenizer, best_dir, checkpoint_metrics, LABELS)
        else:
            epochs_without_improvement += 1
        elapsed = time.time() - epoch_start
        print(f"Teacher LoRA epoch {epoch}/{num_epochs} done: train_loss={train_metrics['loss']:.6f}, train_acc={train_metrics['acc']:.4f}, val_ce={val_metrics['ce_loss']:.6f}, val_acc={val_metrics['acc']:.4f}, improved={improved}, no_improve={epochs_without_improvement}/{patience}, time={elapsed:.1f}s", flush=True)
        if patience > 0 and epochs_without_improvement >= patience:
            print(f'Teacher LoRA early stopping at epoch {epoch}/{num_epochs}.', flush=True)
            break
    final_metrics = {'best_val_ce_loss': best_val_loss, 'best_val_acc': best_val_acc, 'best_dir': best_dir}
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'teacher_lora_train_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(final_metrics, f, ensure_ascii=False, indent=2)
    print('Teacher LoRA classifier training finished:', final_metrics, flush=True)
    return final_metrics

@torch.no_grad()
def evaluate_teacher_classifier_model(model: QwenTeacherClassifier, data_loader, device, log_every_steps: int=0, prefix: str='Teacher classifier eval'):
    model.eval()
    eval_start = time.time()
    last_log_time = eval_start
    last_log_count = 0
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for (step, batch) in enumerate(data_loader, start=1):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        hard_labels = batch['hard_labels'].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = F.cross_entropy(logits, hard_labels)
        preds = logits.argmax(dim=-1)
        total_loss += loss.item()
        total_correct += (preds == hard_labels).sum().item()
        total_count += hard_labels.size(0)
        if log_every_steps > 0 and (step % log_every_steps == 0 or step == len(data_loader)):
            now = time.time()
            elapsed = now - eval_start
            interval_elapsed = max(now - last_log_time, 1e-08)
            interval_count = total_count - last_log_count
            progress = step / max(1, len(data_loader))
            eta_seconds = elapsed * (1.0 / max(progress, 1e-08) - 1.0)
            print(f'{prefix} progress: batch={step}/{len(data_loader)} samples={total_count} progress={progress * 100:.2f}% ce={total_loss / max(1, step):.6f} acc={total_correct / max(1, total_count):.4f} samples_per_sec={total_count / max(elapsed, 1e-08):.2f} interval_samples_per_sec={interval_count / interval_elapsed:.2f} elapsed={elapsed:.1f}s eta={eta_seconds:.1f}s', flush=True)
            last_log_time = now
            last_log_count = total_count
    return {'ce_loss': total_loss / max(1, len(data_loader)), 'loss': total_loss / max(1, len(data_loader)), 'acc': total_correct / max(1, total_count), 'count': total_count}

class TeacherClassifierScorer:

    def __init__(self, model_path: str, lora_adapter_path: str, classifier_head_path: str=None, device: str=None, max_length: int=128, torch_dtype: str='auto', padding_side: Optional[str]=None):
        if not lora_adapter_path:
            raise ValueError('lora_adapter_path is required for classifier_lora teacher.')
        self.model_path = model_path
        self.lora_adapter_path = lora_adapter_path
        self.max_length = int(max_length)
        self.device = resolve_device(device)
        dtype = resolve_torch_dtype(torch_dtype, self.device)
        config_padding_side = None
        config_path = os.path.join(lora_adapter_path, CLASSIFIER_CONFIG_NAME)
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    config_padding_side = json.load(f).get('padding_side')
            except Exception:
                config_padding_side = None
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = normalize_padding_side(padding_side or config_padding_side)
        self.model = QwenTeacherClassifier(model_path=model_path, num_labels=NUM_LABELS, lora_adapter_path=lora_adapter_path, train_adapter=False, torch_dtype=dtype, gradient_checkpointing=False)
        head_path = classifier_head_path or os.path.join(lora_adapter_path, CLASSIFIER_HEAD_NAME)
        load_teacher_classifier_head(self.model, head_path)
        self.model.to(self.device)
        self.model.eval()
        try:
            report_model_device(self.model.backbone, name='teacher_classifier_backbone')
        except Exception:
            pass

    @property
    def model_device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def teacher_distributions_batch(self, titles: List[str], labels: List[str], temperature: float=1.0, pair_batch_size: int=16):
        if not titles:
            empty = np.zeros((0, len(labels)), dtype=np.float32)
            return ([], empty)
        label_indices = [LABELS.index(label) for label in labels]
        probs_rows = []
        batch_size = max(1, int(pair_batch_size))
        for start in range(0, len(titles), batch_size):
            batch_titles = titles[start:start + batch_size]
            enc = self.tokenizer(batch_titles, truncation=True, padding=True, max_length=self.max_length, return_tensors='pt')
            input_ids = enc['input_ids'].to(self.device)
            attention_mask = enc['attention_mask'].to(self.device)
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            selected_logits = logits[:, label_indices].float() / max(float(temperature), 1e-08)
            probs = torch.softmax(selected_logits, dim=-1).detach().cpu().numpy().astype('float32')
            probs_rows.append(probs)
        probs = np.concatenate(probs_rows, axis=0)
        distributions = [{label: float(probs[row_idx, label_idx]) for (label_idx, label) in enumerate(labels)} for row_idx in range(len(titles))]
        return (distributions, probs)

    @torch.no_grad()
    def teacher_distribution(self, title: str, labels: List[str], temperature: float=1.0):
        (distributions, probs) = self.teacher_distributions_batch([title], labels, temperature=temperature, pair_batch_size=1)
        return (distributions[0], probs[0])

    def label_dataset(self, input_jsonl: str, output_jsonl: str, labels: List[str], temperature: float=1.0, batch_size: int=16):
        data = []
        with open(input_jsonl, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        soft_label_matrix = np.zeros((len(data), len(labels)), dtype=np.float32)
        meta_list = []
        with open(output_jsonl, 'w', encoding='utf-8') as fout:
            for start in tqdm(range(0, len(data), batch_size), desc='Teacher classifier labeling'):
                batch = data[start:start + batch_size]
                titles = [item.get('text') for item in batch]
                (dists, vecs) = self.teacher_distributions_batch(titles, labels, temperature=temperature, pair_batch_size=batch_size)
                soft_label_matrix[start:start + len(batch)] = vecs
                for (offset, item) in enumerate(batch):
                    idx = start + offset
                    dist = dists[offset]
                    item['soft_label'] = {label: float(dist[label]) for label in labels}
                    fout.write(json.dumps(item, ensure_ascii=False) + '\n')
                    meta_list.append({'index': idx, 'text': item.get('text'), 'label': item.get('label'), 'label_name': item.get('label_name')})
        np.save(output_jsonl.replace('.jsonl', '.npy'), soft_label_matrix)
        with open(output_jsonl.replace('.jsonl', '_labels.json'), 'w', encoding='utf-8') as f:
            json.dump(labels, f, ensure_ascii=False, indent=2)
        with open(output_jsonl.replace('.jsonl', '_meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta_list, f, ensure_ascii=False, indent=2)
        return output_jsonl

def evaluate_teacher_classifier_scorer(scorer: TeacherClassifierScorer, test_file: str, labels: List[str]=None, batch_size: int=16, temperature: float=1.0, limit: int=None):
    labels = labels or LABELS
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    skipped = 0
    per_class = defaultdict(lambda : {'count': 0, 'correct': 0, 'loss': 0.0})
    data = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            if limit is not None and len(data) >= limit:
                break
            if not line.strip():
                continue
            item = json.loads(line)
            text = item.get('text')
            gold_label = item.get('label_name')
            if not text or gold_label not in labels:
                skipped += 1
                continue
            data.append(item)
    for start in tqdm(range(0, len(data), batch_size), desc='Teacher classifier test'):
        batch = data[start:start + batch_size]
        titles = [item.get('text') for item in batch]
        (dists, _) = scorer.teacher_distributions_batch(titles, labels, temperature=temperature, pair_batch_size=batch_size)
        for (item, dist) in zip(batch, dists):
            gold_label = item.get('label_name')
            pred_label = max(dist, key=dist.get)
            gold_prob = max(float(dist.get(gold_label, 0.0)), 1e-12)
            loss = -math.log(gold_prob)
            correct = int(pred_label == gold_label)
            total_loss += loss
            total_correct += correct
            total_count += 1
            cls_metrics = per_class[gold_label]
            cls_metrics['count'] += 1
            cls_metrics['correct'] += correct
            cls_metrics['loss'] += loss
    metrics = {'loss': total_loss / max(1, total_count), 'ce_loss': total_loss / max(1, total_count), 'acc': total_correct / max(1, total_count), 'count': total_count, 'skipped': skipped, 'test_file': os.path.abspath(test_file), 'temperature': temperature, 'teacher_batch_size': batch_size}
    metrics['per_class'] = {label: {'count': values['count'], 'ce_loss': values['loss'] / max(1, values['count']), 'acc': values['correct'] / max(1, values['count'])} for (label, values) in sorted(per_class.items())}
    return metrics
