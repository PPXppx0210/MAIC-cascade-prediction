import os
import json
import time
from collections import defaultdict
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from .student import DistillDataset, Collator, QwenStudentClassifier, save_best_checkpoint, compute_distillation_loss, compute_ce_loss, compute_kd_sample_weights, LABELS, NUM_LABELS, soft_dict_to_vector

def load_state_dict_safely(path: str):
    try:
        return torch.load(path, map_location='cpu', weights_only=True)
    except TypeError:
        return torch.load(path, map_location='cpu')

def _format_duration(seconds: float) -> str:
    total = int(round(seconds))
    (hours, rem) = divmod(total, 3600)
    (minutes, secs) = divmod(rem, 60)
    return f'{hours:02d}:{minutes:02d}:{secs:02d}'

def retrain_round(model_path: str, train_file: str, val_file: str, save_dir: str, init_checkpoint: str=None, num_epochs: int=3, batch_size: int=8, lr: float=2e-05, warmup_ratio: float=0.1, lambda_kd: float=1.0, temperature: float=1.0, distill_loss_type: str='kl', freeze_backbone: bool=False, student_device: str=None, abkd_alpha_min: float=0.0, abkd_alpha_max: float=1.0, abkd_beta_min: float=0.0, abkd_beta_max: float=1.0, inner_patience: int=3, inner_min_delta: float=0.0001, inner_min_epochs: int=1, adamw_foreach: bool=False, kd_weight_mode: str='none', kd_weight_floor: float=0.2, kd_weight_clip_min: float=0.25, kd_weight_clip_max: float=2.0, dkd_alpha: float=1.0, dkd_beta: float=2.0, monitor_metric: str='val_ce_loss'):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_dataset = DistillDataset(train_file, tokenizer, max_length=128)
    val_dataset = DistillDataset(val_file, tokenizer, max_length=128)
    collator = Collator(tokenizer, max_length=128)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    if student_device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        try:
            device = torch.device(student_device)
        except Exception:
            device = 'cpu'
    model = QwenStudentClassifier(model_path, num_labels=NUM_LABELS)
    if init_checkpoint:
        if not os.path.exists(init_checkpoint):
            raise FileNotFoundError(f'init checkpoint not found: {init_checkpoint}')
        state = load_state_dict_safely(init_checkpoint)
        model.load_state_dict(state, strict=True)
        print(f'Student warm-start loaded: {init_checkpoint}', flush=True)
    model.to(device)
    if getattr(model.classifier, 'out_features', None) != NUM_LABELS:
        raise ValueError(f"Student classifier out_features={getattr(model.classifier, 'out_features', None)} does not match expected NUM_LABELS={NUM_LABELS}")
    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, foreach=adamw_foreach)
    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    best_val_loss = float('inf')
    best_val_acc = -1.0
    epochs_without_improvement = 0
    print(f'Student training start: train_samples={len(train_dataset)}, val_samples={len(val_dataset)}, epochs={num_epochs}, batch_size={batch_size}, loss={distill_loss_type}, lambda_kd={lambda_kd}, temperature={temperature}, kd_weight_mode={kd_weight_mode}, monitor_metric={monitor_metric}, warmup_steps={warmup_steps}, device={device}', flush=True)
    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        model.train()
        total_loss = total_ce = total_kd = total_kd_raw = total_kd_weight = total_correct = total_count = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            hard_labels = batch['hard_labels'].to(device)
            difficulty_scores = batch['difficulty_scores_norm'].to(device)
            kd_weight_overrides = batch.get('kd_weight_overrides')
            if kd_weight_overrides is not None:
                kd_weight_overrides = kd_weight_overrides.to(device)
            softs = batch['soft_labels']
            if isinstance(softs, list):
                import numpy as np
                if isinstance(softs[0], dict):
                    vecs = [soft_dict_to_vector(sd) for sd in softs]
                    soft_mat = np.array(vecs, dtype='float32')
                else:
                    soft_mat = np.array(softs, dtype='float32')
                soft_labels = torch.tensor(soft_mat, device=device)
            else:
                soft_labels = softs.to(device)
            if soft_labels.dim() != 2 or soft_labels.size(1) != NUM_LABELS:
                raise ValueError(f'Soft labels shape mismatch: got {soft_labels.shape}, expected (B,{NUM_LABELS})')
            optimizer.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            if logits.dim() != 2:
                raise ValueError(f'Logits must be 2D (B,C), got {logits.shape}')
            if logits.size(1) != NUM_LABELS:
                raise ValueError(f'Logits class dim {logits.size(1)} != expected NUM_LABELS {NUM_LABELS}')
            ce_loss = compute_ce_loss(logits, hard_labels)
            kd_loss_per_sample = compute_distillation_loss(logits, soft_labels, loss_type=distill_loss_type, temperature=temperature, reduction='none', hard_labels=hard_labels, difficulty_scores=difficulty_scores, alpha_min=abkd_alpha_min, alpha_max=abkd_alpha_max, beta_min=abkd_beta_min, beta_max=abkd_beta_max, dkd_alpha=dkd_alpha, dkd_beta=dkd_beta)
            kd_weights = compute_kd_sample_weights(soft_labels, hard_labels, mode=kd_weight_mode, floor=kd_weight_floor, clip_min=kd_weight_clip_min, clip_max=kd_weight_clip_max)
            if kd_weight_overrides is not None:
                kd_weights = kd_weights * kd_weight_overrides.to(dtype=kd_weights.dtype)
            kd_loss = (kd_weights.to(dtype=kd_loss_per_sample.dtype) * kd_loss_per_sample).mean()
            loss = ce_loss + lambda_kd * kd_loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            total_ce += ce_loss.item()
            total_kd += kd_loss.item()
            total_kd_raw += kd_loss_per_sample.mean().item()
            total_kd_weight += kd_weights.mean().item()
            preds = logits.argmax(dim=-1)
            total_correct += (preds == hard_labels).sum().item()
            total_count += hard_labels.size(0)
        train_metrics = {'loss': total_loss / max(1, len(train_loader)), 'ce_loss': total_ce / max(1, len(train_loader)), 'kd_loss': total_kd / max(1, len(train_loader)), 'kd_loss_raw': total_kd_raw / max(1, len(train_loader)), 'kd_weight_mean': total_kd_weight / max(1, len(train_loader)), 'acc': total_correct / max(1, total_count)}
        model.eval()
        total_loss = total_ce = total_correct = total_count = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                hard_labels = batch['hard_labels'].to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                if logits.dim() != 2:
                    raise ValueError(f'Logits must be 2D (B,C), got {logits.shape}')
                if logits.size(1) != NUM_LABELS:
                    raise ValueError(f'Logits class dim {logits.size(1)} != expected NUM_LABELS {NUM_LABELS}')
                ce_loss = compute_ce_loss(logits, hard_labels)
                total_loss += ce_loss.item()
                total_ce += ce_loss.item()
                preds = logits.argmax(dim=-1)
                total_correct += (preds == hard_labels).sum().item()
                total_count += hard_labels.size(0)
        val_metrics = {'loss': total_loss / max(1, len(val_loader)), 'ce_loss': total_ce / max(1, len(val_loader)), 'kd_loss': 0.0, 'kd_loss_raw': 0.0, 'kd_weight_mean': 0.0, 'acc': total_correct / max(1, total_count)}
        monitor_name = str(monitor_metric or 'val_ce_loss').lower()
        if monitor_name in ('val_acc', 'acc', 'accuracy'):
            monitor_label = 'valid.acc'
            monitor_value = val_metrics['acc']
            best_monitor_value = best_val_acc
            improved = monitor_value > best_val_acc + inner_min_delta
        else:
            monitor_label = 'valid.ce_loss'
            monitor_value = val_metrics['ce_loss']
            best_monitor_value = best_val_loss
            improved = monitor_value < best_val_loss - inner_min_delta
        if improved:
            best_val_loss = val_metrics['ce_loss']
            best_val_acc = val_metrics['acc']
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        should_stop = inner_patience > 0 and epoch >= inner_min_epochs and (epochs_without_improvement >= inner_patience)
        epoch_metrics = {'round': 1, 'epoch': epoch, 'train': train_metrics, 'valid': val_metrics, 'early_stopping': {'monitor': monitor_label, 'current': monitor_value, 'best': best_monitor_value, 'improved': improved, 'patience': inner_patience, 'min_delta': inner_min_delta, 'min_epochs': inner_min_epochs, 'epochs_without_improvement': epochs_without_improvement, 'stopped': should_stop}}
        if improved:
            save_best_checkpoint(model, tokenizer, save_dir, epoch_metrics)
        elapsed = time.time() - epoch_start
        print(f"Student epoch {epoch}/{num_epochs} done: train_loss={train_metrics['loss']:.6f}, train_ce={train_metrics['ce_loss']:.6f}, train_kd={train_metrics['kd_loss']:.6f}, train_kd_raw={train_metrics['kd_loss_raw']:.6f}, train_kd_weight={train_metrics['kd_weight_mean']:.4f}, train_acc={train_metrics['acc']:.4f}, val_loss={val_metrics['loss']:.6f}, val_acc={val_metrics['acc']:.4f}, val_ce={val_metrics['ce_loss']:.6f}, val_kd={val_metrics['kd_loss']:.6f}, val_kd_weight={val_metrics['kd_weight_mean']:.4f}, improved={improved}, no_improve={epochs_without_improvement}/{inner_patience}, time={elapsed:.1f}s", flush=True)
        if should_stop:
            print(f'Student inner early stopping at epoch {epoch}/{num_epochs}.', flush=True)
            break
    print(f'Student training finished: best_val_ce_loss={best_val_loss:.6f}, best_val_acc={best_val_acc:.4f}', flush=True)
    return (best_val_loss, best_val_acc)

def train_supervised(model_path: str, train_file: str, val_file: str, save_dir: str, num_epochs: int=3, batch_size: int=8, lr: float=2e-05, warmup_ratio: float=0.1, freeze_backbone: bool=False, student_device: str=None, inner_patience: int=3, inner_min_delta: float=0.0001, inner_min_epochs: int=1, adamw_foreach: bool=False, max_length: int=128, use_lora: bool=False, lora_r: int=16, lora_alpha: int=32, lora_dropout: float=0.05, lora_target_modules=None):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_dataset = DistillDataset(train_file, tokenizer, max_length=max_length)
    val_dataset = DistillDataset(val_file, tokenizer, max_length=max_length)
    collator = Collator(tokenizer, max_length=max_length)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    if student_device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        try:
            device = torch.device(student_device)
        except Exception:
            device = 'cpu'
    model = QwenStudentClassifier(model_path, num_labels=NUM_LABELS, use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, lora_target_modules=lora_target_modules)
    if freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    model.to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, foreach=adamw_foreach)
    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    best_val_loss = float('inf')
    best_val_acc = -1.0
    epochs_without_improvement = 0
    print(f'Student supervised training start: train_samples={len(train_dataset)}, val_samples={len(val_dataset)}, epochs={num_epochs}, batch_size={batch_size}, lr={lr}, use_lora={use_lora}, freeze_backbone={freeze_backbone}, device={device}', flush=True)
    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()
        model.train()
        total_loss = total_correct = total_count = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            hard_labels = batch['hard_labels'].to(device)
            optimizer.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = compute_ce_loss(logits, hard_labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            total_correct += (preds == hard_labels).sum().item()
            total_count += hard_labels.size(0)
        train_metrics = {'loss': total_loss / max(1, len(train_loader)), 'ce_loss': total_loss / max(1, len(train_loader)), 'acc': total_correct / max(1, total_count)}
        model.eval()
        total_loss = total_correct = total_count = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                hard_labels = batch['hard_labels'].to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = compute_ce_loss(logits, hard_labels)
                total_loss += loss.item()
                preds = logits.argmax(dim=-1)
                total_correct += (preds == hard_labels).sum().item()
                total_count += hard_labels.size(0)
        val_metrics = {'loss': total_loss / max(1, len(val_loader)), 'ce_loss': total_loss / max(1, len(val_loader)), 'acc': total_correct / max(1, total_count)}
        monitor_value = val_metrics['ce_loss']
        improved = monitor_value < best_val_loss - inner_min_delta
        if improved:
            best_val_loss = monitor_value
            best_val_acc = val_metrics['acc']
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        should_stop = inner_patience > 0 and epoch >= inner_min_epochs and (epochs_without_improvement >= inner_patience)
        epoch_metrics = {'mode': 'student_supervised_lora' if use_lora else 'student_supervised_full', 'epoch': epoch, 'train': train_metrics, 'valid': val_metrics, 'training': {'model_path': model_path, 'train_file': train_file, 'val_file': val_file, 'use_lora': bool(use_lora), 'freeze_backbone': bool(freeze_backbone), 'lora_r': int(lora_r), 'lora_alpha': int(lora_alpha), 'lora_dropout': float(lora_dropout), 'lora_target_modules': lora_target_modules}, 'early_stopping': {'monitor': 'valid.ce_loss', 'current': monitor_value, 'best': min(best_val_loss, monitor_value), 'improved': improved, 'patience': inner_patience, 'min_delta': inner_min_delta, 'min_epochs': inner_min_epochs, 'epochs_without_improvement': epochs_without_improvement, 'stopped': should_stop}}
        if improved:
            save_best_checkpoint(model, tokenizer, save_dir, epoch_metrics)
        elapsed = time.time() - epoch_start
        print(f"Student supervised epoch {epoch}/{num_epochs} done: train_loss={train_metrics['loss']:.6f}, train_acc={train_metrics['acc']:.4f}, val_loss={val_metrics['loss']:.6f}, val_acc={val_metrics['acc']:.4f}, improved={improved}, no_improve={epochs_without_improvement}/{inner_patience}, time={elapsed:.1f}s", flush=True)
        if should_stop:
            print(f'Student supervised early stopping at epoch {epoch}/{num_epochs}.', flush=True)
            break
    print(f'Student supervised training finished: best_val_ce_loss={best_val_loss:.6f}, best_val_acc={best_val_acc:.4f}', flush=True)
    return (best_val_loss, best_val_acc)

def evaluate_checkpoint(model_path: str, checkpoint_path: str, test_file: str, batch_size: int=8, student_device: str=None, max_length: int=128, save_metrics_path: str=None, use_lora: bool=False, lora_r: int=16, lora_alpha: int=32, lora_dropout: float=0.05, lora_target_modules=None):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    test_dataset = DistillDataset(test_file, tokenizer, max_length=max_length)
    collator = Collator(tokenizer, max_length=max_length)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    if student_device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        try:
            device = torch.device(student_device)
        except Exception:
            device = 'cpu'
    model = QwenStudentClassifier(model_path, num_labels=NUM_LABELS, use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, lora_target_modules=lora_target_modules)
    state = load_state_dict_safely(checkpoint_path)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    per_class = defaultdict(lambda : {'count': 0, 'correct': 0, 'loss': 0.0})
    test_start = time.time()
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            hard_labels = batch['hard_labels'].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            ce_loss = compute_ce_loss(logits, hard_labels)
            total_loss += ce_loss.item()
            preds = logits.argmax(dim=-1)
            total_correct += (preds == hard_labels).sum().item()
            total_count += hard_labels.size(0)
            losses = torch.nn.functional.cross_entropy(logits, hard_labels, reduction='none')
            for (gold_id, pred_id, item_loss) in zip(hard_labels.detach().cpu().tolist(), preds.detach().cpu().tolist(), losses.detach().cpu().tolist()):
                if 0 <= int(gold_id) < NUM_LABELS:
                    label = LABELS[int(gold_id)]
                    cls_metrics = per_class[label]
                    cls_metrics['count'] += 1
                    cls_metrics['correct'] += int(int(pred_id) == int(gold_id))
                    cls_metrics['loss'] += float(item_loss)
    test_runtime = time.time() - test_start
    metrics = {'loss': total_loss / max(1, len(test_loader)), 'ce_loss': total_loss / max(1, len(test_loader)), 'acc': total_correct / max(1, total_count), 'count': total_count, 'checkpoint': checkpoint_path, 'test_file': test_file, 'student_model': model_path, 'use_lora': bool(use_lora), 'batch_size': batch_size, 'test_batch_size': batch_size, 'test_runtime_seconds': test_runtime, 'test_runtime_hms': _format_duration(test_runtime)}
    metrics['per_class'] = {label: {'count': values['count'], 'ce_loss': values['loss'] / max(1, values['count']), 'acc': values['correct'] / max(1, values['count'])} for (label, values) in sorted(per_class.items())}
    if save_metrics_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_metrics_path)), exist_ok=True)
        with open(save_metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics
