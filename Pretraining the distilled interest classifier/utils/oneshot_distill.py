import json
import math
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
from . import data_io
from .b1 import PoolInfer
LABELS = ['story', 'culture', 'entertainment', 'sports', 'finance', 'house', 'car', 'education', 'technology', 'military', 'travel', 'world', 'stock', 'agriculture', 'game']
LABEL2ID = {label: idx for (idx, label) in enumerate(LABELS)}

def _safe_float(value, default: float=0.0) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)

def _entropy_from_probs(probs: List[float]) -> float:
    if not probs:
        return 0.0
    total = sum((max(0.0, float(x)) for x in probs))
    if total <= 0:
        return 0.0
    norm = [max(0.0, float(x)) / total for x in probs]
    entropy = -sum((p * math.log(max(p, 1e-12)) for p in norm))
    return entropy / math.log(max(2, len(norm)))

def _teacher_student_kl(teacher_probs: Dict, student_probs: Dict, labels: List[str]) -> float:
    values = []
    for label in labels:
        t = max(1e-12, _safe_float(teacher_probs.get(label, 0.0)))
        s = max(1e-12, _safe_float(student_probs.get(label, 0.0)))
        values.append(t * math.log(t / s))
    return float(sum(values))

def _one_hot_soft_label(label_name: str, labels: List[str]) -> Dict[str, float]:
    return {label: 1.0 if label == label_name else 0.0 for label in labels}

def allocate_label_quotas(items_by_label: Dict[str, List[Dict]], labels: List[str], budget: int, min_per_class: int) -> Dict[str, int]:
    available = [label for label in labels if items_by_label.get(label)]
    total = sum((len(items_by_label[label]) for label in available))
    budget = min(int(budget), total)
    if budget <= 0:
        raise ValueError('oneshot budget must be positive.')
    min_per_class = max(0, int(min_per_class))
    quotas = {label: 0 for label in labels}
    required_min = sum((min(min_per_class, len(items_by_label[label])) for label in available))
    if required_min > budget:
        min_per_class = 0
    used = 0
    for label in available:
        quotas[label] = min(min_per_class, len(items_by_label[label]))
        used += quotas[label]
    remaining = budget - used
    weighted = []
    for label in available:
        capacity = len(items_by_label[label]) - quotas[label]
        if capacity <= 0:
            continue
        raw = remaining * len(items_by_label[label]) / max(1, total)
        add = min(capacity, int(raw))
        quotas[label] += add
        weighted.append((raw - int(raw), label))
    remaining = budget - sum(quotas.values())
    weighted.sort(reverse=True)
    while remaining > 0:
        progressed = False
        for (_, label) in weighted:
            if remaining <= 0:
                break
            if quotas[label] < len(items_by_label[label]):
                quotas[label] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return quotas

def sample_candidate_pool(train_file: str, labels: List[str], candidate_size: int, seed: int) -> List[Dict]:
    rng = random.Random(seed)
    items_by_label = defaultdict(list)
    for item in data_io.read_jsonl(train_file):
        label = item.get('label_name')
        if label in labels and item.get('text'):
            items_by_label[label].append(item)
    total = sum((len(items) for items in items_by_label.values()))
    if candidate_size is None or int(candidate_size) <= 0 or int(candidate_size) >= total:
        candidates = [item for label in labels for item in items_by_label.get(label, [])]
        rng.shuffle(candidates)
        print(f'One-shot candidate pool: using full train pool size={len(candidates)}', flush=True)
        return candidates
    quotas = allocate_label_quotas(items_by_label, labels, int(candidate_size), min_per_class=0)
    candidates = []
    print('===== One-shot Candidate Sampling =====', flush=True)
    for label in labels:
        items = list(items_by_label.get(label, []))
        rng.shuffle(items)
        chosen = items[:quotas.get(label, 0)]
        candidates.extend(chosen)
        print(f'{label:<15} train={len(items):<6} candidate={len(chosen)}', flush=True)
    rng.shuffle(candidates)
    print(f'One-shot candidate pool size: {len(candidates)}', flush=True)
    return candidates

def annotate_teacher_scores(candidates: List[Dict], teacher_scorer, labels: List[str], temperature: float, batch_size: int) -> List[Dict]:
    scored = []
    batch_size = max(1, int(batch_size))
    for start in tqdm(range(0, len(candidates), batch_size), desc='One-shot teacher scoring'):
        batch = candidates[start:start + batch_size]
        titles = [item.get('text') for item in batch]
        (distributions, _) = teacher_scorer.teacher_distributions_batch(titles, labels, temperature=temperature, pair_batch_size=batch_size)
        for (item, dist) in zip(batch, distributions):
            probs = [(label, float(dist[label])) for label in labels]
            probs.sort(key=lambda x: x[1], reverse=True)
            (top1_label, top1_prob) = probs[0]
            (top2_label, top2_prob) = probs[1] if len(probs) > 1 else probs[0]
            gold_label = item.get('label_name')
            gold_prob = float(dist.get(gold_label, 0.0))
            row = dict(item)
            row['soft_label'] = {label: float(dist[label]) for label in labels}
            row['teacher_pred_label'] = top1_label
            row['teacher_top1_prob'] = float(top1_prob)
            row['teacher_top2_prob'] = float(top2_prob)
            row['teacher_top2_label'] = top2_label
            row['teacher_margin'] = float(top1_prob - top2_prob)
            row['teacher_gold_prob'] = gold_prob
            row['teacher_entropy'] = _entropy_from_probs([float(dist[label]) for label in labels])
            row['teacher_is_correct'] = int(top1_label == gold_label)
            scored.append(row)
    return scored

def annotate_student_scores(candidates: List[Dict], student_base_path: str, student_ckpt: Optional[str], device: Optional[str], batch_size: int) -> List[Dict]:
    if not student_ckpt or not os.path.exists(student_ckpt):
        print('One-shot student scorer skipped: checkpoint not provided or not found.', flush=True)
        return candidates
    inferer = PoolInfer(student_base_path, student_ckpt, device=device)
    scored = inferer.infer(candidates, batch_size=batch_size, return_probs=True)
    by_id = {str(item.get('id')): item for item in scored}
    merged = []
    for item in candidates:
        row = dict(item)
        sid = str(row.get('id'))
        student = by_id.get(sid)
        if student:
            row['student_pred_label'] = student.get('student_pred_label')
            row['student_top1_prob'] = student.get('top1_prob')
            row['student_top2_prob'] = student.get('top2_prob')
            row['student_margin'] = student.get('prob_gap')
            row['student_is_error'] = student.get('is_error')
            row['student_probs'] = student.get('student_probs')
            row['student_entropy'] = student.get('student_entropy')
            row['student_gold_prob'] = student.get('student_gold_prob')
            row['difficulty_score'] = student.get('difficulty_score', row.get('difficulty_score', 0.0))
            if isinstance(row.get('soft_label'), dict) and isinstance(row.get('student_probs'), dict):
                row['teacher_student_kl'] = _teacher_student_kl(row['soft_label'], row['student_probs'], LABELS)
            row['teacher_student_disagree'] = int(row.get('student_pred_label') is not None and row.get('teacher_pred_label') is not None and (row.get('student_pred_label') != row.get('teacher_pred_label')))
        merged.append(row)
    return merged

def select_ranked(candidates: List[Dict], seen: set, limit: int, source: str, key_fn, reverse: bool) -> List[Dict]:
    selected = []
    if limit <= 0:
        return selected
    for item in sorted(candidates, key=key_fn, reverse=reverse):
        sid = str(item.get('id'))
        if sid in seen:
            continue
        row = dict(item)
        row['selection_source'] = source
        selected.append(row)
        seen.add(sid)
        if len(selected) >= limit:
            break
    return selected

def select_random(candidates: List[Dict], seen: set, limit: int, source: str, rng: random.Random) -> List[Dict]:
    selected = []
    if limit <= 0:
        return selected
    pool = list(candidates)
    rng.shuffle(pool)
    for item in pool:
        sid = str(item.get('id'))
        if sid in seen:
            continue
        row = dict(item)
        row['selection_source'] = source
        selected.append(row)
        seen.add(sid)
        if len(selected) >= limit:
            break
    return selected

def split_source_quotas(quota: int, highconf_ratio: float, boundary_ratio: float, student_error_ratio: float, balanced_ratio: float) -> Dict[str, int]:
    ratios = {'highconf': max(0.0, float(highconf_ratio)), 'boundary': max(0.0, float(boundary_ratio)), 'student_error': max(0.0, float(student_error_ratio)), 'balanced': max(0.0, float(balanced_ratio))}
    total = sum(ratios.values())
    if total <= 0:
        ratios = {'highconf': 0.4, 'boundary': 0.4, 'student_error': 0.0, 'balanced': 0.2}
        total = sum(ratios.values())
    quotas = {name: int(quota * ratio / total) for (name, ratio) in ratios.items()}
    remaining = quota - sum(quotas.values())
    for name in sorted(ratios, key=ratios.get, reverse=True):
        if remaining <= 0:
            break
        quotas[name] += 1
        remaining -= 1
    return quotas

def split_active_source_quotas(quota: int, highconf_ratio: float, boundary_ratio: float, uncertainty_ratio: float, disagreement_ratio: float, teacher_wrong_ratio: float, balanced_ratio: float, has_student_scores: bool) -> Dict[str, int]:
    ratios = {'highconf': max(0.0, float(highconf_ratio)), 'boundary': max(0.0, float(boundary_ratio)), 'student_uncertainty': max(0.0, float(uncertainty_ratio)), 'teacher_student_disagreement': max(0.0, float(disagreement_ratio)), 'teacher_wrong_ce': max(0.0, float(teacher_wrong_ratio)), 'balanced': max(0.0, float(balanced_ratio))}
    if not has_student_scores:
        ratios['boundary'] += ratios['student_uncertainty'] + ratios['teacher_student_disagreement']
        ratios['student_uncertainty'] = 0.0
        ratios['teacher_student_disagreement'] = 0.0
    total = sum(ratios.values())
    if total <= 0:
        ratios = {'highconf': 0.2, 'boundary': 0.4, 'student_uncertainty': 0.0, 'teacher_student_disagreement': 0.0, 'teacher_wrong_ce': 0.1, 'balanced': 0.3}
        total = sum(ratios.values())
    quotas = {name: int(quota * ratio / total) for (name, ratio) in ratios.items()}
    remaining = quota - sum(quotas.values())
    for name in sorted(ratios, key=ratios.get, reverse=True):
        if remaining <= 0:
            break
        quotas[name] += 1
        remaining -= 1
    return quotas

def _mark_ce_only(item: Dict, labels: List[str], source: str) -> Dict:
    row = dict(item)
    row['selection_source'] = source
    row['kd_weight_override'] = 0.0
    row['soft_label'] = _one_hot_soft_label(row.get('label_name'), labels)
    row['soft_label_source'] = 'gold_one_hot_ce_only'
    return row

def _active_value_key(item: Dict) -> Tuple:
    teacher_correct = int(item.get('teacher_is_correct', 0))
    teacher_gold = _safe_float(item.get('teacher_gold_prob', 0.0))
    teacher_entropy = _safe_float(item.get('teacher_entropy', 0.0))
    teacher_margin_value = 1.0 - _safe_float(item.get('teacher_margin', 1.0))
    student_entropy = _safe_float(item.get('student_entropy', 0.0))
    student_disagree = int(item.get('teacher_student_disagree', 0))
    student_kl = _safe_float(item.get('teacher_student_kl', 0.0))
    return (teacher_correct, student_disagree, student_kl, student_entropy, teacher_entropy, teacher_margin_value, teacher_gold)

def select_active_oneshot_samples(scored: List[Dict], labels: List[str], budget: int, min_per_class: int, highconf_ratio: float, boundary_ratio: float, uncertainty_ratio: float, disagreement_ratio: float, teacher_wrong_ratio: float, balanced_ratio: float, seed: int) -> Tuple[List[Dict], Dict]:
    rng = random.Random(seed)
    items_by_label = defaultdict(list)
    for item in scored:
        label = item.get('label_name')
        if label in labels:
            items_by_label[label].append(item)
    has_student_scores = any(('student_pred_label' in item for item in scored))
    label_quotas = allocate_label_quotas(items_by_label, labels, int(budget), int(min_per_class))
    selected_all = []
    stats = {'strategy': 'active', 'has_student_scores': bool(has_student_scores), 'label_quotas': label_quotas, 'selected_by_label': {}, 'source_counts': defaultdict(int)}
    for label in labels:
        label_items = items_by_label.get(label, [])
        quota = label_quotas.get(label, 0)
        if quota <= 0 or not label_items:
            continue
        source_quotas = split_active_source_quotas(quota, highconf_ratio=highconf_ratio, boundary_ratio=boundary_ratio, uncertainty_ratio=uncertainty_ratio, disagreement_ratio=disagreement_ratio, teacher_wrong_ratio=teacher_wrong_ratio, balanced_ratio=balanced_ratio, has_student_scores=has_student_scores)
        seen = set()
        teacher_correct = [x for x in label_items if int(x.get('teacher_is_correct', 0)) == 1]
        teacher_wrong = [x for x in label_items if int(x.get('teacher_is_correct', 0)) == 0]
        teacher_pool = teacher_correct if teacher_correct else label_items
        selected = []
        selected += select_ranked(teacher_correct, seen, source_quotas.get('highconf', 0), 'active_teacher_highconf', key_fn=lambda x: (_safe_float(x.get('teacher_gold_prob', 0.0)), _safe_float(x.get('teacher_margin', 0.0))), reverse=True)
        selected += select_ranked(teacher_correct, seen, source_quotas.get('boundary', 0), 'active_teacher_boundary', key_fn=lambda x: (_safe_float(x.get('teacher_margin', 1.0)), -_safe_float(x.get('teacher_entropy', 0.0)), -_safe_float(x.get('teacher_gold_prob', 0.0))), reverse=False)
        selected += select_ranked(teacher_correct, seen, source_quotas.get('teacher_student_disagreement', 0), 'active_teacher_student_disagreement', key_fn=lambda x: (int(x.get('teacher_student_disagree', 0)), _safe_float(x.get('teacher_student_kl', 0.0)), _safe_float(x.get('student_entropy', 0.0)), _safe_float(x.get('teacher_gold_prob', 0.0))), reverse=True)
        selected += select_ranked(teacher_correct, seen, source_quotas.get('student_uncertainty', 0), 'active_student_uncertainty', key_fn=lambda x: (_safe_float(x.get('student_entropy', 0.0)), 1.0 - _safe_float(x.get('student_margin', 1.0)), _safe_float(x.get('teacher_gold_prob', 0.0))), reverse=True)
        teacher_wrong_selected = select_ranked(teacher_wrong, seen, source_quotas.get('teacher_wrong_ce', 0), 'active_teacher_wrong_ce', key_fn=lambda x: (_safe_float(x.get('teacher_gold_prob', 0.0)), _safe_float(x.get('teacher_entropy', 0.0)), _safe_float(x.get('student_entropy', 0.0))), reverse=True)
        selected += [_mark_ce_only(item, labels, 'active_teacher_wrong_ce') for item in teacher_wrong_selected]
        selected += select_random(teacher_pool, seen, source_quotas.get('balanced', 0), 'active_balanced_teacher_pool', rng)
        if len(selected) < quota:
            selected += select_ranked(label_items, seen, quota - len(selected), 'active_refill_value', key_fn=_active_value_key, reverse=True)
        selected = selected[:quota]
        selected = [_mark_ce_only(item, labels, item.get('selection_source', 'active_refill_value')) if int(item.get('teacher_is_correct', 0)) == 0 and str(item.get('selection_source', '')).startswith('active_') else item for item in selected]
        selected_all.extend(selected)
        stats['selected_by_label'][label] = len(selected)
        for item in selected:
            stats['source_counts'][item.get('selection_source', 'unknown')] += 1
    rng.shuffle(selected_all)
    stats['total_selected'] = len(selected_all)
    stats['source_counts'] = dict(stats['source_counts'])
    return (selected_all, stats)

def select_oneshot_samples(scored: List[Dict], labels: List[str], budget: int, min_per_class: int, highconf_ratio: float, boundary_ratio: float, student_error_ratio: float, balanced_ratio: float, seed: int) -> Tuple[List[Dict], Dict]:
    rng = random.Random(seed)
    items_by_label = defaultdict(list)
    for item in scored:
        label = item.get('label_name')
        if label in labels:
            items_by_label[label].append(item)
    label_quotas = allocate_label_quotas(items_by_label, labels, int(budget), int(min_per_class))
    selected_all = []
    stats = {'label_quotas': label_quotas, 'selected_by_label': {}, 'source_counts': defaultdict(int)}
    for label in labels:
        label_items = items_by_label.get(label, [])
        quota = label_quotas.get(label, 0)
        if quota <= 0 or not label_items:
            continue
        source_quotas = split_source_quotas(quota, highconf_ratio=highconf_ratio, boundary_ratio=boundary_ratio, student_error_ratio=student_error_ratio, balanced_ratio=balanced_ratio)
        seen = set()
        teacher_correct = [x for x in label_items if int(x.get('teacher_is_correct', 0)) == 1]
        teacher_pool = teacher_correct if teacher_correct else label_items
        student_errors = [x for x in label_items if int(x.get('student_is_error', 0)) == 1 and int(x.get('teacher_is_correct', 0)) == 1]
        selected = []
        selected += select_ranked(teacher_correct, seen, source_quotas.get('highconf', 0), 'teacher_highconf', key_fn=lambda x: (float(x.get('teacher_gold_prob', 0.0)), float(x.get('teacher_margin', 0.0))), reverse=True)
        selected += select_ranked(teacher_correct, seen, source_quotas.get('boundary', 0), 'teacher_boundary', key_fn=lambda x: (float(x.get('teacher_margin', 1.0)), -float(x.get('teacher_gold_prob', 0.0))), reverse=False)
        selected += select_ranked(student_errors, seen, source_quotas.get('student_error', 0), 'student_error_teacher_correct', key_fn=lambda x: (float(x.get('difficulty_score', 0.0)), float(x.get('teacher_gold_prob', 0.0))), reverse=True)
        selected += select_random(teacher_pool, seen, source_quotas.get('balanced', 0), 'balanced_teacher_pool', rng)
        if len(selected) < quota:
            selected += select_ranked(label_items, seen, quota - len(selected), 'refill_teacher_value', key_fn=lambda x: (int(x.get('teacher_is_correct', 0)), float(x.get('teacher_gold_prob', 0.0)), -float(x.get('teacher_margin', 0.0))), reverse=True)
        selected = selected[:quota]
        selected_all.extend(selected)
        stats['selected_by_label'][label] = len(selected)
        for item in selected:
            stats['source_counts'][item.get('selection_source', 'unknown')] += 1
    rng.shuffle(selected_all)
    stats['total_selected'] = len(selected_all)
    stats['source_counts'] = dict(stats['source_counts'])
    return (selected_all, stats)

def strip_for_training(items: List[Dict]) -> List[Dict]:
    keep_keys = {'id', 'text', 'label', 'label_name', 'soft_label', 'difficulty_score', 'selection_source', 'teacher_pred_label', 'teacher_gold_prob', 'teacher_margin', 'teacher_is_correct', 'student_is_error', 'teacher_entropy', 'student_entropy', 'teacher_student_kl', 'teacher_student_disagree', 'kd_weight_override', 'soft_label_source'}
    return [{key: item.get(key) for key in keep_keys if key in item} for item in items]

def build_oneshot_distill_set(train_file: str, output_file: str, scored_output_file: str, stats_output_file: str, teacher_scorer, labels: List[str], student_base_path: str, student_ckpt: Optional[str], student_device: Optional[str], teacher_temperature: float, teacher_batch_size: int, student_batch_size: int, budget: int, candidate_size: int, min_per_class: int, highconf_ratio: float, boundary_ratio: float, student_error_ratio: float, balanced_ratio: float, seed: int, selection_strategy: str='legacy', uncertainty_ratio: float=0.2, disagreement_ratio: float=0.25, teacher_wrong_ratio: float=0.1, use_student_scorer: bool=False) -> Tuple[str, Dict]:
    candidates = sample_candidate_pool(train_file=train_file, labels=labels, candidate_size=candidate_size, seed=seed)
    scored = annotate_teacher_scores(candidates, teacher_scorer=teacher_scorer, labels=labels, temperature=teacher_temperature, batch_size=teacher_batch_size)
    if use_student_scorer:
        scored = annotate_student_scores(scored, student_base_path=student_base_path, student_ckpt=student_ckpt, device=student_device, batch_size=student_batch_size)
    data_io.write_jsonl(scored, scored_output_file)
    strategy = str(selection_strategy or 'legacy').lower()
    if strategy == 'active':
        (selected, stats) = select_active_oneshot_samples(scored, labels=labels, budget=budget, min_per_class=min_per_class, highconf_ratio=highconf_ratio, boundary_ratio=boundary_ratio, uncertainty_ratio=uncertainty_ratio, disagreement_ratio=disagreement_ratio, teacher_wrong_ratio=teacher_wrong_ratio, balanced_ratio=balanced_ratio, seed=seed)
    else:
        (selected, stats) = select_oneshot_samples(scored, labels=labels, budget=budget, min_per_class=min_per_class, highconf_ratio=highconf_ratio, boundary_ratio=boundary_ratio, student_error_ratio=student_error_ratio if use_student_scorer else 0.0, balanced_ratio=balanced_ratio, seed=seed)
        stats['strategy'] = 'legacy'
    data_io.write_jsonl(strip_for_training(selected), output_file)
    with open(stats_output_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print('===== One-shot Distill Selection =====', flush=True)
    print(f'selected: {len(selected)} / candidates: {len(scored)}', flush=True)
    print('source_counts:', stats.get('source_counts', {}), flush=True)
    for label in labels:
        print(f"{label:<15} quota={stats['label_quotas'].get(label, 0):<6} selected={stats['selected_by_label'].get(label, 0)}", flush=True)
    return (output_file, stats)
