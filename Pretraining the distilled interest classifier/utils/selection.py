import math
import random
from collections import defaultdict
from typing import Dict, List, Optional

def compute_difficulty_score(item: Dict, lambda_err=1.0, lambda_conf=1.0, lambda_gap=1.0):
    score = 0.0
    score += lambda_err * float(item.get('is_error', 0))
    score += lambda_conf * (1.0 - float(item.get('top1_prob', 0.0)))
    score += lambda_gap * (1.0 - float(item.get('prob_gap', 1.0)))
    return score

def compute_dynamic_budget(pool_size: int, initial_count: int, round_id: int, add_ratio: float=0.25, decay: float=0.9, min_add: Optional[int]=None, max_add: int=2000, pool_ratio: float=0.005) -> int:
    if pool_size <= 0 or initial_count <= 0:
        return 0
    round_index = max(0, int(round_id) - 1)
    raw_budget = int(round(initial_count * float(add_ratio) * float(decay) ** round_index))
    min_budget = int(min_add) if min_add is not None else max(150, int(round(initial_count * 0.05)))
    max_budget = int(max_add) if max_add and max_add > 0 else pool_size
    pool_budget = int(round(pool_size * float(pool_ratio))) if pool_ratio and pool_ratio > 0 else pool_size
    upper = max(0, min(pool_size, max_budget, max(1, pool_budget)))
    if upper <= 0:
        return 0
    return min(max(raw_budget, min_budget), upper)

def allocate_budget(total: int, ratios: Dict[str, float]) -> Dict[str, int]:
    if total <= 0:
        return {name: 0 for name in ratios}
    positive = {name: max(0.0, float(value)) for (name, value) in ratios.items()}
    ratio_sum = sum(positive.values())
    if ratio_sum <= 0:
        return {name: 0 for name in ratios}
    exact = {name: total * value / ratio_sum for (name, value) in positive.items()}
    quotas = {name: int(math.floor(value)) for (name, value) in exact.items()}
    remainder = total - sum(quotas.values())
    for (name, _) in sorted(exact.items(), key=lambda pair: (pair[1] - math.floor(pair[1]), pair[0]), reverse=True)[:remainder]:
        quotas[name] += 1
    return quotas

def select_ranked_without_overlap(candidates: List[Dict], seen_ids: set, top_k: int, source_name: str):
    selected = []
    if top_k <= 0:
        return selected
    for item in candidates:
        sid = item.get('id')
        if sid in seen_ids:
            continue
        new_item = dict(item)
        new_item['selection_source'] = source_name
        selected.append(new_item)
        seen_ids.add(sid)
        if len(selected) >= top_k:
            break
    return selected

def select_balanced_random(candidates: List[Dict], seen_ids: set, top_k: int, source_name: str, labels: Optional[List[str]]=None, rng: Optional[random.Random]=None):
    selected = []
    if top_k <= 0:
        return selected
    rng = rng or random.Random()
    grouped = defaultdict(list)
    for item in candidates:
        sid = item.get('id')
        label_name = item.get('label_name')
        if sid in seen_ids or label_name is None:
            continue
        grouped[label_name].append(item)
    label_order = list(labels) if labels else sorted(grouped)
    for label_name in label_order:
        rng.shuffle(grouped[label_name])
    selected_per_label = defaultdict(int)
    while len(selected) < top_k:
        available = [label_name for label_name in label_order if grouped[label_name]]
        if not available:
            break
        min_count = min((selected_per_label[label_name] for label_name in available))
        candidate_labels = [label_name for label_name in available if selected_per_label[label_name] == min_count]
        rng.shuffle(candidate_labels)
        label_name = candidate_labels[0]
        item = grouped[label_name].pop()
        sid = item.get('id')
        if sid in seen_ids:
            continue
        new_item = dict(item)
        new_item['selection_source'] = source_name
        selected.append(new_item)
        seen_ids.add(sid)
        selected_per_label[label_name] += 1
    return selected

def _old_fixed_selection(scored_data: List[Dict], top_k_error: int, top_k_confusion: int, top_k_lowconf: int, q_gap: float, q_conf: float, confusion_gap_threshold: float, lowconf_threshold: float):
    seen_ids = set()
    error_candidates = [x for x in scored_data if x.get('is_error', 0) == 1]
    error_candidates = sorted(error_candidates, key=lambda x: x.get('difficulty_score', 0.0), reverse=True)
    selected_error = select_ranked_without_overlap(error_candidates, seen_ids, top_k_error, 'error')
    correct_candidates = [x for x in scored_data if x.get('is_error', 0) == 0]
    sorted_by_gap = sorted(correct_candidates, key=lambda x: x.get('prob_gap', 1.0))
    num_confusion_candidates = max(1, int(len(correct_candidates) * q_gap)) if correct_candidates else 0
    confusion_candidates = sorted_by_gap[:num_confusion_candidates]
    confusion_candidates = [x for x in confusion_candidates if float(x.get('prob_gap', 1.0)) <= float(confusion_gap_threshold)]
    confusion_candidates = sorted(confusion_candidates, key=lambda x: x.get('difficulty_score', 0.0), reverse=True)
    selected_confusion = select_ranked_without_overlap(confusion_candidates, seen_ids, top_k_confusion, 'confusion')
    sorted_by_conf = sorted(correct_candidates, key=lambda x: x.get('top1_prob', 1.0))
    num_lowconf_candidates = max(1, int(len(correct_candidates) * q_conf)) if correct_candidates else 0
    lowconf_candidates = sorted_by_conf[:num_lowconf_candidates]
    lowconf_candidates = [x for x in lowconf_candidates if float(x.get('top1_prob', 1.0)) <= float(lowconf_threshold)]
    lowconf_candidates = sorted(lowconf_candidates, key=lambda x: x.get('difficulty_score', 0.0), reverse=True)
    selected_lowconf = select_ranked_without_overlap(lowconf_candidates, seen_ids, top_k_lowconf, 'low_confidence')
    selected_balanced = []
    selected_all = sorted(selected_error + selected_confusion + selected_lowconf, key=lambda x: x.get('difficulty_score', 0.0), reverse=True)
    stats = {'mode': 'fixed', 'budget': len(selected_all), 'quotas': {'error': top_k_error, 'confusion': top_k_confusion, 'lowconf': top_k_lowconf, 'balanced': 0}, 'refill': 0}
    return (selected_error, selected_confusion, selected_lowconf, selected_balanced, selected_all, stats)

def select_hard_samples(scored_data: List[Dict], top_k_error=50, top_k_confusion=50, top_k_lowconf=50, q_gap=0.1, q_conf=0.1, confusion_gap_threshold: float=0.5, lowconf_threshold: float=0.8, mode: str='dynamic', round_id: int=1, initial_count: Optional[int]=None, seed: int=42, labels: Optional[List[str]]=None, add_ratio: float=0.25, decay: float=0.9, min_add: Optional[int]=None, max_add: int=2000, pool_ratio: float=0.005, error_ratio: float=0.5, confusion_ratio: float=0.3, lowconf_ratio: float=0.1, balanced_ratio: float=0.1, return_stats: bool=False):
    if mode == 'fixed':
        result = _old_fixed_selection(scored_data, top_k_error, top_k_confusion, top_k_lowconf, q_gap, q_conf, confusion_gap_threshold, lowconf_threshold)
        if return_stats:
            return result
        return (result[0], result[1], result[2], result[4])
    initial_count = int(initial_count or 0)
    budget = compute_dynamic_budget(pool_size=len(scored_data), initial_count=initial_count, round_id=round_id, add_ratio=add_ratio, decay=decay, min_add=min_add, max_add=max_add, pool_ratio=pool_ratio)
    quotas = allocate_budget(budget, {'error': error_ratio, 'confusion': confusion_ratio, 'lowconf': lowconf_ratio, 'balanced': balanced_ratio})
    seen_ids = set()
    rng = random.Random(int(seed) + int(round_id) * 1009)
    error_candidates = [x for x in scored_data if x.get('is_error', 0) == 1]
    error_candidates = sorted(error_candidates, key=lambda x: (x.get('difficulty_score', 0.0), x.get('top1_prob', 0.0), 1.0 - x.get('prob_gap', 1.0)), reverse=True)
    selected_error = select_ranked_without_overlap(error_candidates, seen_ids, quotas.get('error', 0), 'error')
    correct_candidates = [x for x in scored_data if x.get('is_error', 0) == 0]
    confusion_candidates = sorted(correct_candidates, key=lambda x: (float(x.get('prob_gap', 1.0)), -float(x.get('difficulty_score', 0.0))))
    selected_confusion = select_ranked_without_overlap(confusion_candidates, seen_ids, quotas.get('confusion', 0), 'confusion')
    lowconf_candidates = sorted(correct_candidates, key=lambda x: (float(x.get('top1_prob', 1.0)), -float(x.get('difficulty_score', 0.0))))
    selected_lowconf = select_ranked_without_overlap(lowconf_candidates, seen_ids, quotas.get('lowconf', 0), 'low_confidence')
    selected_balanced = select_balanced_random(scored_data, seen_ids, quotas.get('balanced', 0), 'balanced_random', labels=labels, rng=rng)
    selected_refill = []
    selected_all = selected_error + selected_confusion + selected_lowconf + selected_balanced
    if len(selected_all) < budget:
        refill_candidates = sorted(scored_data, key=lambda x: x.get('difficulty_score', 0.0), reverse=True)
        selected_refill = select_ranked_without_overlap(refill_candidates, seen_ids, budget - len(selected_all), 'budget_refill')
        selected_all.extend(selected_refill)
    selected_all = sorted(selected_all, key=lambda x: x.get('difficulty_score', 0.0), reverse=True)
    stats = {'mode': 'dynamic', 'budget': budget, 'quotas': quotas, 'refill': len(selected_refill)}
    result = (selected_error, selected_confusion, selected_lowconf, selected_balanced, selected_all, stats)
    if return_stats:
        return result
    return (result[0], result[1], result[2], result[4])
