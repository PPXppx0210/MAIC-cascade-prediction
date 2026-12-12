import os
import json
import random
import math
from collections import defaultdict
from typing import List, Dict, Optional

def read_jsonl(path: str) -> List[Dict]:
    data = []
    if not os.path.exists(path):
        return data
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data

def write_jsonl(data: List[Dict], path: str):
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def _allocate_stratified_counts(class_counts: Dict[str, int], labels: List[str], target_size: int, min_samples_per_class: int=1) -> Dict[str, int]:
    available_labels = [label for label in labels if class_counts.get(label, 0) > 0]
    total_available = sum((class_counts[label] for label in available_labels))
    if target_size <= 0:
        raise ValueError('target_size must be positive.')
    if target_size > total_available:
        target_size = total_available
    allocations = {label: 0 for label in labels}
    min_samples_per_class = max(0, min_samples_per_class)
    required_min = sum((min(min_samples_per_class, class_counts[label]) for label in available_labels))
    if required_min > target_size:
        raise ValueError(f'initial subset target_size is too small for the requested min_samples_per_class={min_samples_per_class}; need at least {required_min}, got {target_size}.')
    for label in available_labels:
        allocations[label] = min(min_samples_per_class, class_counts[label])
    remaining = target_size - sum(allocations.values())
    if remaining <= 0:
        return allocations
    eligible = [label for label in available_labels if allocations[label] < class_counts[label]]
    total_weight = sum((class_counts[label] for label in eligible))
    raw_extras = {}
    for label in eligible:
        raw = remaining * class_counts[label] / max(1, total_weight)
        capacity = class_counts[label] - allocations[label]
        extra = min(capacity, int(math.floor(raw)))
        allocations[label] += extra
        raw_extras[label] = raw
    remaining = target_size - sum(allocations.values())
    while remaining > 0:
        eligible = [label for label in available_labels if allocations[label] < class_counts[label]]
        if not eligible:
            break
        label = max(eligible, key=lambda x: (raw_extras.get(x, 0.0) - math.floor(raw_extras.get(x, 0.0)), class_counts[x]))
        allocations[label] += 1
        raw_extras[label] = math.floor(raw_extras.get(label, 0.0))
        remaining -= 1
    return allocations

def stratified_sample_initial_subset(input_file: str, output_file: str, labels: List[str], samples_per_class: Optional[int]=None, target_size: Optional[int]=300, sample_ratio: Optional[float]=None, min_samples_per_class: int=5):
    data_by_class = defaultdict(list)
    for item in read_jsonl(input_file):
        label_name = item.get('label_name')
        if label_name in labels:
            data_by_class[label_name].append(item)
    class_counts = {label: len(data_by_class.get(label, [])) for label in labels}
    if samples_per_class is not None:
        allocations = {label: min(samples_per_class, class_counts[label]) for label in labels}
        mode = f'balanced fixed count per class={samples_per_class}'
    elif sample_ratio is not None:
        if sample_ratio <= 0 or sample_ratio > 1:
            raise ValueError('sample_ratio must be in (0, 1].')
        allocations = {label: min(class_counts[label], max(min_samples_per_class, int(round(class_counts[label] * sample_ratio))) if class_counts[label] > 0 else 0) for label in labels}
        mode = f'stratified ratio={sample_ratio}'
    else:
        allocations = _allocate_stratified_counts(class_counts, labels, target_size=target_size if target_size is not None else 300, min_samples_per_class=min_samples_per_class)
        mode = f'stratified target_size={sum(allocations.values())}'
    sampled = []
    print('===== Initial Distillation Subset Sampling =====', flush=True)
    print(f'mode: {mode}, min_samples_per_class={min_samples_per_class}', flush=True)
    for label in labels:
        items = data_by_class.get(label, [])
        n = len(items)
        k = min(allocations.get(label, 0), n)
        chosen = random.sample(items, k) if n > k else list(items)
        sampled.extend(chosen)
        print(f'{label:<15} train={n:<6} sampled={len(chosen)}', flush=True)
    random.shuffle(sampled)
    write_jsonl(sampled, output_file)
    print(f'Initial distillation subset size: {len(sampled)}', flush=True)
    return output_file

def split_train_val(input_file: str, train_file: str, val_file: str, labels: List[str], val_ratio: float=0.1):
    data_by_class = defaultdict(list)
    for item in read_jsonl(input_file):
        label_name = item.get('label_name')
        if label_name in labels:
            data_by_class[label_name].append(item)
    train_data = []
    val_data = []
    for (label, items) in data_by_class.items():
        random.shuffle(items)
        n = len(items)
        val_size = max(1, int(n * val_ratio))
        val_subset = items[:val_size]
        train_subset = items[val_size:]
        train_data.extend(train_subset)
        val_data.extend(val_subset)
    random.shuffle(train_data)
    random.shuffle(val_data)
    write_jsonl(train_data, train_file)
    write_jsonl(val_data, val_file)
    return (train_file, val_file)

def split_train_val_test(input_file: str, train_file: str, val_file: str, test_file: str, labels: List[str], val_ratio: float=0.1, test_ratio: float=0.1):
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError('val_ratio and test_ratio must be non-negative and sum to less than 1.')
    data_by_class = defaultdict(list)
    for item in read_jsonl(input_file):
        label_name = item.get('label_name')
        if label_name in labels:
            data_by_class[label_name].append(item)
    train_data = []
    val_data = []
    test_data = []
    print('===== Stratified Train/Val/Test Split =====')
    for label in labels:
        items = data_by_class.get(label, [])
        random.shuffle(items)
        n = len(items)
        if n == 0:
            print(f'{label:<15} total=0      train=0      val=0      test=0')
            continue
        val_size = int(n * val_ratio)
        test_size = int(n * test_ratio)
        if n >= 3:
            val_size = max(1, val_size)
            test_size = max(1, test_size)
        if val_size + test_size >= n:
            overflow = val_size + test_size - (n - 1)
            test_size = max(0, test_size - overflow)
        val_subset = items[:val_size]
        test_subset = items[val_size:val_size + test_size]
        train_subset = items[val_size + test_size:]
        train_data.extend(train_subset)
        val_data.extend(val_subset)
        test_data.extend(test_subset)
        print(f'{label:<15} total={n:<6} train={len(train_subset):<6} val={len(val_subset):<6} test={len(test_subset)}')
    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)
    write_jsonl(train_data, train_file)
    write_jsonl(val_data, val_file)
    write_jsonl(test_data, test_file)
    print(f'\nTrain size: {len(train_data)}')
    print(f'Val size: {len(val_data)}')
    print(f'Test size: {len(test_data)}')
    return (train_file, val_file, test_file)

def normalize_item(item: Dict) -> Dict:
    normalized = {'id': item.get('id'), 'text': item.get('text'), 'label': item.get('label'), 'label_name': item.get('label_name'), 'soft_label': item.get('soft_label')}
    if 'difficulty_score' in item:
        normalized['difficulty_score'] = item.get('difficulty_score')
    return normalized

def merge_distill_sets(initial_file: str, expanded_file: str, output_file: str):
    initial_data = read_jsonl(initial_file)
    expanded_data = read_jsonl(expanded_file)
    merged = []
    seen = set()
    for item in initial_data + expanded_data:
        if 'soft_label' not in item:
            continue
        sid = str(item.get('id'))
        if sid in seen:
            continue
        merged.append(normalize_item(item))
        seen.add(sid)
    write_jsonl(merged, output_file)
    return output_file

def make_sample_key(item: Dict) -> Optional[str]:
    return item.get('id')
