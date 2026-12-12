from __future__ import annotations
import argparse
import datetime
import json
import logging
import os
import pickle
import random
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
import torch
from torch_geometric.data import Data
PACKAGE_DIR = os.path.abspath(os.path.dirname(__file__))
PACKAGE_ROOT = os.path.abspath(os.path.join(PACKAGE_DIR, '..'))
TOPICGPT_ROOT = os.environ.get('TOPICGPT_ROOT', PACKAGE_ROOT)
DEFAULT_DATA_ROOT = os.environ.get('IHD_DATA_ROOT', os.path.join(PACKAGE_ROOT, 'data'))
DEFAULT_WINDOW_DAYS = 7
DEFAULT_SHUFFLE_RATIO = 0.0

# IHDG construction
def Beijing_TimeZone_Converter(sec, what):
    beijing_time = datetime.datetime.now() + datetime.timedelta(hours=8)
    return beijing_time.timetuple()
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logging.Formatter.converter = Beijing_TimeZone_Converter

def save_pickle(obj, filename):
    dirpath = os.path.dirname(filename)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    (_, ext) = os.path.splitext(filename)
    if ext in ['.pkl', '.p', '.data']:
        with open(filename, 'wb') as f:
            pickle.dump(obj, f)
    elif ext == '.npy':
        if not isinstance(obj, np.ndarray):
            obj = np.array(obj)
        np.save(filename, obj)
    else:
        raise ValueError(f'Unsupported output extension: {ext}')

def load_pickle(filename):
    (_, ext) = os.path.splitext(filename)
    if ext in ['.pkl', '.p', '.data']:
        with open(filename, 'rb') as f:
            return pickle.load(f)
    if ext == '.npy':
        return np.load(filename, allow_pickle=True)
    raise ValueError(f'Unsupported input extension: {ext}')

def coerce_user_id(user_id):
    try:
        return int(user_id)
    except (TypeError, ValueError):
        return user_id

def lookup_user_index(u2idx: dict, user_id):
    if user_id in u2idx:
        return u2idx[user_id]
    user_str = str(user_id)
    if user_str in u2idx:
        return u2idx[user_str]
    try:
        user_int = int(user_id)
    except (TypeError, ValueError):
        return None
    return u2idx.get(user_int)

def iter_jsonl(path: str) -> Iterable[Tuple[int, Dict]]:
    with open(path, 'r', encoding='utf-8') as f:
        for (line_no, line) in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield (line_no, json.loads(line))
            except json.JSONDecodeError:
                logger.warning('Line %s: JSON decode failed.', line_no)

def semantic_score(item: Dict, score_prefix: Optional[str]=None) -> float:
    if score_prefix:
        prefixes = [score_prefix]
    else:
        prefixes = ['student', 'teacher', '']
    top1 = 0.0
    entropy_norm = 1.0
    for prefix in prefixes:
        top1_key = f'{prefix}_top1_prob' if prefix else 'top1_prob'
        entropy_key = f'{prefix}_entropy_norm' if prefix else 'entropy_norm'
        if top1_key in item or entropy_key in item:
            top1 = float(item.get(top1_key, 0.0))
            entropy_norm = float(item.get(entropy_key, 1.0))
            break
    entropy_norm = min(max(entropy_norm, 0.0), 1.0)
    return top1 * (1.0 - entropy_norm)

def extract_topic(resp: Dict, topic_field: Optional[str]=None) -> str:
    topic_fields = [topic_field] if topic_field else ['student_topic', 'teacher_topic', 'topic']
    for field in topic_fields:
        topic = str(resp.get(field) or '').strip()
        if topic:
            return topic
    if topic_field:
        raise KeyError(f'{topic_field} is missing')
    raise KeyError('student_topic/teacher_topic/topic is missing')

def extract_user_ts(resp: Dict):
    user_id = resp.get('id')
    timestamp = resp.get('ts')
    if user_id is None or timestamp is None:
        raise KeyError('id or ts is missing')
    return (coerce_user_id(user_id), int(timestamp))

# Semantic confidence filtering
def parse_student_topic_results(result_filepath: str, semantic_threshold: float, topic_field: Optional[str]=None, score_prefix: Optional[str]=None):
    results = []
    topic_counts: Dict[str, int] = {}
    kept_topic_counts: Dict[str, int] = {}
    miss_cnt = 0
    filtered_cnt = 0
    for (line_no, resp) in iter_jsonl(result_filepath):
        try:
            topic = extract_topic(resp, topic_field)
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
            score = semantic_score(resp, score_prefix)
            if score < semantic_threshold:
                filtered_cnt += 1
                continue
            (user_id, timestamp) = extract_user_ts(resp)
            results.append([topic, user_id, timestamp, score])
            kept_topic_counts[topic] = kept_topic_counts.get(topic, 0) + 1
        except (KeyError, TypeError, ValueError) as exc:
            miss_cnt += 1
            logger.warning('Line %s: student topic result parse failed: %s', line_no, exc)
    logger.info('Student topic results: kept=%s, filtered=%s, missed=%s, topics=%s, kept_topics=%s', len(results), filtered_cnt, miss_cnt, len(topic_counts), len(kept_topic_counts))
    for (topic, count) in sorted(kept_topic_counts.items(), key=lambda x: (-x[1], x[0])):
        logger.info('Topic kept count | %-15s %s', topic, count)
    return results

# Interest-aware cascades
def generate_interest_cascades(data_rows: List[List]):
    interest_cascades: Dict[str, List[Tuple]] = {}
    for (topic, user_id, timestamp, _score) in data_rows:
        interest_cascades.setdefault(topic, []).append((user_id, int(timestamp)))
    for topic in interest_cascades:
        interest_cascades[topic] = sorted(interest_cascades[topic], key=lambda x: x[1])
    logger.info('interest_cascades: %s', len(interest_cascades))
    for (topic, cascades) in sorted(interest_cascades.items()):
        logger.info('Interest cascade | %-15s %s', topic, len(cascades))
    return interest_cascades

# Semantic-aware diffusion pathways
def generate_interest_simedges(interest_cascades: Dict[str, List[Tuple]], time_distance: int, min_edges: int, u2idx: Optional[dict]=None, max_neighbors_per_event: Optional[int]=None):
    simedges: Dict[str, List[Tuple[int, int]]] = {}
    missing_user_cnt = 0
    if max_neighbors_per_event is not None:
        max_neighbors_per_event = int(max_neighbors_per_event)
    for (topic, cascades) in interest_cascades.items():
        edges = set()
        n = len(cascades)
        for i in range(n):
            (u_i_raw, ts_i) = cascades[i]
            neighbor_count = 0
            for j in range(i + 1, n):
                (u_j_raw, ts_j) = cascades[j]
                if ts_j - ts_i >= time_distance:
                    break
                if max_neighbors_per_event is not None and max_neighbors_per_event > 0 and (neighbor_count >= max_neighbors_per_event):
                    break
                if u_i_raw == u_j_raw:
                    continue
                (u_i, u_j) = (u_i_raw, u_j_raw)
                if u2idx is not None:
                    u_i = lookup_user_index(u2idx, u_i_raw)
                    u_j = lookup_user_index(u2idx, u_j_raw)
                if u_i is None or u_j is None:
                    missing_user_cnt += 1
                    continue
                edges.add((int(u_i), int(u_j)))
                neighbor_count += 1
        unique_edges = list(edges)
        if len(unique_edges) >= min_edges:
            simedges[topic] = unique_edges
    logger.info('simedges topics: %s', len(simedges))
    logger.info('missing mapped users while building edges: %s', missing_user_cnt)
    for (topic, edges) in sorted(simedges.items()):
        logger.info('Semantic edges | %-15s %s', topic, len(edges))
    return simedges

# Interest-aware heterogeneous diffusion graphs
def convert_to_graph(simedges: dict, user_size: int, original_edges: Optional[list]=None):
    if original_edges:
        for (topic, edges) in simedges.items():
            simedges[topic] = list(set(edges + original_edges))
    for (topic, edges) in simedges.items():
        edges = list(set(edges + [(u, u) for u in range(user_size)]))
        edge_index = torch.LongTensor(list(zip(*edges)))
        edge_weight = torch.FloatTensor([1] * edge_index.size(1))
        simedges[topic] = Data(edge_index=edge_index, edge_weight=edge_weight)
    logger.info('graph topics: %s', len(simedges))
    for (topic, graph) in sorted(simedges.items()):
        logger.info('Graph | %-15s %s', topic, tuple(graph.edge_index.size()))
    return simedges

def to_int_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

def extend_numeric_values(target: List[int], values):
    for value in values:
        parsed = to_int_or_none(value)
        if parsed is not None:
            target.append(parsed)

def infer_user_size(idx2u, u2idx=None, raw_id_mode: bool=False, rows: Optional[List[List]]=None, original_edges: Optional[list]=None):
    if not raw_id_mode and u2idx is not None:
        return len(u2idx)
    if isinstance(idx2u, dict):
        if not raw_id_mode:
            return len(idx2u)
        idx_values = list(idx2u.keys()) + list(idx2u.values())
    else:
        idx_values = list(idx2u)
    if raw_id_mode:
        numeric_values: List[int] = []
        extend_numeric_values(numeric_values, idx_values)
        if rows:
            extend_numeric_values(numeric_values, [row[1] for row in rows])
        if original_edges:
            for edge in original_edges:
                if len(edge) >= 2:
                    extend_numeric_values(numeric_values, [edge[0], edge[1]])
        if numeric_values:
            return max(numeric_values) + 1
        logger.warning('Could not infer numeric raw-id user_size; falling back to len(idx2u).')
        return len(idx2u)
    return len(idx_values)

def threshold_tag(value: float) -> str:
    text = f'{float(value):.4f}'.rstrip('0').rstrip('.')
    return text.replace('-', 'm').replace('.', 'p')

def limit_tag(value: int, prefix: str) -> str:
    value = int(value)
    if value <= 0:
        return f'{prefix}all'
    if value >= 1000000 and value % 1000000 == 0:
        return f'{prefix}{value // 1000000}m'
    if value >= 1000 and value % 1000 == 0:
        return f'{prefix}{value // 1000}k'
    return f'{prefix}{value}'

def graph_variant_suffix(args) -> str:
    return ''

def sanitize_topic_classifier_tag(value: str) -> str:
    value = os.path.splitext(os.path.basename(str(value)))[0]
    cleaned = []
    last_was_sep = False
    for char in value:
        if char.isalnum() or char in {'_', '-'}:
            cleaned.append(char)
            last_was_sep = False
        elif not last_was_sep:
            cleaned.append('_')
            last_was_sep = True
    tag = ''.join(cleaned).strip('_')
    if not tag:
        raise ValueError(f'Invalid topic classifier tag: {value!r}')
    return tag

def infer_topic_classifier_from_result_file(result_file: str) -> str:
    stem = os.path.splitext(os.path.basename(result_file))[0]
    for prefix in ['result_twitter_', 'result_weibo_']:
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    for (source_prefix, tag_prefix) in [('student_topic_', 'student_'), ('teacher_topic_', 'teacher_')]:
        if stem.startswith(source_prefix):
            stem = tag_prefix + stem[len(source_prefix):]
            break
    return sanitize_topic_classifier_tag(stem)

def same_path(left: str, right: str) -> bool:
    return os.path.normcase(os.path.normpath(left)) == os.path.normcase(os.path.normpath(right))

def resolve_result_file(args) -> str:
    result_file_by_topic_classifier = getattr(args, 'result_file_by_topic_classifier', {}) or {}
    if args.topic_classifier and args.topic_classifier in result_file_by_topic_classifier and same_path(args.result_file, args.default_result_file):
        return result_file_by_topic_classifier[args.topic_classifier]
    return args.result_file

def resolve_topic_classifier(args, result_file: str) -> str:
    if args.topic_classifier:
        return sanitize_topic_classifier_tag(args.topic_classifier)
    if same_path(result_file, args.default_result_file):
        return sanitize_topic_classifier_tag(args.default_topic_classifier)
    return infer_topic_classifier_from_result_file(result_file)

# IHDG construction arguments
def add_common_args(parser: argparse.ArgumentParser, dataset_dir: str, result_file: str, result_file_by_topic_classifier: Optional[Dict[str, str]]=None, default_topic_classifier: str='student_qwen05b'):
    result_file_by_topic_classifier = result_file_by_topic_classifier or {}
    if result_file_by_topic_classifier:
        classifier_help = ' Known: ' + ', '.join(sorted(result_file_by_topic_classifier))
    else:
        classifier_help = ''
    parser.add_argument('--semantic-threshold', type=float, default=0.0, help='Keep rows with top1_prob * (1 - entropy_norm) >= this value. The score fields are inferred from student_* or teacher_* by default.')
    parser.add_argument('--window-days', type=int, default=DEFAULT_WINDOW_DAYS)
    parser.add_argument('--min-edges', type=int, default=10)
    parser.add_argument('--max-neighbors-per-event', type=int, default=None, help='For each message, connect to at most this many later same-topic messages within the time window. Omit or use <=0 for no limit.')
    parser.add_argument('--random-seed', type=int, default=42)
    parser.add_argument('--dataset-dir', type=str, default=dataset_dir)
    parser.add_argument('--result-file', type=str, default=result_file)
    parser.add_argument('--topic-classifier', type=str, default=None, help=f'Topic classifier tag used to select a known result file and output directory. If omitted, non-default result files are tagged from the filename.{classifier_help}')
    parser.add_argument('--topic-field', type=str, default=None, help='Explicit topic label field in the result jsonl. Default: auto-detect student_topic/teacher_topic/topic.')
    parser.add_argument('--score-prefix', type=str, default=None, help='Explicit score field prefix, e.g. student or teacher. Default: auto-detect.')
    parser.add_argument('--u2idx-file', type=str, default=None)
    parser.add_argument('--idx2u-file', type=str, default=None)
    parser.add_argument('--edges-file', type=str, default=None)
    parser.add_argument('--output-file', type=str, default=None)
    parser.add_argument('--user-size', type=int, default=None)
    parser.set_defaults(default_result_file=result_file, default_topic_classifier=default_topic_classifier, result_file_by_topic_classifier=result_file_by_topic_classifier)
    return parser

def run_student_topic_preprocess(args, graph_prefix: str, map_users: bool, raw_id_user_size: bool):
    # Random seed control
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    args.result_file = resolve_result_file(args)
    topic_classifier = resolve_topic_classifier(args, args.result_file)
    topic_dir = os.path.join(args.dataset_dir, f'topic_{topic_classifier}')
    u2idx_file = args.u2idx_file or os.path.join(args.dataset_dir, 'u2idx.data')
    idx2u_file = args.idx2u_file or os.path.join(args.dataset_dir, 'idx2u.data')
    edges_file = args.edges_file or os.path.join(args.dataset_dir, 'edges.data')
    output_file = args.output_file or os.path.join(topic_dir, f'{graph_prefix}_student_topic_graph_score{threshold_tag(args.semantic_threshold)}_windowsize{args.window_days}{graph_variant_suffix(args)}.data')
    logger.info('Result file: %s', args.result_file)
    logger.info('topic_classifier: %s', topic_classifier)
    logger.info('Output file: %s', output_file)
    logger.info('semantic_threshold: %.6f', args.semantic_threshold)
    logger.info('topic_field: %s', args.topic_field)
    logger.info('score_prefix: %s', args.score_prefix)
    logger.info('random_seed: %s', args.random_seed)
    logger.info('map_users: %s', map_users)
    logger.info('max_neighbors_per_event: %s', args.max_neighbors_per_event)
    rows = parse_student_topic_results(args.result_file, args.semantic_threshold, topic_field=args.topic_field, score_prefix=args.score_prefix)
    u2idx = load_pickle(u2idx_file) if map_users else None
    idx2u = load_pickle(idx2u_file)
    original_edges = load_pickle(edges_file)
    user_size = args.user_size or infer_user_size(idx2u, u2idx, raw_id_mode=raw_id_user_size, rows=rows, original_edges=original_edges)
    logger.info('user_size: %s', user_size)
    time_distance = 3600 * 24 * args.window_days
    interest_cascades = generate_interest_cascades(rows)
    simedges = generate_interest_simedges(interest_cascades, time_distance=time_distance, min_edges=args.min_edges, u2idx=u2idx, max_neighbors_per_event=args.max_neighbors_per_event)
    graph_d = convert_to_graph(simedges, user_size=user_size, original_edges=original_edges)
    save_pickle(graph_d, output_file)
    print('The file has saved.')
