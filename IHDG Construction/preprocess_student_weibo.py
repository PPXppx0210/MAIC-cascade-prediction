import argparse
import os
from preprocess_student_topic_common import DEFAULT_DATA_ROOT, TOPICGPT_ROOT, add_common_args, run_student_topic_preprocess
DATASET_NAME = 'Weibo-Aminer'
GRAPH_PREFIX = 'wb'
DEFAULT_RESULT_FILE = os.path.join(TOPICGPT_ROOT, 'result_weibo_student_topic_qwen05b_oneshot_dkd.jsonl')
DEFAULT_TOPIC_CLASSIFIER = 'student_qwen05b'
RESULT_FILE_BY_TOPIC_CLASSIFIER = {'student_qwen05b_distill_lora_teacher_oneshot_dkd': DEFAULT_RESULT_FILE}

def build_parser():
    dataset_dir = os.path.join(DEFAULT_DATA_ROOT, DATASET_NAME)
    parser = argparse.ArgumentParser(description='Build Weibo topic diffusion graphs directly from distilled-student 15-topic predictions. No Wikipedia topic-to-interest mapping is used.')
    add_common_args(parser, dataset_dir=dataset_dir, result_file=DEFAULT_RESULT_FILE, result_file_by_topic_classifier=RESULT_FILE_BY_TOPIC_CLASSIFIER, default_topic_classifier=DEFAULT_TOPIC_CLASSIFIER)
    parser.add_argument('--no-map-users', action='store_true', help='Use result ids directly instead of mapping through u2idx. By default Weibo maps ids through u2idx.')
    return parser

def main():
    args = build_parser().parse_args()
    run_student_topic_preprocess(args, graph_prefix=GRAPH_PREFIX, map_users=not args.no_map_users, raw_id_user_size=args.no_map_users)
if __name__ == '__main__':
    main()

