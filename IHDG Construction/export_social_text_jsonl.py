from __future__ import annotations
import argparse
import json
import os
import pickle


# Social text export
def parse_args():
    package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    parser = argparse.ArgumentParser(description='Export flat social-text JSONL files from training cascades.')
    parser.add_argument('--data-root', type=str, default=os.path.join(package_root, 'data'))
    parser.add_argument('--output-root', type=str, default=package_root)
    return parser.parse_args()


def to_plain(value):
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, int):
        return int(value)
    return value


# Training cascade text extraction
def export_dataset(data_root, output_root, dataset_name, output_name):
    data_path = os.path.join(data_root, dataset_name, 'train.data')
    with open(data_path, 'rb') as f:
        cascades = pickle.load(f)
    output_path = os.path.join(output_root, output_name)
    count = 0
    with open(output_path, 'w', encoding='utf-8') as f:
        for cascade_id, cascade in cascades.items():
            users = list(cascade.get('user', []))
            timestamps = list(cascade.get('ts', []))
            labels = list(cascade.get('label', [])) if 'label' in cascade else [None] * len(users)
            texts = list(cascade.get('word') if 'word' in cascade else cascade.get('content', []))
            length = min(len(users), len(timestamps), len(labels), len(texts))
            for position in range(length):
                text = texts[position]
                if isinstance(text, (list, tuple)):
                    text = ' '.join(str(token) for token in text)
                row = {
                    'cascade_id': str(cascade_id),
                    'position': position,
                    'id': to_plain(users[position]),
                    'ts': int(timestamps[position]),
                    'text': str(text),
                    'label': to_plain(labels[position]),
                }
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                count += 1
    return output_path, count


def main():
    args = parse_args()
    os.makedirs(args.output_root, exist_ok=True)
    outputs = [
        export_dataset(args.data_root, args.output_root, 'Twitter-Huangxin', 'result_twitter.jsonl'),
        export_dataset(args.data_root, args.output_root, 'Weibo-Aminer', 'result_weibo.jsonl'),
    ]
    for output_path, count in outputs:
        print(f'{output_path}\t{count}', flush=True)


if __name__ == '__main__':
    main()
