import os
import json
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict

class TeacherScorer:

    def __init__(self, model_path: str, device: str=None):
        os.environ.setdefault('HF_HOME', '/mnt/sda/ppx/huggingface')
        os.environ.setdefault('HUGGINGFACE_HUB_CACHE', '/mnt/sda/ppx/huggingface/hub')
        os.environ.setdefault('TRANSFORMERS_CACHE', '/mnt/sda/ppx/huggingface/hub')
        os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        if device is None:
            self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        else:
            try:
                self.device = torch.device(device)
            except Exception:
                self.device = torch.device('cpu')
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        torch_dtype = torch.bfloat16 if self.device.type.startswith('cuda') and torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch_dtype, device_map=None, local_files_only=True, trust_remote_code=True)
        try:
            self.model.to(self.device)
        except Exception:
            self.model.to(torch.device('cpu'))
        self.model.eval()

    @property
    def model_device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def compute_label_score(self, prompt: str, label: str) -> float:
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        label_text = ' ' + label
        label_ids = self.tokenizer.encode(label_text, add_special_tokens=False)
        full_ids = prompt_ids + label_ids
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.model_device)
        outputs = self.model(input_ids=input_ids)
        logits = outputs.logits
        label_start = len(prompt_ids)
        label_log_probs = []
        for pos in range(label_start, len(full_ids)):
            token_id = full_ids[pos]
            prev_pos = pos - 1
            token_logits = logits[0, prev_pos, :]
            token_log_probs = F.log_softmax(token_logits, dim=-1)
            label_log_prob = token_log_probs[token_id].item()
            label_log_probs.append(label_log_prob)
        avg_log_prob = sum(label_log_probs) / max(len(label_log_probs), 1)
        return avg_log_prob

    @torch.no_grad()
    def teacher_distributions_batch(self, titles: List[str], labels: List[str], temperature: float=1.0, pair_batch_size: int=16):
        if not titles:
            empty = np.zeros((0, len(labels)), dtype=np.float32)
            return ([], empty)
        encoded_pairs = []
        for (title_idx, title) in enumerate(titles):
            prompt = self.build_score_prompt(title, labels)
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            for (label_idx, label) in enumerate(labels):
                label_ids = self.tokenizer.encode(' ' + label, add_special_tokens=False)
                encoded_pairs.append({'title_idx': title_idx, 'label_idx': label_idx, 'prompt_len': len(prompt_ids), 'label_len': len(label_ids), 'input_ids': prompt_ids + label_ids})
        scores = np.full((len(titles), len(labels)), -np.inf, dtype=np.float64)
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        pair_batch_size = max(1, int(pair_batch_size))
        for start in range(0, len(encoded_pairs), pair_batch_size):
            batch = encoded_pairs[start:start + pair_batch_size]
            max_len = max((len(x['input_ids']) for x in batch))
            input_rows = []
            attention_rows = []
            for item in batch:
                ids = item['input_ids']
                pad_len = max_len - len(ids)
                input_rows.append(ids + [pad_token_id] * pad_len)
                attention_rows.append([1] * len(ids) + [0] * pad_len)
            input_ids = torch.tensor(input_rows, dtype=torch.long, device=self.model_device)
            attention_mask = torch.tensor(attention_rows, dtype=torch.long, device=self.model_device)
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            for (row_idx, item) in enumerate(batch):
                prompt_len = item['prompt_len']
                label_len = item['label_len']
                full_ids = item['input_ids']
                token_log_probs = []
                for pos in range(prompt_len, prompt_len + label_len):
                    token_id = full_ids[pos]
                    prev_pos = pos - 1
                    log_probs = F.log_softmax(logits[row_idx, prev_pos, :], dim=-1)
                    token_log_probs.append(float(log_probs[token_id].item()))
                scores[item['title_idx'], item['label_idx']] = sum(token_log_probs) / max(len(token_log_probs), 1)
            del input_ids, attention_mask, outputs, logits
        scaled = scores / temperature
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs = probs / probs.sum(axis=1, keepdims=True)
        probs = probs.astype('float32')
        distributions = [{label: float(probs[row_idx, label_idx]) for (label_idx, label) in enumerate(labels)} for row_idx in range(len(titles))]
        return (distributions, probs)

    @torch.no_grad()
    def teacher_distribution(self, title: str, labels: List[str], temperature: float=1.0) -> Dict[str, float]:
        (distributions, probs) = self.teacher_distributions_batch([title], labels, temperature=temperature, pair_batch_size=len(labels))
        return (distributions[0], probs[0])

    @staticmethod
    def build_score_prompt(title: str, labels: List[str]) -> str:
        label_list_str = ', '.join(labels)
        return f'You are a news topic classifier.\nGiven the following Chinese news title, choose the most appropriate topic.\n\nCandidate topics: {label_list_str}\nTitle: {title}\nCategory:'

    def label_dataset(self, input_jsonl: str, output_jsonl: str, labels: List[str], temperature: float=1.0, batch_size: int=16):
        data = []
        with open(input_jsonl, 'r', encoding='utf-8') as f:
            for line in f:
                data.append(json.loads(line))
        N = len(data)
        num_labels = len(labels)
        soft_label_matrix = np.zeros((N, num_labels), dtype=np.float32)
        meta_list = []
        with open(output_jsonl, 'w', encoding='utf-8') as fout:
            for start in tqdm(range(0, N, batch_size), desc='Teacher labeling'):
                batch = data[start:start + batch_size]
                titles = [item.get('text') for item in batch]
                (dists, vecs) = self.teacher_distributions_batch(titles, labels, temperature=temperature, pair_batch_size=batch_size)
                soft_label_matrix[start:start + len(batch)] = vecs
                for (offset, item) in enumerate(batch):
                    idx = start + offset
                    title = item.get('text')
                    dist = dists[offset]
                    item['soft_label'] = {label: float(dist[label]) for label in labels}
                    fout.write(json.dumps(item, ensure_ascii=False) + '\n')
                    meta_list.append({'index': idx, 'text': title, 'label': item.get('label'), 'label_name': item.get('label_name')})
        np.save(output_jsonl.replace('.jsonl', '.npy'), soft_label_matrix)
        with open(output_jsonl.replace('.jsonl', '_labels.json'), 'w', encoding='utf-8') as f:
            json.dump(labels, f, ensure_ascii=False, indent=2)
        with open(output_jsonl.replace('.jsonl', '_meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta_list, f, ensure_ascii=False, indent=2)
        return output_jsonl
