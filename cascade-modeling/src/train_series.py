from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from src.data_loader import DataConstruct
from src.maic_model import HeterEdgeGATNetwork
from utils.Constants import EOS, PAD
from utils.log import logger
from utils.metric import compute_metrics
from utils.Optim import ScheduledOptim
from utils.Patience import EarlyStopping
from utils.utils import DATA_ROOTPATH, load_model, load_pickle, save_model


# MAIC cascade-model training
def parse_args():
    parser = argparse.ArgumentParser(description="Train MAIC for next-participant cascade prediction.")
    parser.add_argument("--tensorboard-log", type=str, default="maic")
    parser.add_argument("--dataset", type=str, default="Twitter-Huangxin", choices=["Weibo-Aminer", "Twitter-Huangxin"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tmax", type=int, default=120)
    parser.add_argument("--n-interval", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--attn-dropout", type=float, default=0.0)
    parser.add_argument("--hidden-units", type=str, default="16,16")
    parser.add_argument("--heads", type=str, default="4,4")
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-warmup-steps", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--check-point", type=int, default=10)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoint")
    parser.add_argument("--gpu", type=str, default="cuda:0")
    parser.add_argument("--graph-topk", type=int, default=14)
    parser.add_argument("--window-size", type=int, default=7)
    parser.add_argument("--sparsity", type=int, default=100)
    parser.add_argument("--topic-graph-file", type=str, default=None)
    parser.add_argument("--agent-normalizer", choices=["softmax", "sparsemax"], default="sparsemax")
    parser.add_argument("--agent-gate-bias", type=float, default=-4.0)
    parser.add_argument("--agent-feedback-gate-bias", type=float, default=-4.0)
    parser.add_argument("--ihdg-time-decay-init", type=float, default=0.5)
    args = parser.parse_args()
    args.cuda = torch.cuda.is_available()
    return args


def get_cascade_criterion(user_size):
    weight = torch.ones(user_size)
    weight[PAD] = 0
    weight[EOS] = 0
    return torch.nn.CrossEntropyLoss(weight)


def get_performance(criterion, pred_cascade, gold_cascade):
    gold_cascade = gold_cascade.contiguous().view(-1)
    pred_cascade[pred_cascade == -float("inf")] = 0
    pred_cascade = pred_cascade.view(gold_cascade.size(0), -1)
    loss = criterion(pred_cascade, gold_cascade)
    pred_cascade = pred_cascade.max(1)[1]
    n_correct = pred_cascade.data.eq(gold_cascade.data)
    n_correct = n_correct.masked_select((gold_cascade.ne(PAD) * gold_cascade.ne(EOS)).data).sum().float()
    return loss, n_correct


def get_scores(pred_cascade, gold_cascade, k_list):
    gold_cascade = gold_cascade.contiguous().view(-1)
    pred_cascade = pred_cascade.view(gold_cascade.size(0), -1)
    return compute_metrics(pred_cascade.detach().cpu().numpy(), gold_cascade.detach().cpu().numpy(), k_list)


def resolve_topic_graph_path(args, dataset_dirpath):
    if args.topic_graph_file:
        path = args.topic_graph_file
        if not os.path.isabs(path):
            path = os.path.join(dataset_dirpath, path)
        return path
    prefix = "wb" if args.dataset == "Weibo-Aminer" else "tw"
    filename = f"{prefix}_student_topic_graph_score0p2_windowsize{args.window_size}.data"
    return os.path.join(dataset_dirpath, "topic_student_qwen05b", filename)


def move_batch(batch, args):
    cas_users, cas_tss, cas_intervals, cas_classids, cas_idx, tgt_len = batch
    if args.cuda:
        cas_users = cas_users.to(args.gpu)
        cas_intervals = cas_intervals.to(args.gpu)
    return cas_users, cas_intervals, cas_classids


def run_model(batch, data, model, args):
    cas_users, cas_intervals, cas_classids = move_batch(batch, args)
    pred_cascade = model(cas_users, cas_intervals, cas_classids, data["hedge_graphs"], feats=data["feat"])
    return pred_cascade, cas_users[:, 1:]


def train_epoch(epoch_i, data, model, optimizer, loss_func, writer, args):
    model.train()
    loss, correct, total = 0.0, 0.0, 0.0
    for batch in data["batch"]:
        optimizer.zero_grad()
        pred_cascade, gold_cascade = run_model(batch, data, model, args)
        loss_batch, n_correct = get_performance(loss_func, pred_cascade, gold_cascade)
        loss_batch.backward()
        optimizer.step()
        if hasattr(optimizer, "update_learning_rate"):
            optimizer.update_learning_rate()
        n_words = (gold_cascade.ne(PAD) * gold_cascade.ne(EOS)).data.sum().float()
        loss += loss_batch.item()
        correct += n_correct.item()
        total += n_words
    writer.add_scalar("train_loss", loss / total, epoch_i + 1)
    writer.add_scalar("train_acc", correct / total, epoch_i + 1)
    torch.cuda.empty_cache()
    return loss / total, correct / total


def evaluate(epoch_i, data, model, optimizer, loss_func, writer, args, k_list=(10, 50, 100), log_desc="valid", return_loss_acc=False):
    model.eval()
    loss, correct, total = 0.0, 0.0, 0.0
    scores = {"MRR": 0.0}
    for k in k_list:
        scores[f"hits@{k}"] = 0.0
        scores[f"map@{k}"] = 0.0
    with torch.no_grad():
        for batch in data["batch"]:
            pred_cascade, gold_cascade = run_model(batch, data, model, args)
            loss_batch, n_correct = get_performance(loss_func, pred_cascade, gold_cascade)
            n_words = (gold_cascade.ne(PAD) * gold_cascade.ne(EOS)).data.sum().float()
            loss += loss_batch.item()
            correct += n_correct.item()
            total += n_words
            scores_batch = get_scores(pred_cascade, gold_cascade, k_list)
            scores["MRR"] += scores_batch["MRR"] * n_words
            for k in k_list:
                scores[f"hits@{k}"] += scores_batch[f"hits@{k}"] * n_words
                scores[f"map@{k}"] += scores_batch[f"map@{k}"] * n_words
    model.train()
    scores["MRR"] /= total
    for k in k_list:
        scores[f"hits@{k}"] /= total
        scores[f"map@{k}"] /= total
    loss_avg = loss / total
    acc_avg = correct / total
    writer.add_scalar(f"{log_desc}_loss", loss_avg, epoch_i + 1)
    writer.add_scalar(f"{log_desc}_acc", acc_avg, epoch_i + 1)
    writer.add_scalar(f"{log_desc}_mrr", scores["MRR"], epoch_i + 1)
    for k in k_list:
        writer.add_scalar(f"{log_desc}_hits@{k}", scores[f"hits@{k}"], epoch_i + 1)
        writer.add_scalar(f"{log_desc}_map@{k}", scores[f"map@{k}"], epoch_i + 1)
    torch.cuda.empty_cache()
    if return_loss_acc:
        return scores, loss_avg, acc_avg
    return scores


# IHDG private observations
def build_data(args):
    dataset_dirpath = os.path.join(DATA_ROOTPATH, args.dataset)
    if args.dataset == "Twitter-Huangxin":
        sub10000_dirpath = os.path.join(dataset_dirpath, "sub10000")
        if os.path.isdir(sub10000_dirpath):
            dataset_dirpath = sub10000_dirpath
    train_data = DataConstruct(dataset_dirpath, args.batch_size, args.seed, args.tmax, args.n_interval, None, 0, args.sparsity, load_dict=True)
    valid_data = DataConstruct(dataset_dirpath, args.batch_size, args.seed, args.tmax, args.n_interval, None, 1, args.sparsity, load_dict=True)
    test_data = DataConstruct(dataset_dirpath, args.batch_size, args.seed, args.tmax, args.n_interval, None, 2, args.sparsity, load_dict=True)
    datasets = ({"batch": train_data, "feat": None}, {"batch": valid_data, "feat": None}, {"batch": test_data, "feat": None})
    topic_graph_path = resolve_topic_graph_path(args, dataset_dirpath)
    logger.info("loading topic graph from %s", topic_graph_path)
    classid2simmat = load_pickle(topic_graph_path)
    effective_topk = min(len(classid2simmat), args.graph_topk)
    if effective_topk <= 0:
        raise ValueError(f"No topic graphs are available in {topic_graph_path}")
    classid2len = {k: v.edge_index.size(1) for k, v in classid2simmat.items()}
    selected_classids = sorted(classid2len, key=classid2len.get, reverse=True)[:effective_topk]
    hedge_graphs = [classid2simmat[k] for k in selected_classids]
    if args.cuda:
        hedge_graphs = [graph.to(args.gpu) for graph in hedge_graphs]
    for data in datasets:
        data["hedge_graphs"] = hedge_graphs
    return dataset_dirpath, train_data.user_size, datasets, effective_topk


# Residual coordinator with feedback
def build_model(args, user_size, n_adj):
    n_units = [int(x) for x in args.hidden_units.split(",")]
    n_heads = [int(x) for x in args.heads.split(",")]
    return HeterEdgeGATNetwork(user_size=user_size, n_feat=n_units[0] * n_heads[0], n_adj=n_adj, num_interval=args.n_interval, n_comp=None, n_units=n_units, n_heads=n_heads, attn_dropout=args.attn_dropout, dropout=args.dropout, use_gat=True, use_time_decay=True, use_topic_selection=False, random_feat_dim=None, agent_fusion="residual_router", agent_gate_type="scalar", agent_gate_bias=args.agent_gate_bias, agent_normalizer=args.agent_normalizer, agent_feedback="residual", agent_feedback_context="residual_router", agent_feedback_gate_bias=args.agent_feedback_gate_bias, use_ihdg_edge_weight=False, ihdg_gat_stack_mode="parallel", ihdg_time_decay_mode="relative", ihdg_time_decay_init=args.ihdg_time_decay_init, decoder_type="linear")


def main():
    args = parse_args()
    logger.info(f"Args: {args}")
    # Random seed control
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed_all(args.seed)
    dataset_dirpath, user_size, (train_d, valid_d, test_d), n_adj = build_data(args)
    model = build_model(args, user_size, n_adj)
    loss_func = get_cascade_criterion(user_size)
    optimizer = ScheduledOptim(optim.Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9), args.d_model, args.n_warmup_steps)
    patience = EarlyStopping(patience=args.patience)
    if args.cuda:
        model = model.to(args.gpu)
        loss_func = loss_func.to(args.gpu)
    tensorboard_log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tensorboard-series", f"tensorboard_{args.tensorboard_log}_epochs{args.epochs}")
    os.makedirs(tensorboard_log_dir, exist_ok=True)
    shutil.rmtree(tensorboard_log_dir)
    writer = SummaryWriter(tensorboard_log_dir)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(args.checkpoint_dir, f"ckpt_model_{args.tensorboard_log}_best.pkl")
    best_valid_loss = None
    best_valid_acc = None
    started = time.time()
    last_epoch = -1
    for epoch_i in range(args.epochs):
        last_epoch = epoch_i
        epoch_start = time.time()
        train_loss, train_acc = train_epoch(epoch_i, train_d, model, optimizer, loss_func, writer, args)
        logger.info("training epoch=%d loss=%.6f acc=%.6f minutes=%.3f", epoch_i, train_loss, train_acc, (time.time() - epoch_start) / 60)
        if (epoch_i + 1) % args.check_point == 0:
            _, valid_loss, valid_acc = evaluate(epoch_i, valid_d, model, optimizer, loss_func, writer, args, log_desc="valid", return_loss_acc=True)
            valid_loss_value = float(valid_loss.detach().cpu().item() if torch.is_tensor(valid_loss) else valid_loss)
            valid_acc_value = float(valid_acc.detach().cpu().item() if torch.is_tensor(valid_acc) else valid_acc)
            is_best = best_valid_loss is None or valid_loss_value < best_valid_loss or (valid_loss_value == best_valid_loss and valid_acc_value > best_valid_acc)
            if is_best:
                best_valid_loss = valid_loss_value
                best_valid_acc = valid_acc_value
                save_model(epoch_i, args, model, optimizer, filepath=best_checkpoint_path)
            if patience.step(valid_loss_value, valid_acc_value):
                break
    if best_valid_loss is None:
        save_model(last_epoch, args, model, optimizer, filepath=best_checkpoint_path)
    load_model(best_checkpoint_path, model)
    scores = evaluate(last_epoch, test_d, model, optimizer, loss_func, writer, args, log_desc="test")
    logger.info("final test scores: %s", " ".join([f"{k}:{v:.6f}" for k, v in scores.items()]))
    logger.info("total minutes: %.3f", (time.time() - started) / 60)


if __name__ == "__main__":
    main()
