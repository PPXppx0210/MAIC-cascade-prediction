import math
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch_geometric.utils import to_dense_adj

from utils.Constants import PAD

# Time-decay graph attention
class MultiHeadGraphAttention2(nn.Module):

    def __init__(self, n_head, feat, attn_dropout, bias=True, use_edge_weight=False, edge_bias_init=1.0):
        super(MultiHeadGraphAttention2, self).__init__()
        self.dropout = attn_dropout
        self.feat = feat
        self.n_head = n_head
        self.scaling: float = feat ** (-0.5)
        self.use_edge_weight = use_edge_weight
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.in_proj_weight = nn.Parameter(torch.empty(n_head, feat, 2 * feat))
        if use_edge_weight:
            self.edge_bias_scale = nn.Parameter(torch.full((n_head,), float(edge_bias_init)))
        else:
            self.register_parameter('edge_bias_scale', None)
        if bias:
            self.in_proj_bias = nn.Parameter(torch.empty(n_head, 2 * feat))
        else:
            self.register_parameter('in_proj_bias', None)
        self._reset_parameters()

    def _reset_parameters(self):
        for i in range(self.n_head):
            init.xavier_uniform_(self.in_proj_weight[i, :, self.feat * 0:self.feat * 1])
            init.xavier_uniform_(self.in_proj_weight[i, :, self.feat * 1:self.feat * 2])
        if self.in_proj_bias is not None:
            init.constant_(self.in_proj_bias, 0.0)

    def _in_proj_qkv(self, input: torch.Tensor):
        (bs, n, n_head) = input.size()[:3]
        input = input.contiguous().view(bs * n, n_head, -1).transpose(0, 1)
        output = torch.matmul(input, self.in_proj_weight)
        if self.in_proj_bias is not None:
            output += self.in_proj_bias.unsqueeze(1)
        output = output.transpose(0, 1).contiguous().view(bs, n, n_head, -1).transpose(1, 2).contiguous().view(bs * n_head, n, -1)
        return output.chunk(2, dim=-1)

    def forward(self, query: torch.Tensor, adj: torch.Tensor=None, edge_weight: torch.Tensor=None, time_bias: torch.Tensor=None, decay_emb: torch.Tensor=None, pad_mask: torch.Tensor=None):
        (bs, n, n_head) = query.size()[:3]
        v = query
        (q, k) = self._in_proj_qkv(query)
        q = q * self.scaling
        attn_output_weights = torch.bmm(q, k.transpose(1, 2))
        attn_output_weights = self.leaky_relu(attn_output_weights)
        if self.use_edge_weight and edge_weight is not None:
            edge_prior = torch.log1p(torch.clamp(edge_weight.float(), min=0.0))
            if adj is not None:
                edge_prior = edge_prior.masked_fill(~adj.bool(), 0.0)
            edge_prior = edge_prior / edge_prior.amax(dim=-1, keepdim=True).clamp_min(1e-06)
            edge_prior = edge_prior.unsqueeze(1) * self.edge_bias_scale.view(1, n_head, 1, 1)
            attn_output_weights = attn_output_weights + edge_prior.reshape(bs * n_head, n, n).to(attn_output_weights.dtype)
        if time_bias is not None:
            if time_bias.dim() == 3:
                time_bias = time_bias.unsqueeze(1).expand(-1, n_head, -1, -1)
            attn_output_weights = attn_output_weights + time_bias.reshape(bs * n_head, n, n).to(attn_output_weights.dtype)
        if adj is not None:
            attn_output_weights = attn_output_weights.view(bs, n_head, n, n).masked_fill(~adj.bool().unsqueeze(1), float('-inf')).view(bs * n_head, n, n)
        if decay_emb is not None:
            decay_mask = torch.bmm(decay_emb.unsqueeze(2), decay_emb.unsqueeze(1))
            decay_mask = decay_mask.unsqueeze(1).expand(-1, n_head, -1, -1).reshape(bs * n_head, n, n)
            attn_output_weights += decay_mask
        if pad_mask is not None:
            attn_output_weights = attn_output_weights.view(bs, n_head, n, n).masked_fill(pad_mask, float('-inf')).view(bs * n_head, n, n)
        attn_output_weights = attn_output_weights.view(bs, n_head, n, n)
        all_inf = torch.isneginf(attn_output_weights).all(dim=-1, keepdim=True)
        if all_inf.any():
            eye = torch.eye(n, dtype=torch.bool, device=attn_output_weights.device).view(1, 1, n, n)
            attn_output_weights = attn_output_weights.masked_fill(all_inf.expand(-1, -1, -1, n), 0.0)
            attn_output_weights = attn_output_weights.masked_fill(all_inf.expand(-1, -1, -1, n) & ~eye, float('-inf'))
        attn_output_weights = attn_output_weights.view(bs * n_head, n, n)
        attn_output_weights = F.softmax(attn_output_weights.float(), dim=-1, dtype=torch.float32 if attn_output_weights.dtype == torch.float16 else attn_output_weights.dtype)
        attn_output_weights = F.dropout(attn_output_weights, p=self.dropout, training=self.training)
        attn_output = torch.bmm(attn_output_weights, v.transpose(1, 2).contiguous().view(bs * n_head, n, -1)).view(bs, n_head, n, -1).transpose(1, 2)
        return attn_output.contiguous().view(bs, n, -1)

class AdditiveAttention(nn.Module):

    def __init__(self, d, d1, d2) -> None:
        super().__init__()
        self.tanh = nn.Tanh()
        self.softmax = nn.Softmax(dim=-1)
        self.w1 = nn.Linear(in_features=d, out_features=d2, bias=False)
        self.w2 = nn.Linear(in_features=d1, out_features=d2, bias=False)
        self.m = nn.Linear(in_features=d2, out_features=1, bias=False)

    def forward(self, feature: torch.Tensor, type_aware_emb: torch.Tensor):
        (_, nb_node_kind, _) = type_aware_emb.shape
        feature = feature.unsqueeze(-2).repeat(1, nb_node_kind, 1)
        q = self.tanh(self.w1(feature) + self.w2(type_aware_emb))
        q = self.m(q)
        beta = self.softmax(q.squeeze(-1))
        type_fusion_emb = torch.bmm(beta.unsqueeze(-2), type_aware_emb)
        return type_fusion_emb

class TransformerBlock(nn.Module):

    def __init__(self, input_size, d_k=64, d_v=64, n_heads=2, is_layer_norm=True, attn_dropout=0.3):
        super(TransformerBlock, self).__init__()
        self.n_heads = n_heads
        self.d_k = d_k if d_k is not None else input_size
        self.d_v = d_v if d_v is not None else input_size
        self.is_layer_norm = is_layer_norm
        if is_layer_norm:
            self.layer_morm = nn.LayerNorm(normalized_shape=input_size)
        self.W_q = nn.Parameter(torch.Tensor(input_size, n_heads * d_k))
        self.W_k = nn.Parameter(torch.Tensor(input_size, n_heads * d_k))
        self.W_v = nn.Parameter(torch.Tensor(input_size, n_heads * d_v))
        self.W_o = nn.Parameter(torch.Tensor(d_v * n_heads, input_size))
        self.linear1 = nn.Linear(input_size, input_size)
        self.linear2 = nn.Linear(input_size, input_size)
        self.linear3 = nn.Linear(input_size * 2, input_size)
        self.dropout = nn.Dropout(attn_dropout)
        self.__init_weights__()
        print(self)

    def __init_weights__(self):
        init.xavier_normal_(self.W_q)
        init.xavier_normal_(self.W_k)
        init.xavier_normal_(self.W_v)
        init.xavier_normal_(self.W_o)
        init.xavier_normal_(self.linear1.weight)
        init.xavier_normal_(self.linear2.weight)
        init.xavier_normal_(self.linear3.weight)

    def FFN(self, X):
        output = self.linear2(F.relu(self.linear1(X)))
        output = self.dropout(output)
        return output

    def scaled_dot_product_attention(self, Q, K, V, mask, episilon=1e-06):
        temperature = self.d_k ** 0.5
        Q_K = torch.einsum('bqd,bkd->bqk', Q, K) / (temperature + episilon)
        if mask is not None:
            pad_mask = mask.unsqueeze(dim=-1).expand(-1, -1, K.size(1))
            mask = torch.triu(torch.ones(pad_mask.size()), diagonal=0).bool().to(pad_mask.device)
            mask_ = mask + pad_mask
            Q_K = Q_K.masked_fill(mask_, -2 ** 32 + 1)
        Q_K_score = F.softmax(Q_K, dim=-1)
        Q_K_score = self.dropout(Q_K_score)
        V_att = Q_K_score.bmm(V)
        return V_att

    def multi_head_attention(self, Q, K, V, mask):
        (bsz, q_len, _) = Q.size()
        (bsz, k_len, _) = K.size()
        (bsz, v_len, _) = V.size()
        Q_ = Q.matmul(self.W_q).view(bsz, q_len, self.n_heads, self.d_k)
        K_ = K.matmul(self.W_k).view(bsz, k_len, self.n_heads, self.d_k)
        V_ = V.matmul(self.W_v).view(bsz, v_len, self.n_heads, self.d_v)
        Q_ = Q_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, q_len, self.d_k)
        K_ = K_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, q_len, self.d_k)
        V_ = V_.permute(0, 2, 1, 3).contiguous().view(bsz * self.n_heads, q_len, self.d_v)
        if mask is not None:
            mask = mask.unsqueeze(dim=1).expand(-1, self.n_heads, -1)
            mask = mask.reshape(-1, mask.size(-1))
        V_att = self.scaled_dot_product_attention(Q_, K_, V_, mask)
        V_att = V_att.view(bsz, self.n_heads, q_len, self.d_v)
        V_att = V_att.permute(0, 2, 1, 3).contiguous().view(bsz, q_len, self.n_heads * self.d_v)
        output = self.dropout(V_att.matmul(self.W_o))
        return output

    def forward(self, Q, K, V, mask=None):
        V_att = self.multi_head_attention(Q, K, V, mask)
        fusion_gate = torch.sigmoid(self.linear3(torch.cat([Q, V_att], dim=-1)))
        fusion = fusion_gate * V_att + (1 - fusion_gate) * Q
        if self.is_layer_norm:
            X = self.layer_morm(fusion)
            output = self.layer_morm(self.FFN(X) + X)
        else:
            X = Q + V_att
            output = self.FFN(X) + X
        return output

def get_previous_user_mask(seq, user_size):
    assert seq.dim() == 2
    prev_shape = (seq.size(0), seq.size(1), seq.size(1))
    seqs = seq.repeat(1, 1, seq.size(1)).view(seq.size(0), seq.size(1), seq.size(1))
    previous_mask = np.tril(np.ones(prev_shape)).astype('float32')
    previous_mask = torch.from_numpy(previous_mask)
    if seq.is_cuda:
        previous_mask = previous_mask.to(seq.device)
    masked_seq = previous_mask * seqs.data.float()
    PAD_tmp = torch.zeros(seq.size(0), seq.size(1), 1)
    if seq.is_cuda:
        PAD_tmp = PAD_tmp.to(seq.device)
    masked_seq = torch.cat([masked_seq, PAD_tmp], dim=2)
    ans_tmp = torch.zeros(seq.size(0), seq.size(1), user_size)
    if seq.is_cuda:
        ans_tmp = ans_tmp.to(seq.device)
    masked_seq = ans_tmp.scatter_(2, masked_seq.long(), float('-inf'))
    return masked_seq

def sparsemax(logits: torch.Tensor, dim: int=-1):
    logits = logits - logits.max(dim=dim, keepdim=True).values
    zs = torch.sort(logits, dim=dim, descending=True).values
    range_shape = [1] * logits.dim()
    range_shape[dim] = logits.size(dim)
    k_range = torch.arange(1, logits.size(dim) + 1, device=logits.device, dtype=logits.dtype).view(range_shape)
    zs_cumsum = torch.cumsum(zs, dim=dim)
    is_gt = 1 + k_range * zs > zs_cumsum
    k = is_gt.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (zs_cumsum.gather(dim, k - 1) - 1) / k.to(logits.dtype)
    return torch.clamp(logits - tau, min=0.0)

def normalize_agent_scores(scores: torch.Tensor, dim: int=-1, normalizer: str='softmax'):
    if normalizer == 'softmax':
        return F.softmax(scores, dim=dim)
    if normalizer == 'sparsemax':
        return sparsemax(scores, dim=dim)
    raise ValueError('--agent-normalizer must be one of: softmax, sparsemax')

class GATNetwork2(nn.Module):

    def __init__(self, n_units, n_heads, attn_dropout, dropout, use_edge_weight=False, stack_mode='residual'):
        super(GATNetwork2, self).__init__()
        self.dropout = dropout
        self.n_units = n_units
        self.n_heads = n_heads
        self.stack_mode = stack_mode
        if self.stack_mode not in ('parallel', 'residual'):
            raise ValueError('ihdg_gat_stack_mode must be one of: parallel, residual')
        if self.stack_mode == 'residual':
            for layer_i in range(len(n_units) - 1):
                curr_dim = n_units[layer_i] * n_heads[layer_i]
                next_dim = n_units[layer_i + 1] * n_heads[layer_i + 1]
                if curr_dim != next_dim:
                    raise ValueError(f'residual IHDG-GAT requires adjacent layer dimensions to match; got layer {layer_i} dim {curr_dim} and layer {layer_i + 1} dim {next_dim}')
        (self.layer_stack, self.layernorm_stack) = self._build_layer_stack(n_units=n_units, n_heads=n_heads, attn_dropout=attn_dropout, use_edge_weight=use_edge_weight)

    def _build_layer_stack(self, n_units, n_heads, attn_dropout, use_edge_weight) -> Tuple[List[MultiHeadGraphAttention2], List[nn.LayerNorm]]:
        layer_stack = nn.ModuleList()
        layernorm_stack = nn.ModuleList()
        for (n_feat, n_head) in zip(n_units, n_heads):
            layer_stack.append(MultiHeadGraphAttention2(n_head=n_head, feat=n_feat, attn_dropout=attn_dropout, bias=True, use_edge_weight=use_edge_weight))
            layernorm_stack.append(nn.LayerNorm(n_feat * n_head))
        return (layer_stack, layernorm_stack)

    def forward(self, adj: torch.Tensor, seq_embs: torch.Tensor, time_decay_emb: torch.Tensor, pad_mask: torch.Tensor=None, edge_weight: torch.Tensor=None, time_bias: torch.Tensor=None):
        (bs, n) = seq_embs.size()[:2]
        current_seq_embs = seq_embs
        fusion_emb = [seq_embs.contiguous().view(bs, n, -1).unsqueeze(-1)]
        for (layer_i, gat_layer) in enumerate(self.layer_stack):
            emb = gat_layer(query=current_seq_embs, adj=adj, edge_weight=edge_weight, time_bias=time_bias, decay_emb=time_decay_emb, pad_mask=pad_mask)
            if torch.isnan(emb).any():
                print(f'NaN detected in layer {layer_i}!')
                print('Input stats:', current_seq_embs.min(), current_seq_embs.max())
                print('Adj stats:', adj.min(), adj.max())
                if edge_weight is not None:
                    print('Edge weight stats:', edge_weight.min(), edge_weight.max())
                raise ValueError('NaN in GAT layer output')
            if layer_i < len(self.layer_stack) - 1:
                emb = F.dropout(F.elu(emb), self.dropout, training=self.training)
            if self.stack_mode == 'residual':
                residual = current_seq_embs.contiguous().view(bs, n, -1)
                emb = self.layernorm_stack[layer_i](residual + emb)
                if layer_i < len(self.layer_stack) - 1:
                    next_heads = self.n_heads[layer_i + 1]
                    next_feat = self.n_units[layer_i + 1]
                    current_seq_embs = emb.contiguous().view(bs, n, next_heads, next_feat)
            fusion_emb.append(emb.unsqueeze(-1))
        fusion_emb = torch.mean(torch.cat(fusion_emb, dim=-1), dim=-1)
        return fusion_emb

class TimeAttention_New(nn.Module):

    def __init__(self, ninterval, nfeat, dropout=0.1):
        super(TimeAttention_New, self).__init__()
        self.time_embedding = nn.Embedding(ninterval, nfeat)
        init.xavier_normal_(self.time_embedding.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(self, cas_intervals, cas_embs, mask=None, episilon=1e-06):
        temperature = cas_embs.size(-1) ** 0.5 + episilon
        cas_interval_embs = self.time_embedding(cas_intervals)
        affine = torch.einsum('bqd,bkd->bqk', cas_embs, cas_interval_embs)
        score = affine / temperature
        pad_mask = mask.unsqueeze(dim=-1).expand(-1, -1, mask.size(1))
        mask = torch.triu(torch.ones(pad_mask.size()), diagonal=1).bool()
        if pad_mask.is_cuda:
            mask = mask.to(pad_mask.device)
        mask_ = mask + pad_mask
        score = score.masked_fill(mask_, -2 ** 32 + 1)
        alpha = F.softmax(score, dim=1)
        return alpha.bmm(cas_embs)

# Interest-agent router
class TopicAgentRouter(nn.Module):

    def __init__(self, query_dim, agent_dim, n_agents, dropout, agent_normalizer='softmax'):
        super(TopicAgentRouter, self).__init__()
        self.agent_normalizer = agent_normalizer
        self.query_proj = nn.Linear(query_dim, agent_dim)
        self.agent_id_emb = nn.Embedding(n_agents + 1, agent_dim)
        self.score_net = nn.Sequential(nn.Linear(agent_dim * 4, agent_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(agent_dim, 1))
        self.value_proj = nn.Linear(agent_dim, agent_dim)
        self.residual_gate = nn.Linear(agent_dim * 2, agent_dim)
        self.layer_norm = nn.LayerNorm(agent_dim)

    def forward(self, user_seq_embs: torch.Tensor, agent_seq_embs: torch.Tensor):
        (bs, ml, n_agents, agent_dim) = agent_seq_embs.size()
        query = self.query_proj(user_seq_embs)
        agent_ids = torch.arange(n_agents, device=agent_seq_embs.device).clamp(max=self.agent_id_emb.num_embeddings - 1)
        agent_ids = self.agent_id_emb(agent_ids).view(1, 1, n_agents, agent_dim)
        query_exp = query.unsqueeze(2).expand(-1, -1, n_agents, -1)
        agent_input = agent_seq_embs + agent_ids
        score_input = torch.cat([query_exp, agent_input, query_exp * agent_input, torch.abs(query_exp - agent_input)], dim=-1)
        scores = self.score_net(score_input).squeeze(-1)
        weights = normalize_agent_scores(scores, dim=-1, normalizer=self.agent_normalizer)
        values = self.value_proj(agent_seq_embs)
        fused = torch.sum(weights.unsqueeze(-1) * values, dim=2)
        gate = torch.sigmoid(self.residual_gate(torch.cat([query, fused], dim=-1)))
        fused = gate * fused + (1.0 - gate) * query
        return self.layer_norm(fused)

# Coordinator feedback
class CoordinatorFeedbackRefiner(nn.Module):

    def __init__(self, agent_dim, dropout, gate_bias=-4.0):
        super(CoordinatorFeedbackRefiner, self).__init__()
        self.update_net = nn.Sequential(nn.Linear(agent_dim * 4, agent_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(agent_dim, agent_dim))
        self.update_norm = nn.LayerNorm(agent_dim)
        self.gate_net = nn.Linear(agent_dim * 4, 1)
        nn.init.zeros_(self.gate_net.weight)
        nn.init.constant_(self.gate_net.bias, gate_bias)

    def forward(self, agent_seq_embs: torch.Tensor, global_context: torch.Tensor):
        (bs, ml, n_agents, agent_dim) = agent_seq_embs.size()
        context = global_context.unsqueeze(2).expand(bs, ml, n_agents, agent_dim)
        refine_input = torch.cat([agent_seq_embs, context, agent_seq_embs * context, torch.abs(agent_seq_embs - context)], dim=-1)
        residual = self.update_norm(self.update_net(refine_input))
        gate = torch.sigmoid(self.gate_net(refine_input))
        return agent_seq_embs + gate * residual

# MAIC model
class HeterEdgeGATNetwork(nn.Module):

    def __init__(self, user_size, n_feat, n_adj, num_interval, n_comp, n_units, n_heads, attn_dropout, dropout, instance_normalization=False, use_gat=True, use_time_decay=False, use_add_attn=False, use_topic_selection=True, random_feat_dim=None, agent_fusion='residual_router', agent_gate_type='scalar', agent_gate_bias=-4.0, agent_normalizer='softmax', agent_feedback='none', agent_feedback_context='static', agent_feedback_gate_bias=-4.0, use_ihdg_edge_weight=False, ihdg_gat_stack_mode='parallel', ihdg_time_decay_mode='learned_pair', ihdg_time_decay_init=0.5, decoder_type='linear'):
        super(HeterEdgeGATNetwork, self).__init__()
        self.n_heads = n_heads
        self.dropout = dropout
        self.inst_norm = instance_normalization
        self.user_size = user_size
        self.user_emb = nn.Embedding(self.user_size, n_feat, padding_idx=PAD)
        pos_emb_dim = 8
        self.pos_emb = nn.Embedding(1000, pos_emb_dim)
        last_dim = n_units[-1] if not use_gat else n_units[-1] * n_heads[-1]
        last_dim_with_pos = last_dim + pos_emb_dim
        if decoder_type not in ('linear', 'time_refine', 'global_local', 'low_rank'):
            raise ValueError('--decoder-type must be one of: linear, time_refine, global_local, low_rank')
        self.decoder_type = decoder_type
        self.time_attention = TimeAttention_New(ninterval=num_interval, nfeat=last_dim_with_pos)
        self.decoder_time_norm = nn.LayerNorm(last_dim_with_pos)
        self.decoder_attention = TransformerBlock(input_size=last_dim_with_pos, n_heads=8)
        self.fc_network = nn.Linear(last_dim_with_pos, user_size)
        if self.decoder_type == 'global_local':
            self.global_local_proj = nn.Linear(last_dim_with_pos * 2, last_dim_with_pos)
            self.global_local_norm = nn.LayerNorm(last_dim_with_pos)
        if self.decoder_type == 'low_rank':
            decoder_rank = min(64, last_dim_with_pos)
            self.low_rank_query = nn.Linear(last_dim_with_pos, decoder_rank, bias=False)
            self.low_rank_user_emb = nn.Embedding(user_size, decoder_rank, padding_idx=PAD)
            self.low_rank_bias = nn.Parameter(torch.zeros(user_size))
        self.graph_mlp = nn.Sequential(nn.Linear(last_dim, last_dim), nn.ReLU(), nn.Linear(last_dim, 1))
        self.agent_fusion = agent_fusion
        self.agent_gate_type = agent_gate_type
        self.agent_normalizer = agent_normalizer
        self.agent_feedback = agent_feedback
        self.agent_feedback_context = agent_feedback_context
        if self.agent_fusion not in ('mlp', 'router', 'residual_router', 'mean'):
            raise ValueError('--agent-fusion must be one of: mlp, router, residual_router, mean')
        if self.agent_gate_type not in ('vector', 'scalar'):
            raise ValueError('--agent-gate-type must be one of: vector, scalar')
        if self.agent_normalizer not in ('softmax', 'sparsemax'):
            raise ValueError('--agent-normalizer must be one of: softmax, sparsemax')
        if self.agent_feedback not in ('none', 'residual'):
            raise ValueError('--agent-feedback must be one of: none, residual')
        if self.agent_feedback_context not in ('static', 'router', 'residual_router', 'mean'):
            raise ValueError('--agent-feedback-context must be one of: static, router, residual_router, mean')
        if self.agent_fusion in ('router', 'residual_router') or self.agent_feedback_context in ('router', 'residual_router'):
            self.agent_router = TopicAgentRouter(query_dim=n_feat, agent_dim=last_dim, n_agents=n_adj, dropout=dropout, agent_normalizer=agent_normalizer)
        if self.agent_fusion == 'residual_router' or self.agent_feedback_context == 'residual_router':
            self.agent_residual_query_proj = nn.Linear(n_feat, last_dim)
            gate_out_dim = last_dim if self.agent_gate_type == 'vector' else 1
            self.agent_residual_gate = nn.Linear(last_dim * 3, gate_out_dim)
            nn.init.zeros_(self.agent_residual_gate.weight)
            nn.init.constant_(self.agent_residual_gate.bias, agent_gate_bias)
        if self.agent_feedback == 'residual':
            self.agent_feedback_refiner = CoordinatorFeedbackRefiner(agent_dim=last_dim, dropout=dropout, gate_bias=agent_feedback_gate_bias)
        self.init_weights()
        self.use_gat = use_gat
        self.use_ihdg_edge_weight = use_ihdg_edge_weight
        self.ihdg_gat_stack_mode = ihdg_gat_stack_mode
        self.ihdg_time_decay_mode = ihdg_time_decay_mode
        if self.ihdg_time_decay_mode not in ('learned_pair', 'relative', 'none'):
            raise ValueError('--ihdg-time-decay-mode must be one of: learned_pair, relative, none')
        if self.use_gat:
            self.heter_gat_network = nn.ModuleList([GATNetwork2(n_units, n_heads, attn_dropout, dropout, use_edge_weight=use_ihdg_edge_weight, stack_mode=ihdg_gat_stack_mode) for _ in range(n_adj)])
        else:
            self.heter_gat_network = nn.ModuleList([GCNNetwork(n_feat, n_units, dropout) for _ in range(n_adj)])
        self.use_time_decay = use_time_decay
        if self.use_time_decay and self.ihdg_time_decay_mode == 'learned_pair':
            self.time_decay_emb = nn.Embedding(num_interval, n_adj)
        if self.use_time_decay and self.ihdg_time_decay_mode == 'relative':
            self.time_decay_scale = nn.Parameter(torch.full((n_adj,), float(ihdg_time_decay_init)))
        self.use_add_attn = use_add_attn
        if self.use_add_attn:
            self.additive_attention = AdditiveAttention(d=n_feat, d1=last_dim, d2=last_dim)
        self.use_topic_selection = use_topic_selection
        self.use_random_feat = random_feat_dim is None
        if not self.use_random_feat:
            self.feat_fc_layer = nn.Linear(random_feat_dim, n_feat)

    def init_weights(self):
        init.xavier_normal_(self.fc_network.weight)
        if hasattr(self, 'global_local_proj'):
            init.xavier_normal_(self.global_local_proj.weight)
        if hasattr(self, 'low_rank_query'):
            init.xavier_normal_(self.low_rank_query.weight)
            init.xavier_normal_(self.low_rank_user_emb.weight)

    def causal_mean_context(self, seq_embs: torch.Tensor, pad_mask: torch.Tensor):
        valid = (~pad_mask).float().unsqueeze(-1)
        cumulative_sum = torch.cumsum(seq_embs * valid, dim=1)
        cumulative_count = torch.cumsum(valid, dim=1).clamp_min(1.0)
        return cumulative_sum / cumulative_count

    def decode_activation_logits(self, seq_embs: torch.Tensor, pad_mask: torch.Tensor):
        if self.decoder_type == 'global_local':
            global_context = self.causal_mean_context(seq_embs, pad_mask)
            fused = self.global_local_proj(torch.cat([seq_embs, global_context], dim=-1))
            seq_embs = self.global_local_norm(seq_embs + F.dropout(fused, self.dropout, training=self.training))
            return self.fc_network(seq_embs)
        if self.decoder_type == 'low_rank':
            query = self.low_rank_query(seq_embs)
            scale = query.size(-1) ** 0.5
            return torch.matmul(query, self.low_rank_user_emb.weight.t()) / scale + self.low_rank_bias
        return self.fc_network(seq_embs)

    def static_agent_fusion(self, agent_seq_embs: torch.Tensor):
        # Interest-agent message fusion
        (bs, ml, K, D) = agent_seq_embs.size()
        fusion_input = agent_seq_embs.reshape(-1, D)
        weights = self.graph_mlp(fusion_input).view(bs * ml, K)
        weights = normalize_agent_scores(weights, dim=-1, normalizer=self.agent_normalizer)
        agent_seq_embs = agent_seq_embs.reshape(bs * ml, K, D)
        weighted_sum = torch.bmm(weights.unsqueeze(1), agent_seq_embs).squeeze(1)
        return weighted_sum.view(bs, ml, D)

    def residual_agent_fusion(self, user_seq_embs: torch.Tensor, agent_seq_embs: torch.Tensor):
        # Residual coordinator
        static_fused = self.static_agent_fusion(agent_seq_embs)
        routed_fused = self.agent_router(user_seq_embs, agent_seq_embs)
        query = self.agent_residual_query_proj(user_seq_embs)
        gate_input = torch.cat([query, static_fused, routed_fused], dim=-1)
        gate = torch.sigmoid(self.agent_residual_gate(gate_input))
        return static_fused + gate * (routed_fused - static_fused)

    def select_topics(self, aware_seq_embs: torch.Tensor, cas_classids: torch.Tensor):
        (bs, ml, _, feat_dim) = aware_seq_embs.size()
        n_comp = cas_classids.size(1)
        selected_aware_seq_embs = torch.zeros(bs, ml, n_comp, feat_dim)
        if aware_seq_embs.is_cuda:
            selected_aware_seq_embs = selected_aware_seq_embs.to(aware_seq_embs.device)
        for batch_i in range(bs):
            selected_aware_seq_embs[batch_i] = aware_seq_embs[batch_i, :, cas_classids[batch_i], :]
        selected_aware_seq_embs = F.dropout(selected_aware_seq_embs, self.dropout, training=self.training)
        return selected_aware_seq_embs

    def forward(self, cas_uids: torch.Tensor, cas_intervals: torch.Tensor, cas_classids: torch.Tensor, hedge_graphs, cas_tss=None, feats: torch.Tensor=None, multi_deepwalk_feat: torch.Tensor=None):
        # Interest-specific user representation
        cas_uids = cas_uids[:, :-1]
        cas_intervals = cas_intervals[:, :-1]
        if cas_tss is not None:
            cas_tss = cas_tss[:, :-1]
        if self.use_random_feat:
            user_emb2 = self.user_emb(torch.tensor([i for i in range(self.user_size)]).to(cas_uids.device))
        else:
            user_emb2 = self.feat_fc_layer(feats)
        (bs, ml) = cas_uids.size()[:2]
        if not self.use_gat:
            heter_user_embs = []
            for (heter_i, gat_network) in enumerate(self.heter_gat_network):
                if multi_deepwalk_feat is None:
                    graph_emb = gat_network(hedge_graphs[heter_i], user_emb2)
                else:
                    graph_emb = gat_network(hedge_graphs[heter_i], multi_deepwalk_feat[:, :, heter_i].unsqueeze(1).expand(-1, self.n_heads[0], -1).reshape(self.user_size, -1))
                heter_user_embs.append(graph_emb.unsqueeze(1))
            topic_aware_embs = torch.cat(heter_user_embs, dim=1)
            aware_seq_embs = F.embedding(cas_uids, topic_aware_embs.reshape(self.user_size, -1)).reshape(bs, ml, -1, topic_aware_embs.size(-1))
        else:
            time_decay_emb = None
            relative_time_bias = None
            if self.use_time_decay and self.ihdg_time_decay_mode == 'learned_pair':
                time_decay_emb = self.time_decay_emb(cas_intervals)
            elif self.use_time_decay and self.ihdg_time_decay_mode == 'relative':
                interval_gap = torch.abs(cas_intervals.unsqueeze(2) - cas_intervals.unsqueeze(1)).float()
                relative_time_bias = -torch.log1p(interval_gap)
            seq_embs = F.embedding(cas_uids, user_emb2).reshape(bs, ml, self.n_heads[0], -1)
            pad_mask = (cas_uids == PAD).unsqueeze(1).expand(-1, ml, -1).clone()
            ind = np.diag_indices(ml)
            pad_mask[:, ind[0], ind[1]] = torch.zeros(ml, dtype=pad_mask.dtype).to(pad_mask.device)
            pad_mask = pad_mask.unsqueeze(1)
            heter_user_embs = []
            for (heter_i, gat_network) in enumerate(self.heter_gat_network):
                graph_weight_adj = to_dense_adj(edge_index=hedge_graphs[heter_i].edge_index, edge_attr=hedge_graphs[heter_i].edge_weight, max_num_nodes=self.user_size).squeeze(0)
                batch_edge_weights = graph_weight_adj[cas_uids.unsqueeze(1), cas_uids.unsqueeze(2)]
                batch_adj_mask = batch_edge_weights != 0
                if self.use_time_decay:
                    topic_time_bias = None
                    topic_time_decay_emb = None
                    if self.ihdg_time_decay_mode == 'learned_pair':
                        topic_time_decay_emb = time_decay_emb[:, :, heter_i]
                    elif self.ihdg_time_decay_mode == 'relative':
                        topic_time_bias = relative_time_bias * F.softplus(self.time_decay_scale[heter_i])
                    graph_emb = gat_network(adj=batch_adj_mask, edge_weight=batch_edge_weights, seq_embs=seq_embs, time_decay_emb=topic_time_decay_emb, time_bias=topic_time_bias, pad_mask=pad_mask)
                else:
                    graph_emb = gat_network(adj=batch_adj_mask, edge_weight=batch_edge_weights, seq_embs=seq_embs, time_decay_emb=None, pad_mask=pad_mask)
                heter_user_embs.append(graph_emb.unsqueeze(-2))
            aware_seq_embs = torch.cat(heter_user_embs, dim=-2)
        user_seq_embs = F.embedding(cas_uids, user_emb2)
        if self.use_add_attn:
            attn_user_seq_embs = user_seq_embs.view(-1, user_seq_embs.size(-1))
            aware_seq_embs = aware_seq_embs.view(bs * ml, -1, aware_seq_embs.size(-1))
            assert attn_user_seq_embs.size(0) == aware_seq_embs.size(0)
            fusion_seq_embs = self.additive_attention(attn_user_seq_embs, aware_seq_embs)
            aware_seq_embs = torch.cat((aware_seq_embs, fusion_seq_embs), dim=1)
            aware_seq_embs = aware_seq_embs.reshape(bs, ml, -1, aware_seq_embs.size(-1))
        if self.agent_feedback == 'residual':
            if self.agent_feedback_context == 'residual_router':
                global_context = self.residual_agent_fusion(user_seq_embs, aware_seq_embs)
            elif self.agent_feedback_context == 'router':
                global_context = self.agent_router(user_seq_embs, aware_seq_embs)
            elif self.agent_feedback_context == 'mean':
                global_context = torch.mean(aware_seq_embs, dim=2)
            else:
                global_context = self.static_agent_fusion(aware_seq_embs)
            aware_seq_embs = self.agent_feedback_refiner(aware_seq_embs, global_context)
        (bs, ml, K, D) = aware_seq_embs.size()
        if self.agent_fusion == 'mean':
            aware_seq_embs = torch.mean(aware_seq_embs, dim=2)
        elif self.agent_fusion == 'router':
            aware_seq_embs = self.agent_router(user_seq_embs, aware_seq_embs)
        elif self.agent_fusion == 'residual_router':
            aware_seq_embs = self.residual_agent_fusion(user_seq_embs, aware_seq_embs)
        else:
            aware_seq_embs = self.static_agent_fusion(aware_seq_embs)
        seq_embs = F.dropout(aware_seq_embs, self.dropout, training=self.training)
        batch_t = torch.arange(cas_uids.size(1)).expand(cas_uids.size()).to(cas_uids.device)
        pos_embs = F.dropout(self.pos_emb(batch_t), self.dropout, training=self.training)
        seq_embs = torch.cat([seq_embs, pos_embs], dim=-1)
        mask = cas_uids == PAD
        if self.decoder_type == 'time_refine':
            time_context = self.time_attention(cas_intervals, seq_embs, mask)
            seq_embs = self.decoder_time_norm(seq_embs + F.dropout(time_context, self.dropout, training=self.training))
        seq_embs = self.decoder_attention(seq_embs, seq_embs, seq_embs, mask)
        output = self.decode_activation_logits(seq_embs, mask)
        mask = get_previous_user_mask(cas_uids, self.user_size)
        output = output + mask
        return output
