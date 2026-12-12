"""为 Qwen2.5 的全注意力层拼接稠密 KV，序列维左填充，批次维按请求排列。"""

import torch
from transformers import DynamicCache


# 每层各一对 K、V，每个张量为 [KV 头数, 有效序列长度, 头维度]。
KVRow = tuple[tuple[torch.Tensor, torch.Tensor], ...]


def _pack_rows(rows):
    """把同一层的 K 或 V 右对齐到同一张量，左侧的空位由 attention_mask 屏蔽。"""
    width = max(row.shape[-2] for row in rows)
    heads, _, dim = rows[0].shape
    packed = rows[0].new_zeros((len(rows), heads, width, dim))
    for index, row in enumerate(rows):
        packed[index, :, -row.shape[-2]:, :] = row
    return packed


@torch.inference_mode()
def forward_batch(model, requests, pad_id, device):
    """整组做一次前向，返回每行的下一个 token 和只含有效位置的 KV。"""
    cache = DynamicCache()
    lengths = [len(req.prompt_ids) + len(req.output_ids) for req in requests]
    width = max(lengths)
    lengths_gpu = torch.tensor(lengths, device=device)
    mask = (torch.arange(width, device=device) >= (width - lengths_gpu[:, None])).long()

    if requests[0].cache:
        # decode：每条请求已有前缀 KV，只输入上轮预测的一个 token。
        for layer, entries in enumerate(zip(*(req.cache for req in requests))):
            keys, values = zip(*entries)
            cache.update(_pack_rows(keys), _pack_rows(values), layer)
        inputs = [[req.output_ids[-1]] for req in requests]
        positions = lengths_gpu[:, None] - 1
    else:
        # prefill：一次处理本轮新加入的所有 prompt。
        inputs = [[pad_id] * (width - len(req.prompt_ids)) + req.prompt_ids for req in requests]
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)

    out = model(
        input_ids=torch.tensor(inputs, dtype=torch.long, device=device),
        attention_mask=mask, position_ids=positions, past_key_values=cache,
        use_cache=True, logits_to_keep=1,
    )
    predictions = out.logits[:, -1].argmax(dim=-1).tolist()
    layers = list(out.past_key_values)
    updates = []
    for row, (req, token, length) in enumerate(zip(requests, predictions, lengths)):
        kv = tuple((layer[0][row, :, -length:], layer[1][row, :, -length:]) for layer in layers)
        updates.append((req, token, kv))
    return updates
