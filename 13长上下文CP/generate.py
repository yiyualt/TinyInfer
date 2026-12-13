"""第十三步：一条 Qwen2 请求按上下文位置分给多个 CUDA 进程。"""

import argparse
import os
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb


@contextmanager
def cuda_group():
    """torchrun 每个进程绑定一张卡；直接运行使用单卡。"""
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    create = int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized()
    if create:
        dist.init_process_group("nccl")
    try:
        yield device
    finally:
        if create:
            dist.destroy_process_group()


def exchange(parts):
    # 第 0 维按目标 rank 排列；接收后，第 0 维按来源 rank 排列。
    parts = parts.contiguous()
    received = torch.empty_like(parts)
    dist.all_to_all_single(received, parts)
    return received


def sequence_to_heads(x, world):
    """[本卡位置, 全部头, 头维度] → [全部位置, 本卡头, 头维度]。"""
    if world == 1:
        return x
    n, heads, dim = x.shape
    parts = x.reshape(n, world, heads // world, dim).transpose(0, 1)
    return exchange(parts).reshape(n * world, heads // world, dim)


def prefill_attention(q, k, v, scale, world):
    """Ulysses 交换：每张卡在自己负责的头上，计算完整的因果注意力。"""
    local_n = q.size(0)
    q, k, v = (sequence_to_heads(x, world).transpose(0, 1).unsqueeze(0) for x in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale,
                                         enable_gqa=q.size(1) != k.size(1))
    out = out[0].transpose(0, 1)
    if world == 1:
        return out
    # 逆向交换：把各个头的结果送回负责对应位置的卡，再执行 o_proj 和 MLP。
    parts = out.reshape(world, local_n, out.size(1), out.size(2))
    return exchange(parts).transpose(0, 1).reshape(local_n, -1, out.size(2))


def decode_attention(q, keys, values, scale, world):
    """q 是同一个新 token；keys/values 只含本卡有效位置。"""
    heads, dim = q.shape[1:]
    kv_heads, local_n, _ = keys.shape
    query = q.reshape(kv_heads, heads // kv_heads, dim).float()
    scores = (query @ keys.float().transpose(1, 2)) * scale
    shape = (*query.shape[:2], 1)
    maximum = scores.amax(dim=-1, keepdim=True) if local_n else query.new_full(shape, -torch.inf)
    if world > 1:
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    # 全卡用同一最大值做 softmax。空分片贡献零；分母和加权 V 均按位置求和。
    weights = (scores - maximum).exp()
    numerator = weights @ values.float()
    sums = torch.cat((numerator, weights.sum(dim=-1, keepdim=True)), dim=-1)
    if world > 1:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    return (sums[..., :-1] / sums[..., -1:]).to(q.dtype).reshape(1, heads, dim)


class ContextParallel:
    """单请求，每个 rank 都持有同一份权重，仅保存自己负责的位置的 KV。"""

    def __init__(self, model, prompt_length, max_new_tokens):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.model = model.eval()
        self.base = model.model
        weight = self.base.embed_tokens.weight
        cfg = model.config
        if weight.device.type != "cuda" or cfg.model_type != "qwen2":
            raise ValueError("本阶段使用 CUDA 上的 Qwen2 / Qwen2.5 模型")
        if any(layer.self_attn.sliding_window is not None for layer in self.base.layers):
            raise ValueError("本阶段支持全因果注意力，模型启用了滑动窗口")
        if cfg.num_attention_heads % self.world or cfg.num_key_value_heads % self.world:
            raise ValueError("Q 头数和 KV 头数都须能被 CP 进程数整除")
        if prompt_length < 1 or max_new_tokens < 1:
            raise ValueError("提示词长度和输出预算必须为正")
        self.limit = prompt_length + max_new_tokens - 1  # 最后一个预测无需再送入模型。
        if self.limit > cfg.max_position_embeddings:
            raise ValueError(f"前向所需位置数 {self.limit} 超过模型上下文上限 {cfg.max_position_embeddings}")

        self.prompt_length = prompt_length
        self.width = (prompt_length + self.world - 1) // self.world
        self.start = self.rank * self.width
        self.prompt_count = max(0, min(self.width, prompt_length - self.start))
        extra, remainder = divmod(max_new_tokens - 1, self.world)
        capacity = self.prompt_count + extra + int(self.rank < remainder)
        self.kv = weight.new_empty((len(self.base.layers), 2, cfg.num_key_value_heads, capacity,
                                    self.base.layers[0].self_attn.head_dim))
        self.used = 0      # 本卡已写 KV 的位置数
        self.position = 0  # 全局下一个待写位置
        self.logits_rank = 0

    def _forward(self, ids, positions, *, prefill, write_count):
        hidden = self.base.embed_tokens(ids)
        # 所有 rank 给动态 RoPE 同一个全局最大位置，只取本卡实际用的 cos/sin。
        rope_ids = positions
        if prefill:
            rope_ids = torch.cat((positions, positions.new_tensor([self.prompt_length - 1])))
        cos, sin = self.base.rotary_emb(hidden, rope_ids.unsqueeze(0))
        n = ids.numel()
        cos, sin = cos[:, :n], sin[:, :n]
        valid = self.used + write_count
        for i, layer in enumerate(self.base.layers):
            attn = layer.self_attn
            x = layer.input_layernorm(hidden)
            q = attn.q_proj(x).reshape(n, -1, attn.head_dim)
            k = attn.k_proj(x).reshape(n, -1, attn.head_dim)
            v = attn.v_proj(x).reshape(n, -1, attn.head_dim)
            q, k = apply_rotary_pos_emb(q.unsqueeze(0), k.unsqueeze(0), cos, sin, unsqueeze_dim=2)
            q, k = q[0], k[0]
            keys, values = self.kv[i]
            if write_count:
                keys[:, self.used:valid].copy_(k[:write_count].transpose(0, 1))
                values[:, self.used:valid].copy_(v[:write_count].transpose(0, 1))
            if prefill:
                context = prefill_attention(q, k, v, attn.scaling, self.world)
            else:
                context = decode_attention(q, keys[:, :valid], values[:, :valid], attn.scaling, self.world)
            hidden = hidden + attn.o_proj(context.reshape(n, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        self.used = valid
        return hidden

    @torch.inference_mode()
    def prefill(self, prompt_ids):
        """各 rank 传入相同的 CPU token 序列；只有末 token 所在 rank 返回 logits。"""
        if self.position or len(prompt_ids) != self.prompt_length:
            raise ValueError("prefill 需要新请求及与初始化一致的提示词长度")
        local = list(prompt_ids[self.start:self.start + self.prompt_count])
        # all-to-all 要求等形。补齐位置都在全局序列末尾，有效 query 看不到它们。
        local.extend([0] * (self.width - self.prompt_count))
        ids = torch.tensor(local, device=self.kv.device, dtype=torch.long)
        pos = (torch.arange(self.width, device=ids.device) + self.start).clamp_max(self.prompt_length - 1)
        hidden = self._forward(ids, pos, prefill=True, write_count=self.prompt_count)
        self.position = self.prompt_length
        self.logits_rank, last = divmod(self.prompt_length - 1, self.width)
        if self.rank == self.logits_rank:
            return self.model.lm_head(self.base.norm(hidden[last]))
        return None

    @torch.inference_mode()
    def decode(self, token_id):
        if not self.position or self.position >= self.limit:
            raise ValueError("decode 需要先 prefill，且不能超出请求预算")
        # 所有卡计算同一个 query；新 token 的 KV 轮流归属各卡，只写一份。
        owner = (self.position - self.prompt_length) % self.world
        ids = torch.tensor([token_id], device=self.kv.device)
        pos = torch.tensor([self.position], device=self.kv.device)
        hidden = self._forward(ids, pos, prefill=False, write_count=int(self.rank == owner))
        self.position += 1
        self.logits_rank = 0
        if self.rank == self.logits_rank:
            return self.model.lm_head(self.base.norm(hidden[0]))
        return None

    def greedy_token(self, logits):
        token = (logits.argmax().reshape(1) if self.rank == self.logits_rank else
                 torch.empty(1, device=self.kv.device, dtype=torch.long))
        if self.world > 1:
            dist.broadcast(token, src=self.logits_rank)
        return token.item()


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 32) -> str:
    """torchrun 下所有 rank 以相同参数调用；每个 rank 返回同一回答。"""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须非负")
    if max_new_tokens == 0:
        return ""
    ids = tokenizer.encode(prompt)
    engine = ContextParallel(model, len(ids), max_new_tokens)
    logits = engine.prefill(ids)
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos or [])
    answer = []
    for i in range(max_new_tokens):
        token = engine.greedy_token(logits)
        if token in stops:
            break
        answer.append(token)
        if i + 1 < max_new_tokens:
            logits = engine.decode(token)
    return tokenizer.decode(answer, skip_special_tokens=True)


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--prompt-file", type=Path, help="UTF-8 长提示词文件")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    with cuda_group() as device:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to(device)
        answer = generate(model, tokenizer, prompt, args.max_new_tokens)
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(answer)


if __name__ == "__main__":
    main()
