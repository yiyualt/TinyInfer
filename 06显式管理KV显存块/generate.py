"""TinyInfer 第六步，使用固定容量的 KV 显存块池进行连续批处理。"""

import argparse
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import count

import torch
from transformers.cache_utils import Cache


class KVBlockPool:
    """一个物理块编号对应模型所有层的同一段 token。"""

    def __init__(self, model, *, block_size: int, num_blocks: int):
        if block_size < 1 or num_blocks < 1:
            raise ValueError("block_size 和 num_blocks 必须为正数")
        weight = next(model.parameters())
        if weight.device.type != "cuda":
            raise ValueError("KV 块池需要 CUDA 上的模型")
        config = model.config
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.block_size = block_size
        self.num_blocks = num_blocks
        # [模型层, K/V, 物理块编号, 块内位置, KV 头, 头维度]
        self.storage = weight.new_empty((config.num_hidden_layers, 2, num_blocks, block_size,
                                         config.num_key_value_heads, head_dim))
        self._free = list(reversed(range(num_blocks)))
        self._tables: dict[int, list[int]] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    def blocks_for(self, tokens: int) -> int:
        return (tokens + self.block_size - 1) // self.block_size

    def block_table(self, request_id: int) -> tuple[int, ...]:
        return tuple(self._tables.get(request_id, ()))

    def _trim(self, request_id, keep):
        table = self._tables.get(request_id)
        if table is not None:
            self._free.extend(reversed(table[keep:]))
            del table[keep:]
            if not table:
                del self._tables[request_id]

    def release(self, request_id: int):
        self._trim(request_id, 0)

    @contextmanager
    def reserve_step(self, lengths: dict[int, int]):
        """按本轮实际长度追加块。前向失败时还原原有块表，等待下一次重试。"""
        original = {}
        try:
            for request_id, length in lengths.items():
                table = self._tables.setdefault(request_id, [])
                original[request_id] = len(table)
                needed = self.blocks_for(length) - len(table)
                if needed < 0 or length < 1:
                    raise ValueError("追加 KV 时必须提供正数且不能缩短块表")
                if needed > len(self._free):
                    raise MemoryError("本轮需要的 KV 块数超过可用块数")
                table.extend(self._free.pop() for _ in range(needed))
            yield
        except BaseException:
            for request_id, keep in reversed(original.items()):
                self._trim(request_id, keep)
            raise


class BatchKVCache(Cache):
    """仅在一次 forward 期间存在。持久 KV 由 pool 按请求持有。"""

    def __init__(self, pool, requests, prefill):
        super().__init__(layers=[])
        self.pool = pool
        self.prefill = prefill
        device = pool.storage.device
        lengths = [req.input_length for req in requests]
        self.width = max(lengths)
        left_pads = torch.tensor([self.width - length for length in lengths], device=device)
        logical = torch.arange(self.width, device=device) - left_pads[:, None]
        self.mask = logical >= 0
        self.positions = logical.clamp_min(0)

        # slot = 块表[逻辑位置 // 块大小] * 块大小 + 逻辑位置 % 块大小。
        tables = [pool.block_table(req.request_id) for req in requests]
        columns = pool.blocks_for(self.width)
        padded = [table + (0,) * (columns - len(table)) for table in tables]
        table_tensor = torch.tensor(padded, device=device)
        physical = table_tensor.gather(1, self.positions // pool.block_size)
        self.slots = physical * pool.block_size + self.positions % pool.block_size
        if prefill:
            self.rows, self.cols = self.mask.nonzero(as_tuple=True)
            self.write_slots = self.slots[self.rows, self.cols]
        else:
            self.write_slots = self.slots[:, -1]

    def get_seq_length(self, layer_idx=0):
        return 0 if self.prefill else self.width - 1

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.width, 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # 将 [物理块编号, 块内位置] 合为一个槽号。flatten 返回原显存的视图。
        keys, values = self.pool.storage[layer_idx]
        keys, values = keys.flatten(0, 1), values.flatten(0, 1)
        for store, states in ((keys, key_states), (values, value_states)):
            if self.prefill:
                new = states.transpose(1, 2)[self.rows, self.cols]
            else:
                new = states[:, :, 0, :]
            store.index_copy_(0, self.write_slots, new)

        if self.prefill:
            return key_states, value_states
        # Transformers 的注意力接口接受稠密 KV，只在计算当前层时按块表取出。
        return keys[self.slots].transpose(1, 2), values[self.slots].transpose(1, 2)


@torch.inference_mode()
def forward_batch(model, requests, pool, pad_id, *, prefill):
    cache = BatchKVCache(pool, requests, prefill)
    if prefill:
        inputs = [[pad_id] * (cache.width - len(req.prompt_ids)) + req.prompt_ids for req in requests]
        positions = cache.positions
    else:
        inputs = [[req.output_ids[-1]] for req in requests]
        positions = cache.positions[:, -1:]
    output = model(
        input_ids=torch.tensor(inputs, device=pool.storage.device), attention_mask=cache.mask,
        position_ids=positions, past_key_values=cache, use_cache=True, logits_to_keep=1,
    )
    return output.logits[:, -1].argmax(dim=-1).tolist()


@dataclass
class Request:
    request_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    peak_blocks: int
    output_ids: list[int] = field(default_factory=list)

    @property
    def input_length(self):
        return len(self.prompt_ids) + len(self.output_ids)


class Scheduler:
    def __init__(self, model, tokenizer, max_batch_size=4, *, block_size=16, num_blocks=256):
        if max_batch_size < 1:
            raise ValueError("max_batch_size 至少为 1")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.pool = KVBlockPool(model, block_size=block_size, num_blocks=num_blocks)
        self.max_batch_size = max_batch_size
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        stops = [eos] if isinstance(eos, int) else (eos or [])
        self.stop_ids = set(stops)
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = stops[0] if stops else 0
        self._ids = count()
        self._waiting: deque[Request] = deque()
        self._running: list[Request] = []

    def add_request(self, prompt, max_new_tokens=32):
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 必须大于或等于 0")
        ids = self.tokenizer.encode(prompt) if max_new_tokens else []
        if max_new_tokens and not ids:
            raise ValueError("prompt 编码后至少需要一个 token")
        # 最后一个预测直接返回，无需再次做前向或占用 KV 槽。
        peak = self.pool.blocks_for(len(ids) + max_new_tokens - 1) if max_new_tokens else 0
        if peak > self.pool.num_blocks:
            raise ValueError(f"该请求按输出上限需要 {peak} 个 KV 块，池容量为 {self.pool.num_blocks}")
        request_id = next(self._ids)
        self._waiting.append(Request(request_id, ids, max_new_tokens, peak))
        return request_id

    @property
    def has_work(self):
        return bool(self._running or self._waiting)

    def step(self):
        """推进一轮，返回本轮结束的请求 ID 和生成文本。"""
        free_rows = self.max_batch_size - len(self._running)
        # 按输出上限预留增长额度，实际块在 reserve_step 中按需分配。
        budget = self.pool.num_blocks - sum(req.peak_blocks for req in self._running)
        new, completed = [], {}
        for req in self._waiting:
            if req.max_new_tokens == 0:
                completed[req.request_id] = ""
            elif len(new) < free_rows and req.peak_blocks <= budget:
                new.append(req)
                budget -= req.peak_blocks
            else:
                break
        admitted_count = len(new) + len(completed)

        lengths = {req.request_id: req.input_length for req in self._running + new}
        survivors = []
        with self.pool.reserve_step(lengths):
            for group, prefill in ((self._running, False), (new, True)):
                if not group:
                    continue
                tokens = forward_batch(self.model, group, self.pool, self.pad_id, prefill=prefill)
                for req, token in zip(group, tokens):
                    eos = token in self.stop_ids
                    if eos or len(req.output_ids) + 1 == req.max_new_tokens:
                        ids = req.output_ids if eos else [*req.output_ids, token]
                        completed[req.request_id] = self.tokenizer.decode(ids, skip_special_tokens=True)
                    else:
                        survivors.append((req, token))

        # 前向与文本解码全部成功后提交。本轮只写新增 token，失败重试会覆盖它们。
        for _ in range(admitted_count):
            self._waiting.popleft()
        for request_id in completed:
            self.pool.release(request_id)
        self._running = []
        for req, token in survivors:
            req.output_ids.append(token)
            self._running.append(req)
        return completed


def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int = 32,
                   *, max_batch_size=4, block_size=16, num_blocks=256) -> list[str]:
    if isinstance(prompts, str):
        raise TypeError("prompts 应为字符串列表")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须大于或等于 0")
    scheduler = Scheduler(model, tokenizer, max_batch_size, block_size=block_size, num_blocks=num_blocks)
    ids = [scheduler.add_request(prompt, max_new_tokens) for prompt in prompts]
    answers = {}
    while scheduler.has_work:
        answers.update(scheduler.step())
    return [answers[request_id] for request_id in ids]


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 32, *,
             block_size=16, num_blocks=256) -> str:
    return generate_batch(model, tokenizer, [prompt], max_new_tokens,
                          block_size=block_size, num_blocks=num_blocks)[0]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=16, help="一个物理块可容纳的 token 数")
    parser.add_argument("--num-blocks", type=int, default=256, help="KV 池中的物理块总数")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to("cuda")
    answers = generate_batch(model, tokenizer, args.prompt, args.max_new_tokens,
                             max_batch_size=args.max_batch_size, block_size=args.block_size,
                             num_blocks=args.num_blocks)
    for index, (prompt, answer) in enumerate(zip(args.prompt, answers), start=1):
        print(f"[{index}] {prompt}{answer}")


if __name__ == "__main__":
    main()
