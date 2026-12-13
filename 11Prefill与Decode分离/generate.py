"""TinyInfer 第十一步，单机双卡 Prefill / Decode 分离。"""

import argparse
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import count
from struct import pack
from threading import Lock

import torch
from transformers.cache_utils import Cache


def prompt_block_keys(ids, block_size, parent=b""):
    """每个键包含从开头到该块的完整上下文，只索引填满的提示词块。"""
    keys = []
    for start in range(0, len(ids) - block_size + 1, block_size):
        chunk = ids[start:start + block_size]
        parent = sha256(parent + pack(f"<{block_size}I", *chunk)).digest()
        keys.append(parent)
    return tuple(keys)


class KVBlockPool:
    """一个物理块编号对应模型所有层的同一段 token。"""

    def __init__(self, model, *, block_size: int, num_blocks: int, decode_model=None):
        if block_size < 1 or num_blocks < 1:
            raise ValueError("block_size 和 num_blocks 必须为正数")
        weight = next(model.parameters())
        if weight.device.type != "cuda":
            raise ValueError("KV 块池需要 CUDA 上的模型")
        def kv_shape(config):
            head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
            return (config.num_hidden_layers, 2, num_blocks, block_size, config.num_key_value_heads, head_dim)

        shape = kv_shape(model.config)
        self.block_size = block_size
        self.num_blocks = num_blocks
        # [模型层, K/V, 物理块编号, 块内位置, KV 头, 头维度]
        self.storage = weight.new_empty(shape)
        self.decode_storage = self.storage
        if decode_model is not None and decode_model is not model:
            other = next(decode_model.parameters())
            if other.device.type != "cuda" or other.device == weight.device:
                raise ValueError("分离模式需要两张不同 CUDA 卡上的模型副本")
            if other.dtype != weight.dtype or kv_shape(decode_model.config) != shape:
                raise ValueError("两个副本的 KV 布局和 dtype 必须一致")
            self.decode_storage = other.new_empty(shape)
        self._free = list(reversed(range(num_blocks)))
        self._tables: dict[int, list[int]] = {}
        self._refs = [0] * num_blocks
        self._index: dict[bytes, int] = {}
        self._keys = [None] * num_blocks
        self._idle = OrderedDict()  # 有前缀索引且引用数为零，最久未用的在前。

    @property
    def num_free_blocks(self) -> int:
        """可立即分配的块数，包含可淘汰的闲置缓存。"""
        return len(self._free) + len(self._idle)

    def blocks_for(self, tokens: int) -> int:
        return (tokens + self.block_size - 1) // self.block_size

    def block_table(self, request_id: int) -> tuple[int, ...]:
        return tuple(self._tables.get(request_id, ()))

    @torch.inference_mode()
    def transfer(self, request_id, start, end, *, to_decode):
        """两侧共用块编号，各自持有显存。只复制 [start, end) 的所有层 K/V。"""
        if start >= end or self.storage is self.decode_storage:
            return
        src, dst = self.storage.flatten(2, 3), self.decode_storage.flatten(2, 3)
        if not to_decode:
            src, dst = dst, src
        table = self._tables[request_id]
        size = self.block_size
        left = start
        try:
            for block in range(start // size, (end - 1) // size + 1):
                right = min(end, (block + 1) * size)
                if right < end and table[block + 1] == table[block] + 1:
                    continue  # 相邻物理块合并为一次复制。
                slot = table[left // size] * size + left % size
                width = right - left
                dst.narrow(2, slot, width).copy_(src.narrow(2, slot, width))
                left = right
        finally:
            # 返回后接收侧才能读取；失败回滚前，已提交的复制也必须结束。
            torch.cuda.current_stream(src.device).synchronize()
            torch.cuda.current_stream(dst.device).synchronize()

    def match(self, keys):
        blocks = []
        for key in keys:
            block = self._index.get(key)
            if block is None:
                return blocks, key
            blocks.append(block)
        return blocks, None

    def in_use(self, block):
        return self._refs[block] > 0

    def publish(self, span):
        """只发布本段新算满的提示词块；下一轮才能命中。"""
        req = span.request
        stop = min(span.end // self.block_size, len(req.prefix_keys))
        first = span.cached // self.block_size
        self._index_blocks(req.request_id, first, req.prefix_keys[first:stop])

    def publish_answer(self, req):
        """结束前登记 decode 已写满的块。调用时本轮刚预测的 token 尚未追加。"""
        first = len(req.prefix_keys)
        # 第一块可能同时包含提示词的末尾和回答的开头。
        tail = req.prompt_ids[first * self.block_size:] + req.output_ids
        parent = req.prefix_keys[-1] if req.prefix_keys else b""
        keys = prompt_block_keys(tail, self.block_size, parent)
        self._index_blocks(req.request_id, first, keys)

    def _index_blocks(self, request_id, first, keys):
        for index, key in enumerate(keys, first):
            if key not in self._index:
                block = self._tables[request_id][index]
                self._index[key] = block
                self._keys[block] = key

    def _allocate(self):
        if self._free:
            block = self._free.pop()
        else:
            block, _ = self._idle.popitem(last=False)
            del self._index[self._keys[block]]
            self._keys[block] = None
        self._refs[block] = 1
        return block

    def _trim(self, request_id, keep):
        table = self._tables.get(request_id)
        if table is not None:
            for block in reversed(table[keep:]):
                self._refs[block] -= 1
                if self._refs[block] == 0:
                    if self._keys[block] is None:
                        self._free.append(block)
                    else:
                        self._idle[block] = None
            del table[keep:]
            if not table:
                del self._tables[request_id]

    def release(self, request_id: int):
        self._trim(request_id, 0)

    @contextmanager
    def reserve_step(self, lengths: dict[int, int], hits=None):
        """先固定所有命中块，再分配私有块。失败时撤销本轮引用和分配。"""
        original = {rid: len(self._tables.get(rid, ())) for rid in lengths}
        try:
            for rid, blocks in (hits or {}).items():
                table = self._tables.setdefault(rid, [])
                for block in blocks:
                    self._idle.pop(block, None)
                    self._refs[block] += 1
                    table.append(block)
            for request_id, length in lengths.items():
                table = self._tables.setdefault(request_id, [])
                needed = self.blocks_for(length) - len(table)
                if needed < 0 or length < 1:
                    raise ValueError("追加 KV 时必须提供正数且不能缩短块表")
                if needed > self.num_free_blocks:
                    raise MemoryError("本轮需要的 KV 块数超过可用块数")
                table.extend(self._allocate() for _ in range(needed))
            yield
        except BaseException:
            for request_id, keep in reversed(original.items()):
                self._trim(request_id, keep)
            raise


@dataclass
class Conversation:
    messages: list[dict[str, str]] = field(default_factory=list)
    pending_user: str | None = None

    def finish(self, answer):
        self.messages.extend(({"role": "user", "content": self.pending_user},
                              {"role": "assistant", "content": answer}))
        self.pending_user = None


@dataclass
class Request:
    request_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    peak_blocks: int
    prefix_keys: tuple[bytes, ...]
    output_ids: list[int] = field(default_factory=list)
    prompt_done: int = 0  # 已提交 KV 的提示词长度
    conversation: Conversation | None = None


@dataclass(frozen=True)
class StreamEvent:
    """token_id 是本轮新增的输出；终止事件还携带结束原因和已生成全文。"""

    request_id: int
    token_id: int | None = None
    finish_reason: str | None = None  # stop / length / cancelled
    text: str | None = None


@dataclass(frozen=True)
class TokenSpan:
    """一次前向中一行的范围。有效 KV 已有 cached 个，本轮结束时共有 end 个。"""

    request: Request
    cached: int
    end: int

    @property
    def start(self):
        # 提示词完整命中时，重读最后一个 token 得到 logits，保留只读共享 KV。
        return min(self.cached, self.end - 1)


class BatchKVCache(Cache):
    """仅在一次 forward 期间存在。持久 KV 由 pool 按请求持有。"""

    def __init__(self, pool, spans, prefill, query_width):
        super().__init__(layers=[])
        self.storage = pool.storage if prefill else pool.decode_storage
        self.prefill = prefill
        self.cold = prefill and all(span.cached == 0 for span in spans)
        self.query_width = query_width
        device = self.storage.device
        lengths = [span.end for span in spans]
        self.width = max(lengths)
        left_pads = torch.tensor([self.width - length for length in lengths], device=device)
        logical = torch.arange(self.width, device=device) - left_pads[:, None]
        self.mask = logical >= 0
        self.positions = logical.clamp_min(0)

        # slot = 块表[逻辑位置 // 块大小] * 块大小 + 逻辑位置 % 块大小。
        tables = [pool.block_table(span.request.request_id) for span in spans]
        columns = pool.blocks_for(self.width)
        padded = [table + (0,) * (columns - len(table)) for table in tables]
        table_tensor = torch.tensor(padded, device=device)
        physical = table_tensor.gather(1, self.positions // pool.block_size)
        self.slots = physical * pool.block_size + self.positions % pool.block_size
        if self.prefill:
            # 输入只含后缀；已命中的前缀（含完整命中时重算的末 token）不再写入。
            offsets = torch.tensor([span.cached for span in spans], device=device)[:, None]
            writable = logical[:, -query_width:] >= offsets
            self.rows, self.cols = writable.nonzero(as_tuple=True)
            self.write_slots = self.slots[:, -query_width:][self.rows, self.cols]
        else:
            self.write_slots = self.slots[:, -1]

    def get_seq_length(self, layer_idx=0):
        return self.width - self.query_width

    def get_mask_sizes(self, cache_position, layer_idx):
        return self.width, 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # 将 [物理块编号, 块内位置] 合为一个槽号。flatten 返回原显存的视图。
        keys, values = self.storage[layer_idx]
        keys, values = keys.flatten(0, 1), values.flatten(0, 1)
        for store, states in ((keys, key_states), (values, value_states)):
            if self.prefill:
                new = states.transpose(1, 2)[self.rows, self.cols]
            else:
                new = states[:, :, 0, :]
            store.index_copy_(0, self.write_slots, new)

        if self.cold:
            return key_states, value_states
        # Transformers 的注意力接口接受稠密 KV，只在计算当前层时按块表取出。
        return keys[self.slots].transpose(1, 2), values[self.slots].transpose(1, 2)


@torch.inference_mode()
def forward_batch(model, spans, pool, pad_id, *, prefill):
    if prefill:
        pieces = [s.request.prompt_ids[s.start:s.end] for s in spans]
        width = max(map(len, pieces))
        inputs = [[pad_id] * (width - len(ids)) + ids for ids in pieces]
    else:
        inputs = [[s.request.output_ids[-1]] for s in spans]
        width = 1
    cache = BatchKVCache(pool, spans, prefill, width)
    output = model(
        input_ids=torch.tensor(inputs, device=cache.storage.device), attention_mask=cache.mask,
        position_ids=cache.positions[:, -width:], past_key_values=cache, use_cache=True, logits_to_keep=1,
    )
    # 中间段只写 KV。只有 decode 行、或本轮完成提示词的行，才预测输出 token。
    rows = [i for i, s in enumerate(spans) if not prefill or s.end == len(s.request.prompt_ids)]
    if not rows:
        return []
    logits = output.logits[:, -1]
    if len(rows) < len(spans):
        logits = logits[rows]
    tokens = logits.argmax(dim=-1).tolist()
    return [(spans[i].request, token) for i, token in zip(rows, tokens)]


class Scheduler:
    def __init__(self, model, tokenizer, max_batch_size=4, *, block_size=16, num_blocks=256,
                 prefix_cache=True, prefill_chunk_size=256, decode_model=None):
        """model 负责 prefill。分离模式的 decode_model 必须从同一权重加载。"""
        if max_batch_size < 1:
            raise ValueError("max_batch_size 至少为 1")
        if prefill_chunk_size < 0:
            raise ValueError("prefill_chunk_size 必须大于或等于 0，0 表示不分段")
        self.model = model.eval()
        self.decode_model = self.model if decode_model is None else decode_model.eval()
        self.tokenizer = tokenizer
        self.pool = KVBlockPool(model, block_size=block_size, num_blocks=num_blocks, decode_model=self.decode_model)
        self.split = self.pool.storage is not self.pool.decode_storage
        self._prefill_worker = None
        self.handoff_requests = 0
        self.handoff_tokens = 0
        self.max_batch_size = max_batch_size
        self.prefill_chunk_size = prefill_chunk_size
        self.prefill_rounds = 0
        self.prefix_cache = prefix_cache
        self.prefill_tokens = 0
        self.skipped_prompt_tokens = 0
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
        self._cancelled: list[StreamEvent] = []
        self._conversations: dict[str, Conversation] = {}
        self._lock = Lock()  # 调度、接入和取消在轮次边界交接 KV 所有权。

    def _chat_ids(self, history, message):
        messages = [*history, {"role": "user", "content": message}]
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        # 基座模型没有 chat template 时使用固定角色标记，整段只 tokenize 一次。
        transcript = "".join(f"{m['role']}: {m['content']}\n" for m in messages)
        return self.tokenizer.encode(transcript + "assistant: ")

    def _make_request(self, prompt, max_new_tokens, conversation=None):
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 必须大于或等于 0")
        ids = []
        if max_new_tokens:
            ids = (self.tokenizer.encode(prompt) if conversation is None
                   else self._chat_ids(conversation.messages, prompt))
        if max_new_tokens and not ids:
            raise ValueError("prompt 编码后至少需要一个 token")
        # 最后一个预测直接返回，无需再次做前向或占用 KV 槽。
        peak = self.pool.blocks_for(len(ids) + max_new_tokens - 1) if max_new_tokens else 0
        if peak > self.pool.num_blocks:
            raise ValueError(f"该请求按输出上限需要 {peak} 个 KV 块，池容量为 {self.pool.num_blocks}")
        request_id = next(self._ids)
        keys = prompt_block_keys(ids, self.pool.block_size) if self.prefix_cache else ()
        return Request(request_id, ids, max_new_tokens, peak, keys, conversation=conversation)

    def add_turn(self, conversation_id: str, message: str, max_new_tokens=32) -> int:
        """向一个对话提交下一轮；同一对话一次只生成一个回答。"""
        if not isinstance(message, str):
            raise TypeError("message 应为字符串")
        with self._lock:
            chat = self._conversations.get(conversation_id)
            if chat is None:
                chat = Conversation()
            if chat.pending_user is not None:
                raise ValueError("该对话的上一轮仍在进行")
            req = self._make_request(message, max_new_tokens, chat)
            chat.pending_user = message
            self._conversations[conversation_id] = chat
            self._waiting.append(req)
            return req.request_id

    def close_conversation(self, conversation_id: str) -> bool:
        """清除已结束对话的消息。闲置 KV 块由块池按需淘汰。"""
        with self._lock:
            chat = self._conversations.get(conversation_id)
            if chat is None:
                return False
            if chat.pending_user is not None:
                raise ValueError("请先完成或取消该对话正在进行的请求")
            del self._conversations[conversation_id]
            return True

    def add_request(self, prompt, max_new_tokens=32):
        with self._lock:
            req = self._make_request(prompt, max_new_tokens)
            self._waiting.append(req)
            return req.request_id

    def cancel_request(self, request_id: int) -> bool:
        """轮次之间移除请求。首次取消返回 True，终止事件交给调度循环。"""
        with self._lock:
            for queue in (self._waiting, self._running):
                for req in queue:
                    if req.request_id == request_id:
                        text = self.tokenizer.decode(req.output_ids, skip_special_tokens=True)
                        queue.remove(req)
                        self.pool.release(request_id)
                        if req.conversation is not None:
                            req.conversation.pending_user = None  # 部分回答仍交付给调用方，本轮不写入历史。
                        self._cancelled.append(StreamEvent(request_id, finish_reason="cancelled", text=text))
                        return True
            return False

    @property
    def has_work(self):
        with self._lock:
            return bool(self._running or self._waiting or self._cancelled)

    def _admit(self, partial):
        free_rows = self.max_batch_size - len(self._running)
        if self.prefill_chunk_size:
            # 每个已接入的 prefill 请求每轮至少获得一个 token。
            free_rows = min(free_rows, self.prefill_chunk_size - len(partial))
        # 扣除活跃请求的未来增长额度。同一物理块已被多个请求引用时只占一份容量。
        budget = self.pool.num_free_blocks - sum(
            req.peak_blocks - len(self.pool.block_table(req.request_id)) for req in self._running
        )
        new, empty = [], []
        hits = {}
        claimed = set()
        pending_keys = set()
        for req in partial:
            index = req.prompt_done // self.pool.block_size
            if index < len(req.prefix_keys):
                pending_keys.add(req.prefix_keys[index])
        for req in self._waiting:
            if req.max_new_tokens == 0:
                empty.append(req)
                continue
            if len(new) == free_rows:
                break
            blocks, first_miss = self.pool.match(req.prefix_keys)
            # 两条冷请求命中同一个待计算前缀时，后到者下轮复用先到者的结果。
            if first_miss is not None and first_miss in pending_keys:
                break
            shared = sum(self.pool.in_use(b) or b in claimed for b in blocks)
            cost = req.peak_blocks - shared
            if cost > budget:
                break
            new.append(req)
            hits[req.request_id] = blocks
            claimed.update(blocks)
            if first_miss is not None:
                pending_keys.add(first_miss)
            budget -= cost
        return new, hits, empty

    def step(self):
        """沿用批量接口，每轮返回刚结束请求的全文（取消时为已生成部分）。"""
        return {e.request_id: e.text for e in self.step_events() if e.finish_reason is not None}

    def step_events(self) -> list[StreamEvent]:
        """由一个消费方驱动；本轮所有前向成功后才交付事件。"""
        with self._lock:
            events = self._advance()
            if self._prefill_worker is not None and not (self._running or self._waiting):
                self._prefill_worker.shutdown()
                self._prefill_worker = None
            if self._cancelled:
                events = self._cancelled + events
                self._cancelled.clear()
            return events

    def stream(self):
        """逐个交付所有活跃请求的事件，调用方可在事件之间取消或提交请求。"""
        while self.has_work:
            yield from self.step_events()

    def _run_phase(self, spans, prefill):
        if not spans:
            return []
        model = self.model if prefill else self.decode_model
        if not self.split:
            return forward_batch(model, spans, self.pool, self.pad_id, prefill=prefill)
        device = self.pool.storage.device if prefill else self.pool.decode_storage.device
        with torch.cuda.device(device):
            try:
                return forward_batch(model, spans, self.pool, self.pad_id, prefill=prefill)
            finally:
                # 中间 prefill 段可能没有 CPU 输出，也要等 KV 写完才能交接或回滚。
                torch.cuda.current_stream(device).synchronize()

    def _predict(self, decode, chunks):
        if self.split and decode and chunks:
            # 两个批次使用不同的模型副本和 KV 显存，锁内的块表在前向期间只读。
            if self._prefill_worker is None:
                self._prefill_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefill")
            prefill = self._prefill_worker.submit(self._run_phase, chunks, True)
            try:
                decoded = self._run_phase(decode, False)
            finally:
                wait([prefill])  # 即使 decode 失败，也要等 prefill 停止写 KV 才能回滚。
            return decoded + prefill.result()
        return self._run_phase(decode, False) + self._run_phase(chunks, True)

    def _advance(self):
        """推进两个阶段，交接成功后一起提交这一轮的输出和 KV 所有权。"""
        decode, partial = [], []
        for req in self._running:
            if req.prompt_done < len(req.prompt_ids):
                partial.append(req)
            else:
                cached = req.prompt_done + len(req.output_ids) - 1
                decode.append(TokenSpan(req, cached, cached + 1))

        new, hits, empty = self._admit(partial)
        admitted_count = len(new) + len(empty)
        events = [StreamEvent(req.request_id, finish_reason="length", text="") for req in empty]
        finished = {req.request_id: (req, "") for req in empty}
        prefilling = partial + new
        chunks = []
        if prefilling:
            # 均分这一轮的 prefill 预算，连同左侧填充也满足 行数 × 输入宽度 <= 预算。
            per_row = self.prefill_chunk_size // len(prefilling)
            for req in prefilling:
                cached = req.prompt_done
                if req.request_id in hits:
                    cached = len(hits[req.request_id]) * self.pool.block_size
                end = len(req.prompt_ids)
                if self.prefill_chunk_size:
                    end = min(end, cached + per_row)
                chunks.append(TokenSpan(req, cached, end))

        lengths = {s.request.request_id: s.end for s in decode + chunks}
        next_tokens = []
        handoffs = []
        with self.pool.reserve_step(lengths, hits):
            for req, token in self._predict(decode, chunks):
                reason = None
                ids = req.output_ids
                if token in self.stop_ids:
                    token, reason = None, "stop"
                else:
                    next_tokens.append((req, token))
                    if len(ids) + 1 == req.max_new_tokens:
                        ids = [*ids, token]
                        reason = "length"
                text = None
                if reason is not None:
                    text = self.tokenizer.decode(ids, skip_special_tokens=True)
                    finished[req.request_id] = (req, text)
                events.append(StreamEvent(req.request_id, token, reason, text))

            if self.split:
                for span in chunks:
                    req = span.request
                    if span.end == len(req.prompt_ids) and req.request_id not in finished:
                        self.pool.transfer(req.request_id, 0, span.end, to_decode=True)
                        handoffs.append(span.end)
                # 跨轮复用的索引在 P 侧。只回传回答中已写入、且可发布为整块的部分。
                for span in decode:
                    req = span.request
                    if self.prefix_cache and req.conversation is not None and req.request_id in finished:
                        end = span.end - span.end % self.pool.block_size
                        self.pool.transfer(req.request_id, len(req.prompt_ids), end, to_decode=False)

        # 全轮成功后才推进游标和发布块；失败重试从原位置重写未提交的 KV。
        self.handoff_requests += len(handoffs)
        self.handoff_tokens += sum(handoffs)
        for span in chunks:
            self.pool.publish(span)
            if span.request.request_id in hits:
                self.skipped_prompt_tokens += span.start
            self.prefill_tokens += span.end - span.start
            span.request.prompt_done = span.end
        if chunks:
            self.prefill_rounds += 1
        for _ in range(admitted_count):
            self._waiting.popleft()
        for req, answer in finished.values():
            if req.conversation is not None:
                if self.prefix_cache:
                    self.pool.publish_answer(req)
                req.conversation.finish(answer)
            self.pool.release(req.request_id)
        for req, token in next_tokens:
            req.output_ids.append(token)
        self._running = [req for req in self._running + new if req.request_id not in finished]
        return events

    def generate_batch(self, prompts, max_new_tokens=32):
        """一次性接口；需跨次复用时可以保留此 Scheduler 实例。"""
        if isinstance(prompts, str):
            raise TypeError("prompts 应为字符串列表")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 必须大于或等于 0")
        # 全部通过输入和容量检查后统一入队，实例可在无效批次后继续使用。
        with self._lock:
            if self._running or self._waiting or self._cancelled:
                raise ValueError("有进行中的请求时，请用 add_request 和 step 接收结果")
            requests = [self._make_request(prompt, max_new_tokens) for prompt in prompts]
            self._waiting.extend(requests)
        answers = {}
        while self.has_work:
            answers.update(self.step())
        return [answers[req.request_id] for req in requests]


def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int = 32,
                   *, max_batch_size=4, block_size=16, num_blocks=256, prefix_cache=True,
                   prefill_chunk_size=256, decode_model=None) -> list[str]:
    scheduler = Scheduler(model, tokenizer, max_batch_size, block_size=block_size,
                          num_blocks=num_blocks, prefix_cache=prefix_cache,
                          prefill_chunk_size=prefill_chunk_size, decode_model=decode_model)
    return scheduler.generate_batch(prompts, max_new_tokens)


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 32, *,
             block_size=16, num_blocks=256, prefix_cache=True, prefill_chunk_size=256, decode_model=None) -> str:
    return generate_batch(model, tokenizer, [prompt], max_new_tokens,
                          block_size=block_size, num_blocks=num_blocks, prefix_cache=prefix_cache,
                          prefill_chunk_size=prefill_chunk_size, decode_model=decode_model)[0]


def text_deltas(events, tokenizer):
    """用 Qwen 的 fast tokenizer 解码，每个请求独立缓存尚未组成字符的字节。"""
    from tokenizers.decoders import DecodeStream

    active = {}
    for event in events:
        rid = event.request_id
        if rid not in active:
            active[rid] = (DecodeStream(skip_special_tokens=True), 0)
        decoder, printed = active[rid]
        if event.finish_reason is None:
            delta = decoder.step(tokenizer.backend_tokenizer, event.token_id) or ""
            active[rid] = (decoder, printed + len(delta))
        else:
            # 全文包含最后一个有效 token，也包含结束时仍在解码器中等待的字节。
            delta = event.text[printed:]
            del active[rid]
        yield event, delta


def print_stream(scheduler, prompts, max_new_tokens, cancel_after):
    ids = [scheduler.add_request(prompt, max_new_tokens) for prompt in prompts]
    print_events(scheduler, ids, cancel_after)


def print_events(scheduler, ids, cancel_after):
    labels = {rid: i for i, rid in enumerate(ids, start=1)}
    first_count = 0
    if cancel_after == 0:
        scheduler.cancel_request(ids[0])
    for event, delta in text_deltas(scheduler.stream(), scheduler.tokenizer):
        label = labels[event.request_id]
        if len(ids) == 1:
            print(delta, end="\n" if event.finish_reason else "", flush=True)
        elif delta:
            print(f"[{label}] {delta}", flush=True)
        if event.finish_reason is not None:
            print(f"[{label}] {event.finish_reason}", flush=True)
        elif event.request_id == ids[0]:
            first_count += 1
            if first_count == cancel_after:
                scheduler.cancel_request(event.request_id)


def print_turns(scheduler, turns, max_new_tokens, stream, cancel_after):
    for index, message in enumerate(turns, start=1):
        before = scheduler.prefill_tokens
        skipped = scheduler.skipped_prompt_tokens
        rid = scheduler.add_turn("cli", message, max_new_tokens)
        print(f"[第 {index} 轮] {message}", flush=True)
        if stream:
            print_events(scheduler, [rid], cancel_after if index == 1 else None)
        else:
            for event in scheduler.stream():
                if event.finish_reason is not None:
                    print(event.text)
        print(f"本轮 prefill 实算 {scheduler.prefill_tokens - before} tokens，"
              f"复用跳过 {scheduler.skipped_prompt_tokens - skipped} tokens")
    scheduler.close_conversation("cli")


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prefill-device", type=int, default=0, metavar="N", help="prefill 的 CUDA 设备编号")
    parser.add_argument("--decode-device", type=int, default=1, metavar="N", help="decode 的 CUDA 设备编号；同卡为单卡模式")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt", action="append", help="每个 prompt 作为独立的请求")
    inputs.add_argument("--turn", action="append", help="依次提交同一对话的用户消息，每轮使用之前的历史")
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=16, help="一个物理块可容纳的 token 数")
    parser.add_argument("--num-blocks", type=int, default=256, help="KV 池中的物理块总数")
    parser.add_argument("--no-prefix-cache", action="store_true", help="关闭前缀复用以便对比")
    parser.add_argument("--stream", action="store_true", help="按生成顺序打印新增文本")
    parser.add_argument("--cancel-after", type=int, metavar="N",
                        help="搭配 --stream，在第一条请求输出 N 个 token 后取消它；0 表示入队后立即取消")
    parser.add_argument("--prefill-chunk-size", type=int, default=256,
                        help="每轮所有 prefill 行合计的 token 上限，包含填充；0 表示不分段")
    args = parser.parse_args()
    if args.cancel_after is not None and (not args.stream or args.cancel_after < 0):
        parser.error("--cancel-after 需搭配 --stream，且 N 必须大于或等于 0")
    for index in (args.prefill_device, args.decode_device):
        if not 0 <= index < torch.cuda.device_count():
            parser.error(f"CUDA 设备 {index} 不可用，可见设备数为 {torch.cuda.device_count()}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to(f"cuda:{args.prefill_device}")
    decode_model = model
    if args.decode_device != args.prefill_device:
        decode_model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to(f"cuda:{args.decode_device}")
    scheduler = Scheduler(model, tokenizer, args.max_batch_size, block_size=args.block_size,
                          num_blocks=args.num_blocks, prefix_cache=not args.no_prefix_cache,
                          prefill_chunk_size=args.prefill_chunk_size, decode_model=decode_model)
    if args.turn:
        print_turns(scheduler, args.turn, args.max_new_tokens, args.stream, args.cancel_after)
    elif args.stream:
        print_stream(scheduler, args.prompt, args.max_new_tokens, args.cancel_after)
    else:
        answers = scheduler.generate_batch(args.prompt, args.max_new_tokens)
        for index, (prompt, answer) in enumerate(zip(args.prompt, answers), start=1):
            print(f"[{index}] {prompt}{answer}")
    print(f"Prefill 共 {scheduler.prefill_rounds} 轮，实算有效 token {scheduler.prefill_tokens}，"
          f"复用跳过 {scheduler.skipped_prompt_tokens}")
    if scheduler.split:
        print(f"Prefill → Decode 交接 {scheduler.handoff_requests} 次，"
              f"传送 {scheduler.handoff_tokens} 个提示词 token 的 KV")


if __name__ == "__main__":
    main()
