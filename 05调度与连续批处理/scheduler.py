"""单线程调度器。调用方可在任意两次 step() 之间提交新请求。"""

from collections import deque
from dataclasses import dataclass, field
from itertools import count

from batch import KVRow, forward_batch


@dataclass
class Request:
    request_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    output_ids: list[int] = field(default_factory=list)
    cache: KVRow = ()


class Scheduler:
    def __init__(self, model, tokenizer, max_batch_size: int = 4):
        if max_batch_size < 1:
            raise ValueError("max_batch_size 至少为 1")
        self.model = model.eval()
        self.device = next(model.parameters()).device
        if self.device.type != "cuda":
            raise ValueError("调度器需要 CUDA 上的模型")
        self.tokenizer = tokenizer
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = tokenizer.eos_token_id
        stops = [eos] if isinstance(eos, int) else (eos or [])
        self.stop_ids = set(stops)
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = stops[0] if stops else 0
        self.max_batch_size = max_batch_size
        self._ids = count()
        self._waiting: deque[Request] = deque()
        self._running: list[Request] = []

    def add_request(self, prompt: str, max_new_tokens: int = 32) -> int:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 必须大于或等于 0")
        ids = self.tokenizer.encode(prompt) if max_new_tokens else []
        if max_new_tokens and not ids:
            raise ValueError("prompt 编码后至少需要一个 token")
        request_id = next(self._ids)
        self._waiting.append(Request(request_id, ids, max_new_tokens))
        return request_id

    @property
    def has_work(self) -> bool:
        return bool(self._waiting or self._running)

    def step(self) -> dict[int, str]:
        """每个在运行的请求前进一步，返回本轮结束的请求 ID 和文本。"""
        free = self.max_batch_size - len(self._running)
        new = []
        completed = {}
        for req in self._waiting:
            if req.max_new_tokens == 0:
                completed[req.request_id] = ""
            elif len(new) < free:
                new.append(req)
            else:
                break
        admitted_count = len(new) + len(completed)

        # 老请求一起 decode，新请求一起 prefill；两组下轮可一起 decode。
        updates = []
        for group in (self._running, new):
            if group:
                updates.extend(forward_batch(self.model, group, self.pad_id, self.device))

        survivors = []
        for req, token, cache in updates:
            eos = token in self.stop_ids
            if eos or len(req.output_ids) + 1 == req.max_new_tokens:
                ids = req.output_ids if eos else [*req.output_ids, token]
                completed[req.request_id] = self.tokenizer.decode(ids, skip_special_tokens=True)
            else:
                survivors.append((req, token, cache))

        # 两组前向都成功后才提交本轮结果，失败重试时仍可使用原来的队列和 KV。
        for _ in range(admitted_count):
            self._waiting.popleft()
        self._running = []
        for req, token, cache in survivors:
            req.output_ids.append(token)
            req.cache = cache
            self._running.append(req)
        return completed
