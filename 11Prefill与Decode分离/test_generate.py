"""在两张 CUDA 卡上检查阶段路由、真实 KV 交接以及与单卡的生成结果。"""

from copy import deepcopy
from threading import Barrier
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from generate import Scheduler, StreamEvent


class NumberTokenizer:
    eos_token_id = 9
    pad_token_id = None
    chat_template = "number-chat"

    def encode(self, text):
        return [int(word) for word in text.split()]

    def decode(self, ids, skip_special_tokens):
        return " ".join(map(str, ids))

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        ids = []
        for message in messages:
            ids.append(0 if message["role"] == "user" else 1)
            ids.extend(self.encode(message["content"]))
        return ids + [1]


class CountingModel(torch.nn.Module):
    """两层分别写入可辨认的 K、V，并记录注意力实际读到的 token。"""

    def __init__(self, device):
        super().__init__()
        self.scores = torch.nn.Embedding.from_pretrained(torch.eye(10, device=device).roll(1, dims=1))
        self.config = SimpleNamespace(num_hidden_layers=2, hidden_size=1,
                                      num_attention_heads=1, num_key_value_heads=1)
        self.generation_config = SimpleNamespace(eos_token_id=9)
        self.histories = []
        self.inputs = []
        self.writes = []

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, use_cache, logits_to_keep):
        assert input_ids.device == past_key_values.storage.device == self.scores.weight.device
        self.inputs.append(input_ids.tolist())
        self.writes.append(past_key_values.write_slots.numel())
        for layer in range(2):
            keys = (input_ids + 10 * layer).float()[:, None, :, None]
            values = (2 * input_ids + position_ids + 20 * layer).float()[:, None, :, None]
            keys, values = past_key_values.update(keys, values, layer)
            histories = []
            for row, valid in enumerate(attention_mask):
                tokens = keys[row, 0, valid, 0] - 10 * layer
                positions = torch.arange(len(tokens), device=tokens.device)
                torch.testing.assert_close(values[row, 0, valid, 0], 2 * tokens + positions + 20 * layer)
                histories.append(tokens.int().tolist())
            if layer == 0:
                self.histories.append(histories)
            else:
                assert self.histories[-1] == histories
        return SimpleNamespace(logits=self.scores(input_ids[:, -logits_to_keep:]))


@unittest.skipUnless(torch.cuda.device_count() >= 2, "Prefill / Decode 分离测试需要两张 CUDA 卡")
class SplitTests(unittest.TestCase):
    def setUp(self):
        self.p = CountingModel("cuda:0")
        self.d = CountingModel("cuda:1")
        self.s = Scheduler(self.p, NumberTokenizer(), decode_model=self.d,
                           prefill_chunk_size=2, block_size=2, num_blocks=16)

    def test_chunked_handoff_and_overlapping_phases(self):
        s = self.s
        a = s.add_request("1 2 3", 3)
        self.assertEqual(s.step_events(), [])
        self.assertEqual(s.handoff_requests, 0)
        self.assertEqual(s.step_events(), [StreamEvent(a, 4)])
        self.assertEqual(self.p.inputs, [[[1, 2]], [[3]]])
        self.assertEqual(self.d.inputs, [])
        b = s.add_request("5 6", 2)
        # 两个模型都进入本轮 forward 才放行，串行执行会在这里超时。
        gate = Barrier(2, timeout=10)

        def meet(_model, _args):
            gate.wait()

        with self.p.register_forward_pre_hook(meet), self.d.register_forward_pre_hook(meet):
            self.assertEqual(s.step_events(), [StreamEvent(a, 5), StreamEvent(b, 7)])
        self.assertEqual(s.step(), {a: "4 5 6", b: "7 8"})
        self.assertEqual(self.p.inputs[-1], [[5, 6]])
        self.assertEqual(self.d.inputs, [[[4]], [[5], [7]]])
        self.assertEqual(self.d.histories[-1], [[1, 2, 3, 4, 5], [5, 6, 7]])
        self.assertEqual((s.handoff_requests, s.handoff_tokens), (2, 5))
        self.assertEqual(s.pool.num_free_blocks, 16)

    def test_transfer_only_valid_slots_across_fragmented_blocks(self):
        pool = self.s.pool
        with pool.reserve_step({10: 2, 20: 2}):
            pass
        with pool.reserve_step({10: 6}):
            pass
        self.assertEqual(pool.block_table(10), (0, 2, 3))
        src = pool.storage.flatten(2, 3)
        dst = pool.decode_storage.flatten(2, 3)
        src.copy_(torch.arange(src.numel(), dtype=src.dtype, device=src.device).reshape_as(src))
        dst.fill_(-1)
        pool.transfer(10, 1, 5, to_decode=True)
        expected = torch.full_like(src, -1)
        expected[:, :, 1] = src[:, :, 1]
        expected[:, :, 4:7] = src[:, :, 4:7]
        torch.testing.assert_close(dst.cpu(), expected.cpu())

    def test_cancel_eos_and_length_one(self):
        s = self.s
        cancelled = s.add_request("1 2 3", 5)
        self.assertEqual(s.step_events(), [])
        self.assertTrue(s.cancel_request(cancelled))
        self.assertEqual(list(s.stream()), [StreamEvent(cancelled, None, "cancelled", "")])
        self.assertEqual(s.generate_batch(["8", "4"], 1), ["", "5"])
        self.assertEqual(s.generate_batch([""], 0), [""])
        self.assertEqual(s.handoff_requests, 0)
        active = s.add_request("1", 3)
        self.assertEqual(s.step_events(), [StreamEvent(active, 2)])
        self.assertTrue(s.cancel_request(active))
        self.assertEqual(list(s.stream()), [StreamEvent(active, None, "cancelled", "2")])
        self.assertEqual(self.d.inputs, [])
        self.assertEqual(s.pool.num_free_blocks, 16)

    def test_copy_failure_rolls_back_both_requests(self):
        s = self.s
        a = s.add_request("1", 3)
        self.assertEqual(s.step_events(), [StreamEvent(a, 2)])
        b = s.add_request("4 5", 2)
        copy_kv = s.pool.transfer

        def fail_after_copy(*args, **kwargs):
            copy_kv(*args, **kwargs)
            raise RuntimeError("交接失败")

        with patch.object(s.pool, "transfer", side_effect=fail_after_copy):
            with self.assertRaisesRegex(RuntimeError, "交接失败"):
                s.step_events()
        self.assertEqual(s.pool.block_table(b), ())
        self.assertEqual((s.handoff_requests, s.prefill_tokens), (1, 1))
        self.assertEqual(s.step_events(), [StreamEvent(a, 3), StreamEvent(b, 6)])
        self.assertEqual(s.step(), {a: "2 3 4", b: "6 7"})
        self.assertEqual(s.pool.num_free_blocks, 16)

    def test_answer_kv_returns_to_prefill_for_next_turn(self):
        s = self.s
        s.prefill_chunk_size = 32
        s.add_turn("chat", "3", 4)
        self.assertEqual(list(s.stream())[-1].text, "2 3 4 5")
        b = s.add_turn("chat", "7", 2)
        self.assertEqual(s.step_events(), [StreamEvent(b, 2)])
        self.assertEqual(s.skipped_prompt_tokens, 6)
        self.assertEqual(self.p.inputs[-1], [[5, 0, 7, 1]])
        self.assertEqual(self.p.histories[-1], [[0, 3, 1, 2, 3, 4, 5, 0, 7, 1]])
        self.assertEqual(s.step(), {b: "2 3"})

    @torch.inference_mode()
    def test_split_and_single_card_match_full_history_qwen(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(11)
        config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, eos_token_id=None, pad_token_id=0)
        cpu_model = Qwen2ForCausalLM(config).eval()
        p = deepcopy(cpu_model).to("cuda:0")
        d = cpu_model.to("cuda:1")
        tokenizer = NumberTokenizer()
        tokenizer.eos_token_id = None
        prompts = ["1 2 3", "1 2 4 5 6"]
        expected = []
        for prompt in prompts:
            ids = torch.tensor([tokenizer.encode(prompt)], device="cuda:0")
            tokens = p.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=4, do_sample=False)
            expected.append(tokens[0, ids.shape[1]:].tolist())
        for replica in (None, d):
            with self.subTest(split=replica is not None):
                s = Scheduler(p, tokenizer, decode_model=replica, block_size=2, num_blocks=16, prefill_chunk_size=3)
                rids = [s.add_request(prompt, 4) for prompt in prompts]
                tokens = {rid: [] for rid in rids}
                for event in s.stream():
                    tokens[event.request_id].append(event.token_id)
                self.assertEqual([tokens[rid] for rid in rids], expected)
                self.assertEqual(s.handoff_requests, 0 if replica is None else 2)


if __name__ == "__main__":
    unittest.main()
