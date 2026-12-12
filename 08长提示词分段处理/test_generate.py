"""在 CUDA 上检查长请求中途到达、分段 KV、前缀复用和逐 token 生成结果。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from generate import BatchKVCache, Scheduler


class NumberTokenizer:
    eos_token_id = 9
    pad_token_id = None

    def encode(self, text):
        return [int(word) for word in text.split()]

    def decode(self, ids, skip_special_tokens):
        return " ".join(map(str, ids))


class CountingModel(torch.nn.Module):
    """两层分别写入可辨认的 K、V，并记录注意力实际读到的 token。"""

    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Embedding.from_pretrained(torch.eye(10, device="cuda").roll(1, dims=1))
        self.config = SimpleNamespace(num_hidden_layers=2, hidden_size=1,
                                      num_attention_heads=1, num_key_value_heads=1)
        self.generation_config = SimpleNamespace(eos_token_id=9)
        self.histories = []
        self.inputs = []
        self.writes = []

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, use_cache, logits_to_keep):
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


class BlockTests(unittest.TestCase):
    def setUp(self):
        self.model = CountingModel()
        self.tokenizer = NumberTokenizer()

    def scheduler(self, blocks):
        return Scheduler(self.model, self.tokenizer, max_batch_size=2, block_size=2, num_blocks=blocks)

    def test_noncontiguous_blocks_reuse_and_real_kv(self):
        engine = self.scheduler(6)
        pool = engine.pool
        address = pool.storage.data_ptr()
        a = engine.add_request("1", 5)
        b = engine.add_request("5", 3)
        self.assertEqual(engine.step(), {})
        self.assertEqual((pool.block_table(a), pool.block_table(b)), ((0,), (1,)))
        self.assertEqual(engine.step(), {})
        self.assertEqual(pool.num_free_blocks, 4)  # 每条序列的第二个 token 写入原块。
        self.assertEqual(engine.step(), {b: "6 7 8"})
        self.assertEqual(pool.block_table(a), (0, 2))
        self.assertEqual(pool.block_table(b), ())
        c = engine.add_request("4", 2)
        self.assertEqual(engine.step(), {})
        self.assertEqual(pool.block_table(c), (1,))  # B 归还的块在 A 仍运行时交给 C。
        self.assertEqual(engine.step(), {a: "2 3 4 5 6", c: "5 6"})
        self.assertEqual(self.model.histories[-1], [[1, 2, 3, 4, 5], [4, 5]])
        self.assertEqual(pool.num_free_blocks, 6)
        self.assertEqual(pool.storage.data_ptr(), address)

    def test_capacity_wait_and_eos_release(self):
        engine = self.scheduler(2)
        a = engine.add_request("1 2", 3)
        b = engine.add_request("8", 2)
        self.assertEqual(engine.step(), {})
        self.assertEqual(engine.pool.block_table(b), ())  # 有空行，块预算仍需留给 A。
        self.assertEqual(engine.step(), {})
        self.assertEqual(engine.step(), {a: "3 4 5"})
        self.assertEqual(engine.step(), {b: ""})
        self.assertFalse(engine.has_work)
        self.assertEqual(engine.pool.num_free_blocks, 2)

    def test_failed_step_rolls_back_new_blocks_and_can_retry(self):
        engine = self.scheduler(3)
        a = engine.add_request("1 2", 3)
        self.assertEqual(engine.step(), {})
        before = engine.pool.storage[:, :, 0].clone()
        b = engine.add_request("8", 1)
        with patch.object(self.tokenizer, "decode", side_effect=RuntimeError("重试")):
            with self.assertRaisesRegex(RuntimeError, "重试"):
                engine.step()
        self.assertEqual(engine.pool.num_free_blocks, 2)
        self.assertEqual((engine.pool.block_table(a), engine.pool.block_table(b)), ((0,), ()))
        torch.testing.assert_close(engine.pool.storage[:, :, 0], before)
        self.assertEqual(engine.step(), {b: ""})
        self.assertEqual(engine.step(), {a: "3 4 5"})
        self.assertEqual(engine.pool.num_free_blocks, 3)

    def test_reject_oversize_and_zero_budget(self):
        engine = self.scheduler(1)
        with self.assertRaisesRegex(ValueError, "容量"):
            engine.add_request("1 2", 2)
        empty = engine.add_request("", 0)
        self.assertEqual(engine.step(), {empty: ""})
        self.assertFalse(self.model.histories)
        self.assertEqual(engine.pool.num_free_blocks, 1)

    def test_exhausted_pool_keeps_existing_owners(self):
        pool = self.scheduler(2).pool
        with pool.reserve_step({10: 2}):
            pass
        with self.assertRaises(MemoryError):
            with pool.reserve_step({11: 2, 12: 2}):
                self.fail("块数不足时应在前向之前报告")
        self.assertEqual(pool.block_table(10), (0,))
        self.assertEqual((pool.block_table(11), pool.block_table(12)), ((), ()))
        self.assertEqual(pool.num_free_blocks, 1)


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.model = CountingModel()
        self.tokenizer = NumberTokenizer()

    def engine(self, blocks, enabled=True):
        return Scheduler(self.model, self.tokenizer, 2, block_size=2, num_blocks=blocks, prefix_cache=enabled)

    def test_two_cold_arrivals_use_one_physical_prefix(self):
        engine = self.engine(5)  # 两个请求各自最多用 3 块，共享 1 块后可以并发。
        a = engine.add_request("1 2 3", 3)
        b = engine.add_request("1 2 5", 3)
        self.assertEqual(engine.step(), {})
        self.assertEqual(self.model.inputs, [[[1, 2, 3]]])
        self.assertEqual(engine.step(), {})
        self.assertEqual(self.model.inputs[1:], [[[4]], [[5]]])
        a_blocks, b_blocks = engine.pool.block_table(a), engine.pool.block_table(b)
        self.assertEqual(a_blocks[0], b_blocks[0])
        self.assertNotEqual(a_blocks[1], b_blocks[1])
        self.assertEqual((engine.prefill_tokens, engine.skipped_prompt_tokens), (4, 2))
        self.assertEqual(engine.step(), {a: "4 5 6"})
        self.assertEqual(engine.pool.block_table(b), b_blocks)
        self.assertEqual(engine.step(), {b: "6 7 8"})
        self.assertEqual(self.model.histories[-1], [[1, 2, 5, 6, 7]])
        self.assertEqual(engine.pool.num_free_blocks, 5)
        self.assertEqual(engine.generate_batch(["1 2 4"], 1), ["5"])
        self.assertEqual(self.model.inputs[-1], [[4]])

    def test_full_hit_reads_last_token_without_writing_shared_kv(self):
        engine = self.engine(2)
        for _ in range(2):
            self.assertEqual(engine.generate_batch(["1 2 3 4"], 1), ["5"])
        self.assertEqual(self.model.inputs, [[[1, 2, 3, 4]], [[4]]])
        self.assertEqual(self.model.writes, [4, 0])
        self.assertEqual((engine.prefill_tokens, engine.skipped_prompt_tokens), (5, 3))

    def test_same_later_block_with_different_history_is_a_miss(self):
        engine = self.engine(6)
        engine.generate_batch(["1 2 3 4 5"], 1)
        engine.generate_batch(["6 2 3 4 5"], 1)
        self.assertEqual(engine.skipped_prompt_tokens, 0)
        self.assertEqual(self.model.histories[-1], [[6, 2, 3, 4, 5]])

    def test_eviction_protects_idle_hit_needed_by_same_batch(self):
        engine = self.engine(2)
        engine.generate_batch(["1 2", "3 4"], 1)
        self.assertEqual(engine.generate_batch(["5 6", "1 2"], 1), ["7", "3"])
        self.assertEqual(self.model.writes[-1], 2)
        self.assertEqual(self.model.histories[-1], [[5, 6], [1, 2]])
        self.assertEqual(engine.generate_batch(["3 4"], 1), ["5"])
        self.assertEqual(self.model.inputs[-1], [[3, 4]])
        self.assertEqual(engine.skipped_prompt_tokens, 1)

    def test_failed_cold_forward_is_not_published(self):
        engine = self.engine(2)
        request = engine.add_request("1 2 3 4", 1)
        update = BatchKVCache.update

        def fail_on_second_layer(cache, keys, values, layer):
            if layer == 1:
                raise RuntimeError("重试")
            return update(cache, keys, values, layer)

        with patch.object(BatchKVCache, "update", fail_on_second_layer):
            with self.assertRaisesRegex(RuntimeError, "重试"):
                engine.step()
        self.assertEqual(engine.pool.num_free_blocks, 2)
        self.assertEqual(engine.prefill_tokens, 0)
        self.assertEqual(engine.step(), {request: "5"})
        self.assertEqual(self.model.inputs, [[[1, 2, 3, 4]], [[1, 2, 3, 4]]])

    def test_disabled_cache_and_partial_blocks(self):
        engine = self.engine(4, enabled=False)
        self.assertEqual(engine.generate_batch(["1 2 3", "1 2 3"], 1), ["4", "4"])
        self.assertEqual(self.model.inputs[-1], [[1, 2, 3], [1, 2, 3]])
        self.assertEqual((engine.prefill_tokens, engine.skipped_prompt_tokens), (6, 0))
        engine = self.engine(2)
        self.assertEqual(engine.generate_batch(["1", "1"], 1), ["2", "2"])
        self.assertEqual((engine.prefill_tokens, engine.skipped_prompt_tokens), (2, 0))


class QwenTests(unittest.TestCase):
    @torch.inference_mode()
    def test_matches_transformers_greedy_token_ids(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(11)
        config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             eos_token_id=None, pad_token_id=0, bos_token_id=1)
        model = Qwen2ForCausalLM(config).to("cuda").eval()
        tokenizer = NumberTokenizer()
        tokenizer.eos_token_id = None
        # 有全命中、部分命中和未命中；用单条贪心生成检验每种分段方式。
        prompts = ["1 2 3 4", "1 2 8 9 10", "11 12 13 14", "1 2 3 4 5 6 7"]
        expected = []
        for prompt in prompts:
            ids = torch.tensor([tokenizer.encode(prompt)], device="cuda")
            result = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=5, do_sample=False)
            expected.append(tokenizer.decode(result[0, ids.shape[1]:].tolist(), skip_special_tokens=True))
        for size in (0, 1, 3, 8):
            with self.subTest(prefill_chunk_size=size):
                engine = Scheduler(model, tokenizer, 4, block_size=2, num_blocks=24, prefill_chunk_size=size)
                engine.generate_batch(["1 2 3 4 5 6"], 1)
                self.assertEqual(engine.generate_batch(prompts, 5), expected)
                self.assertEqual(engine.skipped_prompt_tokens, 3 + 2 + 0 + 6)


class ChunkTests(unittest.TestCase):
    def setUp(self):
        self.model = CountingModel()
        self.tokenizer = NumberTokenizer()

    def scheduler(self, size=3):
        return Scheduler(self.model, self.tokenizer, 3, block_size=2, num_blocks=16,
                         prefill_chunk_size=size)

    def test_long_arrival_during_decode(self):
        engine = self.scheduler()
        a = engine.add_request("0", 6)
        self.assertEqual(engine.step(), {})
        b = engine.add_request("4 1 8 2 3 4 5", 2)

        # B 的第一段以 8 结尾，模型会预测 EOS=9；提示词没读完，仍须读下一段。
        self.assertEqual(engine.step(), {})
        self.assertEqual(len(engine.pool.block_table(b)), 2)
        self.assertEqual(engine.step(), {})
        self.assertEqual(len(engine.pool.block_table(b)), 3)
        self.assertEqual(engine.step(), {})
        self.assertEqual(self.model.histories[-1], [[4, 1, 8, 2, 3, 4, 5]])
        self.assertEqual(engine.step(), {b: "6 7"})
        self.assertEqual(engine.step(), {a: "1 2 3 4 5 6"})
        self.assertEqual(self.model.inputs, [
            [[0]],
            [[1]], [[4, 1, 8]],
            [[2]], [[2, 3, 4]],
            [[3]], [[5]],
            [[4], [6]],
            [[5]],
        ])
        self.assertEqual((engine.prefill_tokens, engine.prefill_rounds), (8, 4))
        self.assertFalse(engine.has_work)

    def test_prefill_budget_is_shared_by_all_rows(self):
        engine = self.scheduler(size=2)
        a = engine.add_request("1 1 2 3 4", 1)
        b = engine.add_request("5", 1)
        c = engine.add_request("6 1 2", 1)
        self.assertEqual(engine.step(), {b: "6"})
        self.assertEqual(self.model.inputs, [[[1], [5]]])
        answers = {}
        while engine.has_work:
            answers.update(engine.step())
        self.assertEqual(answers, {a: "5", c: "3"})
        for inputs in self.model.inputs:
            self.assertLessEqual(len(inputs) * len(inputs[0]), 2)
        self.assertEqual(engine.prefill_tokens, 9)

    def test_only_complete_prefix_blocks_are_published_between_chunks(self):
        engine = self.scheduler()
        a = engine.add_request("1 2 3 4 5 6 7", 1)
        self.assertEqual(engine.step(), {})
        b = engine.add_request("1 2 3 4", 1)
        # A 只算完前三个位置，第二块尚未填满。B 要等 A 提交这个块。
        self.assertEqual(engine.step(), {})
        self.assertEqual(self.model.inputs, [[[1, 2, 3]], [[4, 5, 6]]])
        self.assertEqual(engine.pool.block_table(b), ())
        self.assertEqual(engine.step(), {a: "8", b: "5"})
        self.assertEqual(self.model.inputs[-1], [[7], [4]])
        self.assertEqual(self.model.writes[-1], 1)  # 只写 A 的 7，B 的最后一个位置是共享块。
        self.assertEqual((engine.prefill_tokens, engine.skipped_prompt_tokens), (8, 3))

    def test_mid_chunk_failure_retries_both_decode_and_prefill(self):
        engine = self.scheduler()
        a = engine.add_request("1", 4)
        engine.step()
        b = engine.add_request("1 2 3 4 5 6 7", 1)
        engine.step()
        table = engine.pool.block_table(b)
        update = BatchKVCache.update

        def fail_mid_chunk(cache, k, v, layer):
            if cache.prefill and layer == 1:
                raise RuntimeError("分段失败")
            return update(cache, k, v, layer)

        with patch.object(BatchKVCache, "update", fail_mid_chunk):
            with self.assertRaisesRegex(RuntimeError, "分段失败"):
                engine.step()
        self.assertEqual(engine.pool.block_table(b), table)
        self.assertEqual((engine.prefill_tokens, engine.prefill_rounds), (4, 2))
        self.assertEqual(engine.step(), {})
        self.assertEqual(self.model.inputs[-4:], [[[3]], [[4, 5, 6]], [[3]], [[4, 5, 6]]])
        self.assertEqual(engine.step(), {a: "2 3 4 5", b: "8"})
        self.assertEqual(engine.pool.num_free_blocks, 16)

    def test_unlimited_and_invalid_chunk_size(self):
        with self.assertRaises(ValueError):
            self.scheduler(size=-1)
        engine = self.scheduler(size=0)
        self.assertEqual(engine.generate_batch(["1 2 3 4 5"], 1), ["6"])
        self.assertEqual(self.model.inputs, [[[1, 2, 3, 4, 5]]])


if __name__ == "__main__":
    unittest.main()
