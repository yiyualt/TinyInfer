"""第九步，在服务器上检查逐 token 输出、轮次边界取消和共享 KV 的生命周期。"""

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import torch

from generate import Scheduler, StreamEvent, print_stream, text_deltas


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


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.model = CountingModel()
        self.tokenizer = NumberTokenizer()

    def scheduler(self, chunk=8, batch=2):
        return Scheduler(self.model, self.tokenizer, batch, block_size=2, num_blocks=8,
                         prefill_chunk_size=chunk)

    def test_prefill_is_quiet_then_each_output_token_arrives_once(self):
        s = self.scheduler(chunk=2)
        rid = s.add_request("1 2 3 4 5", 2)
        self.assertEqual(s.step_events(), [])
        self.assertEqual(s.step_events(), [])
        self.assertEqual(s.step_events(), [StreamEvent(rid, 6)])
        self.assertEqual(s.step_events(), [StreamEvent(rid, 7, "length", "6 7")])
        self.assertFalse(s.has_work)
        self.assertFalse(s.cancel_request(rid))
        self.assertEqual(s.generate_batch(["1 2 3 4 5"], 2), ["6 7"])

    def test_eos_and_zero_budget_have_no_extra_token(self):
        s = self.scheduler()
        empty = s.add_request("", 0)
        eos = s.add_request("8", 4)
        self.assertEqual(list(s.stream()), [StreamEvent(empty, None, "length", ""),
                                           StreamEvent(eos, None, "stop", "")])
        rid = s.add_request("7", 4)
        self.assertEqual(list(s.stream()), [StreamEvent(rid, 8), StreamEvent(rid, None, "stop", "8")])

    def test_cancel_queued_request_has_one_terminal_event(self):
        s = self.scheduler(batch=1)
        a = s.add_request("1", 2)
        self.assertEqual(s.step_events(), [StreamEvent(a, 2)])
        b = s.add_request("5", 3)
        self.assertTrue(s.cancel_request(b))
        self.assertFalse(s.cancel_request(b))
        self.assertFalse(s.cancel_request(999))
        self.assertEqual(list(s.stream()), [StreamEvent(b, None, "cancelled", ""),
                                           StreamEvent(a, 3, "length", "2 3")])
        self.assertEqual(self.model.inputs, [[[1]], [[2]]])

    def test_cancel_mid_prefill_releases_slots_and_keeps_published_prefix(self):
        s = self.scheduler(chunk=3)
        a = s.add_request("1 2 3 4 5", 2)
        self.assertEqual(s.step_events(), [])
        self.assertEqual(len(s.pool.block_table(a)), 2)
        self.assertTrue(s.cancel_request(a))
        self.assertEqual(s.pool.block_table(a), ())
        self.assertEqual(s.pool.num_free_blocks, 8)
        self.assertTrue(s.has_work)  # 只有取消通知待交付。
        self.assertEqual(list(s.stream()), [StreamEvent(a, None, "cancelled", "")])
        b = s.add_request("1 2 7", 1)
        self.assertEqual(s.step_events(), [StreamEvent(b, 8, "length", "8")])
        self.assertEqual(self.model.inputs, [[[1, 2, 3]], [[7]]])
        self.assertEqual(s.skipped_prompt_tokens, 2)

    def test_cancel_one_decoder_preserves_another_requests_shared_block(self):
        s = self.scheduler()
        a = s.add_request("1 2 3", 4)
        b = s.add_request("1 2 5", 3)
        self.assertEqual(s.step_events(), [StreamEvent(a, 4)])
        self.assertEqual(s.step_events(), [StreamEvent(a, 5), StreamEvent(b, 6)])
        shared = s.pool.block_table(a)[0]
        self.assertEqual(s.pool.block_table(b)[0], shared)
        self.assertTrue(s.cancel_request(a))
        self.assertTrue(s.pool.in_use(shared))
        self.assertEqual(list(s.stream()), [StreamEvent(a, None, "cancelled", "4 5"),
                                           StreamEvent(b, 7), StreamEvent(b, 8, "length", "6 7 8")])
        self.assertEqual(self.model.inputs[-2:], [[[6]], [[7]]])
        self.assertEqual(s.pool.num_free_blocks, 8)

    def test_retry_delivers_pending_cancel_and_committed_tokens_once(self):
        s = self.scheduler()
        a = s.add_request("1", 3)
        self.assertEqual(s.step_events(), [StreamEvent(a, 2)])
        b = s.add_request("4", 1)
        c = s.add_request("6", 1)
        s.cancel_request(c)
        with patch.object(self.tokenizer, "decode", side_effect=RuntimeError("重试")):
            with self.assertRaisesRegex(RuntimeError, "重试"):
                s.step_events()
        self.assertEqual(s.step_events(), [StreamEvent(c, None, "cancelled", ""),
                                           StreamEvent(a, 3), StreamEvent(b, 5, "length", "5")])
        self.assertEqual(s.step(), {a: "2 3 4"})

    def test_stream_demo_cancels_only_the_first_prompt(self):
        from tokenizers import Tokenizer, models

        self.tokenizer.backend_tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(10)}))
        s = self.scheduler()
        with patch("builtins.print") as printed:
            print_stream(s, ["1", "5"], max_new_tokens=3, cancel_after=1)
        lines = [call.args[0] for call in printed.call_args_list]
        self.assertIn("[1] cancelled", lines)
        self.assertIn("[2] length", lines)
        self.assertEqual(self.model.inputs, [[[1], [5]], [[6]], [[7]]])

    def test_cancel_during_forward_takes_effect_at_round_boundary(self):
        s = self.scheduler()
        rid = s.add_request("1", 4)
        entered, cancelling = Event(), Event()
        forward = self.model.forward

        def slow_forward(**kwargs):
            entered.set()
            self.assertTrue(cancelling.wait(10))
            return forward(**kwargs)

        def cancel():
            self.assertTrue(entered.wait(10))
            cancelling.set()
            return s.cancel_request(rid)

        with patch.object(self.model, "forward", slow_forward), ThreadPoolExecutor(1) as executor:
            result = executor.submit(cancel)
            self.assertEqual(s.step_events(), [StreamEvent(rid, 2)])
            self.assertTrue(result.result(timeout=10))
        self.assertEqual(list(s.stream()), [StreamEvent(rid, None, "cancelled", "2")])
        self.assertEqual(self.model.inputs, [[[1]]])


class TextTests(unittest.TestCase):
    def test_split_utf8_character_and_interleaved_requests(self):
        from tokenizers import Tokenizer, decoders, models

        backend = Tokenizer(models.BPE(vocab={"<0xE4>": 0, "<0xB8>": 1, "<0xAD>": 2, "x": 3}, merges=[]))
        backend.decoder = decoders.ByteFallback()
        tokenizer = SimpleNamespace(backend_tokenizer=backend)
        events = [StreamEvent(0, 0), StreamEvent(1, 3), StreamEvent(0, 1),
                  StreamEvent(0, 2), StreamEvent(1, None, "cancelled", "x"),
                  StreamEvent(0, 3, "length", "中x")]
        self.assertEqual([d for _, d in text_deltas(events, tokenizer)], ["", "x", "", "中", "", "x"])


if __name__ == "__main__":
    unittest.main()
