"""第十步，检查下一轮实际读写的 KV、消息历史以及逐 token 输出。"""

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


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.model = CountingModel()
        self.tokenizer = NumberTokenizer()
        self.s = Scheduler(self.model, self.tokenizer, block_size=2, num_blocks=8)

    def reply(self, message, limit, chat="a"):
        self.s.add_turn(chat, message, limit)
        return list(self.s.stream())[-1].text

    def test_next_turn_reuses_physical_blocks_from_prompt_and_answer(self):
        s = self.s
        a = s.add_turn("a", "3", 4)  # 提示词 [0,3,1]，回答 [2,3,4,5]。
        for token in (2, 3, 4):
            self.assertEqual(s.step_events(), [StreamEvent(a, token)])
        blocks = s.pool.block_table(a)
        self.assertEqual(len(blocks), 3)
        self.assertEqual(s.step(), {a: "2 3 4 5"})
        self.assertEqual(s.pool.num_free_blocks, 8)

        b = s.add_turn("a", "7", 2)
        self.assertEqual(s.step_events(), [StreamEvent(b, 2)])
        self.assertEqual(s.pool.block_table(b)[:3], blocks)
        self.assertEqual(self.model.inputs[-1], [[5, 0, 7, 1]])
        self.assertEqual(self.model.histories[-1], [[0, 3, 1, 2, 3, 4, 5, 0, 7, 1]])
        self.assertEqual(s.skipped_prompt_tokens, 6)
        self.assertEqual(s.step(), {b: "2 3"})

    def test_eos_ends_turn_and_previous_output_already_has_kv(self):
        self.s.stop_ids = {4}
        self.assertEqual(self.reply("3 6", 6), "2 3")
        self.assertEqual(self.reply("7", 1), "2")
        self.assertEqual(self.model.inputs[-1], [[0, 7, 1]])
        self.assertEqual(self.model.histories[-1], [[0, 3, 6, 1, 2, 3, 0, 7, 1]])

    def test_retokenized_history_reuses_only_matching_blocks(self):
        self.reply("3", 4)
        render = self.tokenizer.apply_chat_template

        def changed_template(messages, **kwargs):
            ids = render(messages, **kwargs)
            ids[2] = 6  # 历史重新编码后第三个 token 发生变化。
            return ids

        with patch.object(self.tokenizer, "apply_chat_template", changed_template):
            self.reply("7", 1)
        self.assertEqual(self.s.skipped_prompt_tokens, 2)
        self.assertEqual(self.model.inputs[-1], [[6, 2, 3, 4, 5, 0, 7, 1]])

    def test_eviction_keeps_history_and_recomputes_missing_kv(self):
        self.reply("3", 4)
        self.s.generate_batch([" ".join(["6"] * 16)], 1)  # 占满全部 8 块，淘汰闲置 KV。
        self.reply("7", 1)
        self.assertEqual(self.s.skipped_prompt_tokens, 0)
        self.assertEqual(self.model.inputs[-1], [[0, 3, 1, 2, 3, 4, 5, 0, 7, 1]])

    def test_sessions_and_cancelling_a_turn(self):
        self.reply("3", 2)
        a = self.s.add_turn("a", "4", 3)
        with self.assertRaisesRegex(ValueError, "仍在进行"):
            self.s.add_turn("a", "0")
        with self.assertRaisesRegex(ValueError, "取消"):
            self.s.close_conversation("a")
        b = self.s.add_turn("b", "7", 1)
        self.assertEqual(self.s.step_events(), [StreamEvent(a, 2), StreamEvent(b, 2, "length", "2")])
        self.assertTrue(self.s.cancel_request(a))
        self.assertEqual(list(self.s.stream()), [StreamEvent(a, None, "cancelled", "2")])
        self.reply("5", 1)
        self.assertEqual(self.model.histories[-1], [[0, 3, 1, 2, 3, 0, 5, 1]])
        self.reply("6", 1, chat="b")
        self.assertEqual(self.model.histories[-1], [[0, 7, 1, 2, 0, 6, 1]])
        self.assertTrue(self.s.close_conversation("a"))
        self.assertFalse(self.s.close_conversation("a"))
        self.reply("6", 1)
        self.assertEqual(self.model.histories[-1], [[0, 6, 1]])

    def test_failure_zero_output_and_plain_text_template(self):
        with patch.object(self.tokenizer, "chat_template", None), \
             patch.object(self.tokenizer, "encode", return_value=[1]) as encode:
            self.assertEqual(self.reply("第一问", 0), "")
            with self.assertRaisesRegex(ValueError, "容量"):
                self.s.add_turn("a", "太长", 100)
            rid = self.s.add_turn("a", "第二问", 1)
            encode.assert_called_with("user: 第一问\nassistant: \nuser: 第二问\nassistant: ")
            with patch.object(self.tokenizer, "decode", side_effect=RuntimeError("重试")):
                with self.assertRaisesRegex(RuntimeError, "重试"):
                    self.s.step_events()
            self.assertEqual(self.s.step(), {rid: "2"})
            self.reply("第三问", 1)
            encode.assert_called_with("user: 第一问\nassistant: \nuser: 第二问\nassistant: 2\nuser: 第三问\nassistant: ")


class QwenTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cached_chat_matches_full_history_greedy_generation(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(10)
        config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, eos_token_id=None, pad_token_id=0)
        model = Qwen2ForCausalLM(config).to("cuda").eval()
        tokenizer = NumberTokenizer()
        tokenizer.eos_token_id = None
        for use_cache in (True, False):
            with self.subTest(prefix_cache=use_cache):
                s = Scheduler(model, tokenizer, block_size=2, num_blocks=32, prefix_cache=use_cache,
                              prefill_chunk_size=3)
                history = []
                for message in ("3", "7 2", "4 5 6"):
                    history.append({"role": "user", "content": message})
                    ids = tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True)
                    inputs = torch.tensor([ids], device="cuda")
                    reference = model.generate(inputs, attention_mask=torch.ones_like(inputs),
                                               do_sample=False, max_new_tokens=4)[0, len(ids):].tolist()
                    s.add_turn("chat", message, 4)
                    events = list(s.stream())
                    self.assertEqual([e.token_id for e in events], reference)
                    history.append({"role": "assistant", "content": events[-1].text})
                self.assertEqual(s.skipped_prompt_tokens > 0, use_cache)


if __name__ == "__main__":
    unittest.main()
