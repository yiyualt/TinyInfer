"""TinyInfer 第四步，在单张 CUDA GPU 上对一批 prompt 做贪心生成。"""

import argparse

import torch


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int = 32) -> list[str]:
    """同批请求一起开始，各自遇到 EOS 时停止输出，按输入顺序返回新增文本。"""
    if isinstance(prompts, str):
        raise TypeError("prompts 应为字符串列表，单条文本可调用 generate")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须大于或等于 0")
    if not prompts or max_new_tokens == 0:
        return [""] * len(prompts)

    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError("generate_batch 需要 CUDA 上的模型")
    encoded = [tokenizer.encode(prompt) for prompt in prompts]
    if any(len(ids) == 0 for ids in encoded):
        raise ValueError("每个 prompt 编码后至少需要一个 token")

    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    stop_ids = torch.tensor(eos_ids or [], dtype=torch.long, device=device)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = eos_ids[0] if eos_ids else 0

    # 左填充使最后一列都是 prompt 的最后一个 token。按长度构造 mask，
    # 即使 pad_id 与 eos_token_id 相同，也保留 prompt 内真实的 EOS。
    width = max(map(len, encoded))
    left_pads = [width - len(ids) for ids in encoded]
    input_ids = torch.tensor(
        [[pad_id] * pad + ids for pad, ids in zip(left_pads, encoded)],
        dtype=torch.long, device=device,
    )
    columns = torch.arange(width, device=device)
    attention_mask = (columns >= input_ids.new_tensor(left_pads)[:, None]).long()
    position_ids = (attention_mask.cumsum(dim=1) - 1).clamp_min(0)

    model.eval()
    cache = None
    finished = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    answer_lengths = input_ids.new_zeros(len(prompts))
    generated = []
    for step in range(max_new_tokens):
        output = model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=cache, use_cache=True, logits_to_keep=1,
        )
        cache = output.past_key_values
        if cache is None:
            raise RuntimeError("模型开启 use_cache 后需要返回 past_key_values")
        next_ids = output.logits[:, -1, :].argmax(dim=-1)
        del output

        generated.append(next_ids)
        finished |= torch.isin(next_ids, stop_ids)
        answer_lengths += ~finished
        if step + 1 == max_new_tokens or finished.all().item():
            break

        # 静态 batch 的行数固定。已结束的行继续输入占位 token，
        # 其输出长度已固定。每条活跃序列沿用自己的逻辑位置。
        input_ids = next_ids.masked_fill(finished, pad_id).unsqueeze(1)
        position_ids = position_ids[:, -1:] + 1
        attention_mask = torch.cat((attention_mask, torch.ones_like(input_ids)), dim=1)

    token_rows = torch.stack(generated, dim=1).tolist()
    return [
        tokenizer.decode(ids[:length], skip_special_tokens=True)
        for ids, length in zip(token_rows, answer_lengths.tolist())
    ]


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 32) -> str:
    """沿用单条 prompt 的贪心生成接口。"""
    return generate_batch(model, tokenizer, [prompt], max_new_tokens)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="模型目录或 Hugging Face 模型名")
    parser.add_argument("--prompt", action="append", required=True, help="每条输入写一个 --prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        parser.exit(1, "请在配有 CUDA GPU 的服务器上运行。\n")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to("cuda")
    answers = generate_batch(model, tokenizer, args.prompt, args.max_new_tokens)
    for index, (prompt, answer) in enumerate(zip(args.prompt, answers), start=1):
        print(f"[{index}] {prompt}{answer}")


if __name__ == "__main__":
    main()
