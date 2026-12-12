"""TinyInfer 第三步：在单张 GPU 上为同一个 prompt 采样多条回答。"""

import argparse
import math

import torch


@torch.inference_mode()
def generate_many(
    model, tokenizer, prompt: str, max_new_tokens: int = 32, *,
    num_return_sequences: int = 1, temperature: float = 1.0, seed: int | None = None,
) -> list[str]:
    """逐条生成回答。temperature 为 0 时使用贪心解码。"""
    if num_return_sequences < 1:
        raise ValueError("num_return_sequences 必须大于或等于 1")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须是大于或等于 0 的有限数")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须大于或等于 0")
    if max_new_tokens == 0:
        return [""] * num_return_sequences

    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError("generate_many 需要 CUDA 上的模型")
    prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    if prompt_ids.shape[1] == 0:
        raise ValueError("prompt 编码后至少需要一个 token")

    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    stop_ids = set(eos_ids or [])

    # 整次调用只初始化一次随机数生成器，每条回答接着往后抽样。
    rng = None if seed is None else torch.Generator(device=device).manual_seed(seed)
    model.eval()
    answers = []
    for _ in range(num_return_sequences):
        input_ids = prompt_ids
        past_key_values = None
        generated_ids = []
        for _step in range(max_new_tokens):
            output = model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True)
            past_key_values = output.past_key_values
            if past_key_values is None:
                raise RuntimeError("模型开启 use_cache 后需要返回 past_key_values")
            logits = output.logits[:, -1, :]
            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits.float() / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1, generator=rng)
            del output, logits

            token_id = next_id.item()
            if token_id in stop_ids:
                break
            generated_ids.append(token_id)
            input_ids = next_id
        answers.append(tokenizer.decode(generated_ids, skip_special_tokens=True))
    return answers


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 32) -> str:
    """沿用前两阶段的单回答贪心接口。"""
    return generate_many(model, tokenizer, prompt, max_new_tokens, temperature=0)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="模型目录或 Hugging Face 模型名")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--num-return-sequences", type=int, default=1, help="生成几条回答")
    parser.add_argument("--temperature", type=float, help="默认单回答用 0，多回答用 1")
    parser.add_argument("--seed", type=int, help="可选的采样随机种子")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        parser.exit(1, "TinyInfer 需要 CUDA GPU。\n")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to("cuda")
    temperature = args.temperature
    if temperature is None:
        temperature = 0.0 if args.num_return_sequences == 1 else 1.0
    answers = generate_many(
        model, tokenizer, args.prompt, args.max_new_tokens,
        num_return_sequences=args.num_return_sequences, temperature=temperature, seed=args.seed,
    )
    for index, answer in enumerate(answers, start=1):
        if len(answers) > 1:
            print(f"[回答 {index}]")
        print(args.prompt + answer)


if __name__ == "__main__":
    main()
