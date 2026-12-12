"""单 GPU 投机解码：草稿模型逐个提议，目标模型一次验证整段。"""

import argparse
import math

import torch


def _uncached_ids(tokens, cache):
    start = 0 if cache is None else cache.get_seq_length()
    return tokens[:, start:]


@torch.inference_mode()
def generate(
    model, tokenizer, prompt: str, max_new_tokens: int = 32, *,
    draft_model, draft_tokens: int = 4, temperature: float = 0.0, seed: int | None = None,
) -> str:
    """两个模型须使用相同的 token ID。草稿取贪心预测，输出由目标模型决定。"""
    if max_new_tokens < 0 or draft_tokens < 1:
        raise ValueError("max_new_tokens 必须非负，draft_tokens 至少为 1")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须是非负有限数")
    if max_new_tokens == 0:
        return ""

    target_embedding = model.get_input_embeddings()
    draft_embedding = draft_model.get_input_embeddings()
    device = target_embedding.weight.device
    if device.type != "cuda" or draft_embedding.weight.device != device:
        raise ValueError("目标模型和草稿模型需要放在同一张 CUDA GPU 上")
    tokens = tokenizer.encode(prompt, return_tensors="pt").to(device)
    prompt_length = tokens.shape[1]
    if prompt_length == 0:
        raise ValueError("prompt 编码后至少需要一个 token")

    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])
    rng = None if seed is None else torch.Generator(device=device).manual_seed(seed)
    model.eval()
    draft_model.eval()
    target_cache = draft_cache = None
    generated = []
    # 词表可能有不同数量的填充行。草稿无法读取的 ID 由目标模型单独续写。
    can_draft = tokens.max().item() < draft_embedding.num_embeddings

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        proposals = []
        if can_draft and remaining > 1:
            draft_input = _uncached_ids(tokens, draft_cache)
            for _ in range(min(draft_tokens, remaining - 1)):
                out = draft_model(input_ids=draft_input, past_key_values=draft_cache,
                                  use_cache=True, logits_to_keep=1)
                draft_cache = out.past_key_values
                draft_input = out.logits[:, -1, :target_embedding.num_embeddings].argmax(-1, keepdim=True)
                proposals.append(draft_input)

        # 最后 k+1 个位置分别预测 k 个草稿 token 和一个额外 token。
        count = len(proposals)
        verify_input = torch.cat([_uncached_ids(tokens, target_cache), *proposals], dim=1)
        out = model(input_ids=verify_input, past_key_values=target_cache,
                    use_cache=True, logits_to_keep=count + 1)
        target_cache = out.past_key_values
        logits = out.logits[0]
        if temperature == 0:
            choices = logits.argmax(dim=-1)
        else:
            probs = torch.softmax(logits.float() / temperature, dim=-1)
            choices = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(-1)
        verified = choices.tolist()

        candidates = torch.cat(proposals, dim=1)[0].tolist() if proposals else []
        accepted = 0
        while accepted < count and candidates[accepted] == verified[accepted]:
            accepted += 1
        # 一致的前缀可以提交；接着提交目标模型的纠正 token 或额外 token。
        for token_id in verified[:accepted + 1]:
            if token_id in stop_ids:
                return tokenizer.decode(generated, skip_special_tokens=True)
            generated.append(token_id)

        valid_length = tokens.shape[1] + accepted
        target_cache.crop(valid_length)
        if proposals:
            draft_cache.crop(valid_length)
        can_draft = can_draft and verified[accepted] < draft_embedding.num_embeddings
        tokens = torch.cat([tokens, choices[:accepted + 1].unsqueeze(0)], dim=1)

    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="目标模型目录或模型名")
    parser.add_argument("--draft-model", required=True, help="使用同一词表的草稿模型目录或模型名")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--draft-tokens", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        parser.exit(1, "投机解码需要 CUDA GPU。\n")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    draft_tokenizer = AutoTokenizer.from_pretrained(args.draft_model)
    if tokenizer.get_vocab() != draft_tokenizer.get_vocab():
        parser.error("草稿模型和目标模型的词表及 token ID 映射必须一致")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to("cuda")
    draft = AutoModelForCausalLM.from_pretrained(args.draft_model, dtype="auto").to("cuda")
    answer = generate(
        model, tokenizer, args.prompt, args.max_new_tokens, draft_model=draft,
        draft_tokens=args.draft_tokens, temperature=args.temperature, seed=args.seed,
    )
    print(args.prompt + answer)


if __name__ == "__main__":
    main()
