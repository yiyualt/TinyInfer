"""TinyInfer 第五步，在单张 CUDA GPU 上按轮调度请求。"""

import argparse

from scheduler import Scheduler


def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int = 32,
                   *, max_batch_size: int = 4) -> list[str]:
    """提交一组请求。完成顺序可以变化，返回文本仍按输入顺序排列。"""
    if isinstance(prompts, str):
        raise TypeError("prompts 应为字符串列表")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须大于或等于 0")
    scheduler = Scheduler(model, tokenizer, max_batch_size)
    ids = [scheduler.add_request(prompt, max_new_tokens) for prompt in prompts]
    answers = {}
    while scheduler.has_work:
        answers.update(scheduler.step())
    return [answers[request_id] for request_id in ids]


def generate(model, tokenizer, prompt: str, max_new_tokens: int = 32) -> str:
    return generate_batch(model, tokenizer, [prompt], max_new_tokens)[0]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--max-batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to("cuda")
    answers = generate_batch(model, tokenizer, args.prompt, args.max_new_tokens,
                             max_batch_size=args.max_batch_size)
    for index, (prompt, answer) in enumerate(zip(args.prompt, answers), start=1):
        print(f"[{index}] {prompt}{answer}")


if __name__ == "__main__":
    main()
