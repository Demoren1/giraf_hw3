import argparse
import random

from predict import compact, prompt, without_tools
from runtime import DEVICE, SEED, base_model, read_rows, save_rows, tokenizer, torch
from training import Resources, lora, save_adapter

from peft import get_peft_model
from torch.nn import functional as F
from transformers import get_cosine_schedule_with_warmup, set_seed


VARIANTS = {
    "attention8": (8, False),
    "lora8": (8, True),
    "lora16": (16, True),
    "qlora8": (8, True),
}
BATCH = 8


def dataset(tok, count):
    rng = random.Random(SEED)
    train = read_rows("data/train.jsonl")
    negatives = [without_tools(r) for r in train]
    negatives = [r for r in negatives if r["tools"]]
    n = round(count * 0.20)
    rows = rng.sample(train, count - n) + rng.sample(negatives, n)
    rng.shuffle(rows)
    examples = []
    for row in rows:
        prefix = tok.encode(prompt(tok, row), add_special_tokens=False)
        answer = tok.encode(compact(row["answers"]), add_special_tokens=False)
        examples.append((prefix, answer + [tok.eos_token_id]))
    examples.sort(key=lambda x: len(x[0]) + len(x[1]))
    batches = [examples[i : i + BATCH] for i in range(0, count, BATCH)]
    rng.shuffle(batches)
    return batches


def batch_loss(model, batch, pad):
    width = max(len(p) + len(a) for p, a in batch) - 1
    keep = max(len(a) for _, a in batch)
    inputs, masks, targets = [], [], []
    for prefix, answer in batch:
        tokens = prefix + answer[:-1]
        left = width - len(tokens)
        inputs.append([pad] * left + tokens)
        masks.append([0] * left + [1] * len(tokens))
        targets.append([-100] * (keep - len(answer)) + answer)
    output = model(
        input_ids=torch.tensor(inputs, device=DEVICE),
        attention_mask=torch.tensor(masks, device=DEVICE),
        logits_to_keep=keep,
        use_cache=False,
    )
    return F.cross_entropy(
        output.logits.float().flatten(0, 1),
        torch.tensor(targets, device=DEVICE).flatten(),
        reduction="sum",
    )


def fit(model, tok, batches, args):
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    schedule = get_cosine_schedule_with_warmup(
        optimizer, max(1, round(0.06 * len(batches))), len(batches)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    model.train()
    history = []
    for step, batch in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        tokens = sum(len(a) for _, a in batch)
        total = torch.zeros((), device=DEVICE)
        for start in range(0, len(batch), args.micro_batch):
            part = batch[start : start + args.micro_batch]
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = batch_loss(model, part, tok.pad_token_id) / tokens
            scaler.scale(loss).backward()
            total += loss.detach()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        lr = schedule.get_last_lr()[0]
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if not torch.isfinite(total):
            raise FloatingPointError(f"Неконечный loss на шаге {step}")
        history.append(
            {
                "step": step,
                "loss": total.item(),
                "grad_norm": norm.item(),
                "lr": lr,
                "answer_tokens": tokens,
            }
        )
        print(f"{step}/{len(batches)}   loss={total.item():.2f}", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default="lora8")
    parser.add_argument("--name")
    parser.add_argument("--examples", type=int, default=256)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    if args.examples % BATCH or not BATCH <= args.examples <= 6248:
        parser.error("Нужно от 8 до 6248 примеров с шагом 8")
    if args.micro_batch < 1 or BATCH % args.micro_batch:
        parser.error("Микробатч должен делить 8")
    name = args.name or args.variant
    set_seed(SEED)
    tok = tokenizer()
    batches = dataset(tok, args.examples)
    rank, all_layers = VARIANTS[args.variant]
    model = get_peft_model(base_model(training=True), lora(rank, all_layers))
    quantized = 0
    if args.variant == "qlora8":
        from nf4 import quantize

        quantized = quantize(model)
        if not quantized:
            raise RuntimeError("Не нашлось линейных слоёв для NF4")
        if DEVICE == "mps":
            torch.mps.empty_cache()
        else:
            torch.cuda.empty_cache()
    with Resources() as usage:
        history = fit(model, tok, batches, args)
    save_adapter(model, name)
    save_rows(f"results/{name}/history.jsonl", history)
    usage.record(
        name,
        model,
        examples=args.examples,
        steps=len(batches),
        lr=args.lr,
        rank=rank,
        alpha=2 * rank,
        variant=args.variant,
        micro_batch=args.micro_batch,
        nf4_layers=quantized,
    )


if __name__ == "__main__":
    main()
