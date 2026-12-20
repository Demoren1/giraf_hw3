import argparse
import json
from functools import lru_cache, partial

from runtime import chat, predict, read_rows
from score import norm_calls


LIMIT = 192
SYSTEM = (
    "Select the tools needed for the request. Return only a JSON array "
    'of calls: [{"name":"function_name","arguments":{"parameter":value}}]. '
    "Use only listed names. Preserve types and make a separate call for "
    "each requested item. Omit unspecified optional arguments. If no "
    "listed tool can do the requested task, return []."
)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def request(row):
    return f"Tools: {compact(row['tools'])}\nRequest: {row['query']}"


def without_tools(row):
    names = {call["name"] for call in row["answers"]}
    tools = [tool for tool in row["tools"] if tool["name"] not in names]
    return {**row, "tools": tools, "answers": []}


@lru_cache
def demonstrations():
    train = {r["id"]: r for r in read_rows("data/train.jsonl")}
    examples = [train["tr_1755"], without_tools(train["tr_2124"]), train["tr_3523"]]
    messages = []
    for row in examples:
        messages.extend(
            [
                {"role": "user", "content": request(row)},
                {"role": "assistant", "content": compact(row["answers"])},
            ]
        )
    return messages


def prompt(tok, row, shots=0):
    messages = [{"role": "system", "content": SYSTEM}]
    if shots == 3:
        messages.extend(demonstrations())
    messages.append({"role": "user", "content": request(row)})
    return chat(tok, messages)


def parse(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    try:
        calls = json.loads(text)
        json.dumps(calls, allow_nan=False)
    except ValueError:
        calls = None
    if norm_calls(calls) is None:
        return {"calls": None}
    for call in calls:
        args = call.get("arguments", {})
        for key, value in args.items():
            field = key.lower().replace("_", "").replace("-", "")
            if not field.endswith(("apikey", "secret")):
                continue
            if (
                isinstance(value, str)
                and len(value) >= 16
                and not value.lower().startswith("your_")
            ):
                args[key] = "[REDACTED]"
    return {"calls": calls}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--shots", type=int, choices=[0, 3], default=0)
    parser.add_argument("--engine", choices=["torch", "mlx"], default="torch")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    predict(args, partial(prompt, shots=args.shots), parse, LIMIT)


if __name__ == "__main__":
    main()
