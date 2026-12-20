import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from score import norm_calls, read_jsonl, score


NAMES = ["base", "three_shot", "attention8", "lora8", "lora16", "qlora8", "final"]
FIELDS = ["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"]
COLORS = ["#8397a7", "#496481", "#5092b6", "#008780", "#df8d3b", "#9d6097", "#1a3458"]


def read(path):
    rows, bad = read_jsonl(path)
    if bad or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Проблема с форматом или id в {path}")
    return rows


def metrics(name, refs):
    answers = read(f"results/dev_{name}.jsonl")
    result = score(answers, refs)
    if result["missing"] or result["extra_ids"]:
        raise ValueError(name)
    by_id = {r["id"]: r["calls"] for r in answers}
    hits = total = 0
    for row in refs:
        gold = Counter(norm_calls(row["answers"]))
        got = Counter(norm_calls(by_id[row["id"]]) or [])
        hits += (gold & got).total()
        total += gold.total()
    stats = {"trainable_params": 0, "train_minutes": 0, "peak_memory_gb": None}
    if name not in NAMES[:2]:
        stats = json.loads(Path(f"results/{name}/stats.json").read_text())
    return {
        **stats,
        "name": name,
        "dev_accuracy": result["accuracy"],
        "name_accuracy": result["name_accuracy"],
        "valid_share": result["valid_share"],
        "with_tools": result["by_group"]["с инструментом"][0],
        "without_tools": result["by_group"]["без инструмента"][0],
        "call_recall": hits / total,
        "errors": Counter(r["reason"] for r in result["details"] if not r["correct"]),
    }


def plot(rows):
    separate = rows[-1]["name"] == "final"
    fig, axes = plt.subplots(
        1,
        3 if separate else 2,
        figsize=(14 if separate else 11, 4.2),
        layout="constrained",
    )
    bars = axes[-1]
    for i, row in enumerate(rows):
        name = row["name"]
        if name in NAMES[:2]:
            continue
        path = Path(f"results/{name}/history.jsonl")
        history = [json.loads(s) for s in path.read_text().splitlines()]
        axis = axes[1] if name == "final" else axes[0]
        axis.plot(
            [h["step"] for h in history],
            [h["loss"] for h in history],
            color=COLORS[i],
            lw=1.5,
            label=name,
        )
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].set(
        title="Сравнение адаптеров", xlabel="Шаг оптимизатора", ylabel="Loss по ответу"
    )
    if separate:
        axes[1].set(
            title="Итоговый адаптер", xlabel="Шаг оптимизатора", ylabel="Loss по ответу"
        )
    for i, row in enumerate(rows):
        value = row["call_recall"] * 100
        bars.barh(i, value, color=COLORS[i], height=0.63)
        bars.text(value + 1, i, f"{value:.2f}", va="center", fontsize=9)
    bars.set_yticks(range(len(rows)), [r["name"] for r in rows])
    bars.set(title="Полнота вызовов на dev", xlabel="Recall, %", xlim=(0, 110))
    bars.invert_yaxis()
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="x" if axis is bars else "y", color="#e2e8ef")
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig("learning.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", action="store_true")
    args = parser.parse_args()
    refs = read("data/dev.jsonl")
    names = NAMES[:-1] if args.comparison else NAMES
    rows = [metrics(name, refs) for name in names]
    with open("experiments.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: f"{row[key]:.2f}" if isinstance(row[key], float) else row[key]
                    for key in FIELDS
                }
            )
            print(f"{row['name']}  {row['dev_accuracy']:.2%}  {row['errors']}")
    Path("results/metrics.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False)
    )
    plot(rows)
    if not args.comparison:
        inputs = read("data/test_inputs.jsonl")
        for path in ["test_answers_base.jsonl", "test_answers.jsonl"]:
            answers = read(path)
            if {r["id"] for r in answers} != {r["id"] for r in inputs}:
                raise ValueError(path)
            valid = sum(norm_calls(r["calls"]) is not None for r in answers)
            print(f"{path}: {valid}/{len(inputs)}")


if __name__ == "__main__":
    main()
