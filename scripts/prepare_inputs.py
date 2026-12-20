"""Export only practice inputs to JSONL; never copy gold labels to retrieval."""

import argparse
from pathlib import Path

from solution.data_loader import load_evaluation_data


def prepare_inputs(gold_path, output_path):
    source, output = Path(gold_path), Path(output_path)
    if source.resolve() == output.resolve():
        raise ValueError("Dataset and output paths must differ")
    cases = load_evaluation_data(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for case in cases:
            stream.write(case.input.model_dump_json(exclude_unset=True) + "\n")
    return len(cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default="data/tickets/practice_tickets.json")
    parser.add_argument("--out", default="my_tickets.jsonl")
    args = parser.parse_args()
    print(f"Wrote {prepare_inputs(args.gold, args.out)} input tickets to {args.out}")


if __name__ == "__main__":
    main()
