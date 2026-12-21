import argparse
import json
from pathlib import Path

from calorie_counter.runtime import LocalModel, RuntimeConfig
from calorie_counter.service import MealService


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Local meal extraction and calorie experiment")
    commands = root.add_subparsers(dest="command", required=True)
    for command in ("serve", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument(
            "--model", required=True, help="Downloaded local base or merged model path"
        )
        sub.add_argument("--backend", choices=("mlx", "transformers"), default="mlx")
        sub.add_argument("--adapter", help="MLX adapter directory. Omit for the baseline.")
        sub.add_argument("--max-tokens", type=int, default=512)
        if command == "serve":
            sub.add_argument("--port", type=int, default=7860)
        else:
            sub.add_argument("--cases", type=Path, default=Path("data/heldout.jsonl"))
            sub.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare-data")
    prepare.add_argument("--source", type=Path, required=True, help="Pinned TASTEset.csv")
    prepare.add_argument("--heldout", type=Path, default=Path("data/heldout.jsonl"))
    prepare.add_argument("--output", type=Path, default=Path("data/prepared"))
    prepare.add_argument("--seed", type=int, default=42)
    train = commands.add_parser("train")
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--data", type=Path, default=Path("data/prepared"))
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--config", type=Path, default=Path("configs/lora.yaml"))
    train.add_argument("--iters", type=int, help="Training override, positive integer updates")
    return root


def main(argv: list[str] | None = None):
    args = parser().parse_args(argv)
    if args.command == "prepare-data":
        from calorie_counter.data import prepare

        result = prepare(args.source, args.heldout, args.output, args.seed)
        print(json.dumps(result, indent=2))
    elif args.command == "train":
        from calorie_counter.training import train

        result = train(args.model, args.data, args.output, args.config, args.iters)
        print(json.dumps(result, indent=2))
    else:
        model = LocalModel(
            RuntimeConfig(
                args.model,
                args.backend,
                args.adapter,
                args.max_tokens,
                retry_invalid_extraction=args.command == "serve",
            )
        )
        service = MealService(model)
        if args.command == "serve":
            from calorie_counter.app import launch

            launch(service, args.port)
        else:
            from calorie_counter.evaluation import evaluate_file

            result = evaluate_file(service, args.cases, args.output, model.metadata())
            print(
                json.dumps(
                    {
                        "output": str(args.output),
                        "counts": result["counts"],
                        "rates": result["rates"],
                    },
                    indent=2,
                )
            )
