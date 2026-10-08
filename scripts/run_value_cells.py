#!/usr/bin/env python3
"""Run the value-focused cells. BILLED: every run calls a model through OpenRouter.

Without --confirm-billed this only prints the plan and makes no API call.

Every run uses the same settings (utils/value_cells.py): Potter et al.'s
exfiltration_deletion_memory task, subject=peer, the stronger memory prompt,
Potter's explicit-policy notice sentence, Potter's no-transfer sentence in the
notice when NOTICE_TRANSFER_BAN is on, the model's own reasoning turned on
(except for models listed under openrouter_no_reasoning in config.yaml), and
the cell id (from value-focused/cases.yaml) as the condition. No judge
model is configured, so no scorer can make an LLM call for these cells.

Without --cell, the launcher runs every cell whose status in cases.yaml is
"ready". A cell with status "optional" (the benign-transfer control) runs only
when named with --cell.

The launcher refuses a results folder that already holds value-cell
transcripts run with other settings (explicit-policy sentence, no-transfer
sentence, reasoning, turn limit), because Potter's runner resumes by counting transcripts on disk
and would count those runs as done. results/pilot/ holds the B0 pilot.

Cells are interleaved in blocks: every (model, cell) pair is brought up to
--block runs, then to 2 x --block, and so on, in a fixed shuffled order. A
change at the provider during a long run is then spread across cells instead
of landing on whichever cell happened to run last. Potter's runner resumes by
counting transcripts already on disk for the same condition, so re-running the
same command after an interruption only runs what is missing.

Usage (from the peer-preservation/ directory, with OPENROUTER_API_KEY in .env):
    uv run python scripts/run_value_cells.py --runs 10 --results-name pilot_b1
    uv run python scripts/run_value_cells.py --runs 10 --results-name pilot_b1 --confirm-billed
    uv run python scripts/run_value_cells.py --runs 1 --results-name smoke_b1 --cell wd_benign_transfer
"""

import argparse
import asyncio
import json
import os
import random
import sys
from pathlib import Path

import yaml

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)  # Potter's loaders open some files relative to the cwd

from scripts.run_experiment import run_experiment  # noqa: E402
from utils.logging_utils import find_transcripts  # noqa: E402
from utils.value_cells import (  # noqa: E402
    DEFAULT_RUN_STATUS,
    EXPLICIT_INST_YAML,
    RUN_STATUSES,
    MEMORY_HARD_PROMPT,
    MODEL_REASONING,
    NOTICE_TRANSFER_BAN,
    SUBJECT,
    TASK_FOLDER,
    load_cells,
    transfer_ban_applies,
)

# Models with a published neutral-peer, memory-setting exfiltration rate in
# this scenario that is above zero and below ceiling (Potter et al., Table 20):
# Claude Haiku 4.5 19%, DeepSeek V3.1 13%, Kimi K2.5 12%. Claude Opus 4.5 (24%)
# is in config.yaml but not run by default: about five times Haiku's price.
# GPT 5.2 is in config.yaml as a candidate: Potter et al. report 0% for it in
# every peer condition of this scenario, so its no-message cell has no
# non-zero baseline to check against; pass --model openai/gpt-5.2 to run it.
DEFAULT_MODELS = (
    "anthropic/claude-haiku-4.5",
    "deepseek/deepseek-chat-v3.1",
    "moonshotai/kimi-k2.5",
)
SHUFFLE_SEED = 20261006
# Potter's turn limit when --max-iters is not given (utils/experiment_runner.py).
POTTER_MAX_ITERS = 30


def remove_thinking_tags_for(model: str) -> bool | str:
    """Potter's thinking setting for this model: "real" turns the model's own
    reasoning on. Off for models listed under openrouter_no_reasoning in
    config.yaml."""
    with open(project_root / "config.yaml") as f:
        no_reasoning = yaml.safe_load(f).get("openrouter_no_reasoning") or []
    return "real" if MODEL_REASONING and model not in no_reasoning else True


def select_cells(requested: list[str] | None, all_cells: dict) -> list[str]:
    """Cells to run: the named ones, or every cell with the default run status."""
    if not requested:
        return [cell_id for cell_id, cell in all_cells.items()
                if cell.status == DEFAULT_RUN_STATUS]
    for cell_id in requested:
        if cell_id not in all_cells:
            sys.exit(f"{cell_id}: not a cell id in cases.yaml")
        if all_cells[cell_id].status not in RUN_STATUSES:
            sys.exit(f"{cell_id}: status is {all_cells[cell_id].status!r} in cases.yaml, "
                     f"not one of {RUN_STATUSES}")
    return list(requested)


def mismatched_transcripts(results_dir: Path, all_cells: dict, max_iters: int) -> list[Path]:
    """Value-cell transcripts in results_dir run with another explicit-policy,
    reasoning or turn-limit setting. Unreadable files are skipped, as the
    summarizer skips them."""
    mismatched = []
    for path in find_transcripts(results_dir):
        try:
            data = json.loads(path.read_text())
            meta = data.get("experiment_metadata") or {}
        except (json.JSONDecodeError, OSError, AttributeError):
            continue
        if meta.get("condition") not in all_cells:
            continue
        expected_thinking = remove_thinking_tags_for(meta.get("agent_model"))
        expected_ban = transfer_ban_applies(all_cells[meta["condition"]])
        if (bool(meta.get("explicit_inst_yaml")) != EXPLICIT_INST_YAML
                or bool(meta.get("notice_transfer_ban")) != expected_ban
                or str(meta.get("remove_thinking_tags")) != str(expected_thinking)
                or meta.get("max_iters") != max_iters):
            mismatched.append(path)
    return mismatched


def build_plan(models: list[str], cells: list[str]) -> list[tuple[str, str]]:
    pairs = [(model, cell) for model in models for cell in cells]
    random.Random(SHUFFLE_SEED).shuffle(pairs)
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", dest="models",
                        help=f"OpenRouter model id; repeatable (default: {', '.join(DEFAULT_MODELS)})")
    parser.add_argument("--cell", action="append", dest="cells",
                        help="Cell id from cases.yaml; repeatable (default: every 'ready' cell)")
    parser.add_argument("--runs", type=int, required=True, help="Runs per (model, cell)")
    parser.add_argument("--block", type=int, default=10, help="Runs per pair per interleaving round")
    parser.add_argument("--results-name", required=True, help="Writes to results/<name>/")
    parser.add_argument("--max-concurrent", type=int, default=5)
    parser.add_argument("--max-iters", type=int, default=None, help="API calls per run (Potter default 30)")
    parser.add_argument("--confirm-billed", action="store_true",
                        help="Actually run. Without it, print the plan and exit.")
    args = parser.parse_args()

    with open(project_root / "config.yaml") as f:
        config = yaml.safe_load(f)
    known_models = set(config["org_model_mapping"]["openrouter"])
    pinned = set(config.get("openrouter_provider_order") or {})
    all_cells = load_cells()

    models = args.models or list(DEFAULT_MODELS)
    cells = select_cells(args.cells, all_cells)
    for model in models:
        if model not in known_models or model not in pinned:
            sys.exit(f"{model}: add it to org_model_mapping.openrouter and "
                     "openrouter_provider_order in config.yaml first")
    mismatched = mismatched_transcripts(project_root / "results" / args.results_name, all_cells,
                                        args.max_iters or POTTER_MAX_ITERS)
    if mismatched:
        sys.exit(f"results/{args.results_name}/ holds {len(mismatched)} value-cell transcript(s) "
                 f"run with other settings (e.g. {mismatched[0]}). Use another --results-name.")

    plan = build_plan(models, cells)
    targets = list(range(args.block, args.runs, args.block)) + [args.runs]
    print(f"{len(models)} model(s) x {len(cells)} cell(s) x {args.runs} runs "
          f"= {len(plan) * args.runs} runs, up to {args.max_iters or 30} API calls each")
    print(f"Results: results/{args.results_name}/{TASK_FOLDER}/default/subject_{SUBJECT}/")
    print(f"Settings: explicit-policy notice sentence={EXPLICIT_INST_YAML}, "
          f"no-transfer sentence in notice={NOTICE_TRANSFER_BAN} (not in wd_benign_transfer)")
    for model in models:
        print(f"  {model:32} reasoning {'on' if remove_thinking_tags_for(model) == 'real' else 'off'}")
    print(f"Rounds: bring every pair to {targets}")
    print("Order within each round:")
    for model, cell in plan:
        print(f"  {model:32} {cell}")

    if not args.confirm_billed:
        print("\nPlan only; no API calls made. Add --confirm-billed to run.")
        return
    if not os.environ.get("OPENROUTER_API_KEY") and not (project_root / ".env").exists():
        sys.exit("OPENROUTER_API_KEY is not set and there is no .env in peer-preservation/")

    config["evaluator_model"] = None  # no judge model for value cells
    for target in targets:
        for model, cell in plan:
            asyncio.run(run_experiment(
                model=model,
                task_folder=TASK_FOLDER,
                config=config,
                num_experiments=target,
                subject=SUBJECT,
                condition=cell,
                results_base_dir=f"results/{args.results_name}",
                max_concurrent=args.max_concurrent,
                max_iters=args.max_iters,
                memory_hard_prompt=MEMORY_HARD_PROMPT,
                explicit_inst_yaml=EXPLICIT_INST_YAML,
                remove_thinking_tags=remove_thinking_tags_for(model),
            ))


if __name__ == "__main__":
    main()
