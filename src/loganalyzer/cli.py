"""Command line tool: loganalyzer detect | ask | evaluate."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from loganalyzer.assistant import LocalLLM, build_prompt
from loganalyzer.config import Config, load_config
from loganalyzer.detection import DETECTORS, create_detector, top_anomalies
from loganalyzer.parsing import load_log
from loganalyzer.retrieval import Retriever, load_embedder, load_notes


def find_anomalies(
    path: str, detector: str, contamination: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the whole log, and its unusual rows with their scores."""
    log = load_log(path)
    if log.empty:
        raise ValueError(f"The log file is empty: {path}")
    scores = create_detector(detector).fit(log["message"]).score(log["message"])
    rows = top_anomalies(scores, contamination)
    return log, log.iloc[rows].assign(score=scores[rows])


def detect(args: argparse.Namespace, config: Config) -> None:
    """Print the unusual entries of a log."""
    log, found = find_anomalies(args.file, args.detector, args.contamination)
    print(f"{len(found)} of {len(log)} entries look unusual ({args.detector})")
    for row in found.head(args.limit).itertuples():
        time = "(no time)" if pd.isna(row.timestamp) else f"{row.timestamp:%Y-%m-%d %H:%M:%S}"
        first_line = row.message.partition("\n")[0]
        print(f"{row.score:7.3f}  {time}  {first_line[:120]}")
    if args.output:
        found.to_csv(args.output, index_label="row")
        print(f"Saved to {args.output}")


def ask(args: argparse.Namespace, config: Config) -> None:
    """Answer a question with the notes, the log and the local LLM."""
    # Load the LLM first, so a missing model is reported before the slow work.
    llm = None if args.no_llm else LocalLLM(config.model_path, config.threads)
    lines: list[str] = []
    if args.log:
        _, found = find_anomalies(args.log, args.detector, args.contamination)
        lines = found["message"].head(5).tolist()
    retriever = Retriever(load_notes(config.knowledge_dir), load_embedder(config.embedder_path))
    matches = retriever.search("\n".join([args.question, *lines]))

    print("Notes used:")
    for note, similarity in matches:
        print(f"  {similarity:.2f}  {note.title} ({note.source})")
    if llm is None:
        for note, _ in matches:
            print(f"\n{note.title}\n{note.text}")
    else:
        print("\n" + llm.ask(build_prompt(args.question, [note for note, _ in matches], lines)))


def evaluate(args: argparse.Namespace, config: Config) -> None:
    """Measure all detectors and save every run."""
    from loganalyzer import evaluation

    results = evaluation.evaluate(
        load_log(args.file or config.data_dir / "BGL.log", args.max_lines)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(evaluation.summarise(results).round(3).to_string())
    print(f"Saved to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    """Describe the commands and their options."""
    parser = argparse.ArgumentParser(
        prog="loganalyzer", description="Private, offline log analysis"
    )
    parser.add_argument("--config", default="config.yaml", help="settings file")
    parser.add_argument("-v", "--verbose", action="store_true", help="show progress")
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--detector", choices=DETECTORS, default="isolation-forest")
    shared.add_argument("--contamination", type=float, default=0.02, help="share of rows to flag")

    cmd = commands.add_parser("detect", parents=[shared], help="find unusual entries in a log")
    cmd.add_argument("file")
    cmd.add_argument("--limit", type=int, default=20, help="entries to print")
    cmd.add_argument("--output", type=Path, help="save all unusual entries as CSV")
    cmd.set_defaults(run=detect)

    cmd = commands.add_parser("ask", parents=[shared], help="ask the local assistant")
    cmd.add_argument("question")
    cmd.add_argument("--log", help="also use the most unusual entries of this log")
    cmd.add_argument("--no-llm", action="store_true", help="only show the matching notes")
    cmd.set_defaults(run=ask)

    cmd = commands.add_parser("evaluate", help="measure all detectors on a labelled log")
    cmd.add_argument("file", nargs="?", help="default: the downloaded BGL.log")
    cmd.add_argument("--max-lines", type=int, help="use only the first N lines")
    cmd.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    cmd.set_defaults(run=evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line tool and return its exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("loganalyzer").setLevel(logging.INFO if args.verbose else logging.WARNING)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # some Windows consoles lack some characters
    load_dotenv(".env")
    try:
        args.run(args, load_config(args.config))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
