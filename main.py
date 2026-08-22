"""Command-line entry point for the research pipeline."""

import argparse

from src.pipelines.pipeline import run_research_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Research a topic with local Ollama and web sources."
    )
    parser.add_argument("topic", help="Topic or question to research")
    parser.add_argument(
        "--sources",
        type=int,
        default=3,
        help="Number of search results to read (default: 3)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_research_pipeline(args.topic, max_sources=args.sources)


if __name__ == "__main__":
    main()
