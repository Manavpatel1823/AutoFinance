import sys

from auto_finance.actions import analyze_stock, manage_portfolio
from auto_finance.base import handler


def main(raw_args):
    actions = [analyze_stock, manage_portfolio]

    handler.handle(
        prog="python3 -m auto_finance.cli",
        description="The stock market portfolio management with genai.",
        actions=actions,
        raw_args=raw_args,
    )


def cli():
    """Console script entry point (no-arg)."""
    main(sys.argv[1:])


if __name__ == "__main__":
    main(sys.argv[1:])
