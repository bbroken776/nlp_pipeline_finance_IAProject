import sys
from datetime import datetime


def _current_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_banner(message: str) -> None:
    print()
    separator = "=" * 60
    print(f"{separator}\n{message}\n{separator}")


def log_section_header(message: str) -> None:
    print()
    separator = "-" * 60
    print(f"{separator}\n{message}\n{separator}")


def log_info(message: str) -> None:
    print(f"[INFO {_current_timestamp()}] {message}")


def log_warning(message: str) -> None:
    print(f"[WARN {_current_timestamp()}] {message}", file=sys.stderr)


def log_error(message: str) -> None:
    print(f"[ERROR {_current_timestamp()}] {message}", file=sys.stderr)
