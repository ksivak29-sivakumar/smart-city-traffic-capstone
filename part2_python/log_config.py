"""Logging configuration - called ONLY from entry-point scripts (run_all.py, pipeline.py/__main__, the CLI).

Library modules never attach handlers; they just do ``logger = logging.getLogger(__name__)``.
Output goes to BOTH the console (stderr) and a log file, formatted as: timestamp | level | module | message.
"""
import logging
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_file: Path, debug: bool = False, mode: str = "w") -> None:
    """debug=False -> INFO and above (normal runs); debug=True -> DEBUG intermediate values are logged too."""
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, mode=mode, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root = logging.getLogger()
    root.handlers.clear()                     # avoid duplicate lines if called twice
    root.setLevel(level)
    root.addHandler(console)
    root.addHandler(file_handler)
    for noisy in ("matplotlib", "PIL", "fontTools"):          # keep DEBUG mode about OUR intermediate values
        logging.getLogger(noisy).setLevel(logging.WARNING)
