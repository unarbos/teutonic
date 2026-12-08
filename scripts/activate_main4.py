#!/usr/bin/env python3
"""Preview the MAIN3 to MAIN4 cutover, or activate it with --apply."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.activate_main3 import run
from teutonic.weights.policy import begin_main4


def main():
    run("main3", "main4", begin_main4, "deployment/main4/collection.json")


if __name__ == "__main__":
    main()
