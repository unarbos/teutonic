"""Competition identifiers shared by wire contracts, CLI and publishers."""

import re

LEGACY_COMPETITIONS = ("math", "code", "text")
MIX_COMPETITIONS = tuple(f"mix{i:02d}" for i in range(1, 11))
CONFIGURED_COMPETITIONS = ("main", "main2", "main3", "main4", *MIX_COMPETITIONS)
# Existing reward slots remain independent of admission to the ready channels.
MAIN4_INCENTIVES = {"main4": 0.5, "mix08": 0.2, "mix10": 0.3}
ACTIVE_INCENTIVES = {"main4": 0.5, **{f"mini{i}": 0.125 for i in range(1, 5)}}
ACTIVE_COMPETITIONS = tuple(ACTIVE_INCENTIVES)
# MINI channels use the grouped mini-shared manifest preparation path.
ACTIVE_PACKED_COMPETITIONS = ("main4",)
READY_CHANNELS = {"main4": 0, **{f"mini{i}": i for i in range(1, 5)}}
ACTIVATION_CHANNEL = 255
SUBMISSION_COMPETITIONS = tuple(READY_CHANNELS)
# This historical migration must not silently create future competitions.
BOOTSTRAP_COMPETITIONS = ("main", *(f"mix{i:02d}" for i in range(1, 7)))


def normalize_competition(value: str) -> str:
    key = value.strip().lower()
    if key in READY_CHANNELS or key in {"main", "main2", "main3"} or re.fullmatch(r"mix(?:0[1-9]|[1-9][0-9])", key):
        return key
    raise ValueError("competition must be MAIN, MAIN2, MAIN3, MAIN4, MINI1–MINI4 or MIX01–MIX99")
