#!/usr/bin/env python3
"""Recompute NONAN repeatability for all 29 metadata-eligible participants."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import extend_nonan_reliability as reliability  # noqa: E402
import recompute_nonan as recompute  # noqa: E402


PARTICIPANTS = [
    'S009', 'S040', 'S081', 'S102', 'S107', 'S109', 'S110', 'S112', 'S116',
    'S120', 'S125', 'S127', 'S129', 'S130', 'S131', 'S135', 'S136', 'S137',
    'S138', 'S140', 'S141', 'S142', 'S143', 'S145', 'S146', 'S154', 'S156',
    'S157', 'S158',
]

if __name__ == '__main__':
    reliability.SUBJECTS = PARTICIPANTS
    sys.argv = [str(Path(__file__)), '--workers', '4']
    recompute.main()
