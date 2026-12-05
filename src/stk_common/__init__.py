"""Training-only code shared by the actors (dagger_actor, rlpd_actor, ...).

Never uploaded to ML-Arena: only an actor's own folder is. Inference code
(networks, observation encoding) must stay inside each actor folder.

Import with absolute imports and run with ``PYTHONPATH=src``.
"""

from pathlib import Path

#: Repository root (src/stk_common/__init__.py -> parents[2])
ROOT = Path(__file__).resolve().parents[2]
#: src/ folder of the course repository with the hand-coded experts
DEFAULT_COURSE_SRC = ROOT.parent / "tme" / "pystk_project" / "src"
