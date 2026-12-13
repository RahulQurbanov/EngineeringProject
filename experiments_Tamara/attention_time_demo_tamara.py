"""
Pointer to the project's single implementation of the time rules:
data_abt_Armaan/time_rules/attention_time.py (final rules, E5). Kept so that existing imports keep working.
"""
import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _Path

_PATH = _Path(__file__).resolve().parents[1] / "data_abt_Armaan" / "time_rules" / "attention_time.py"
if "_attention_time_main" not in _sys.modules:
    _spec = _ilu.spec_from_file_location("_attention_time_main", _PATH)
    _mod = _ilu.module_from_spec(_spec)
    _sys.modules["_attention_time_main"] = _mod
    _spec.loader.exec_module(_mod)
from _attention_time_main import (ATTENTIVE_DIRECTIONS, INATTENTIVE_DIRECTIONS, AttentionTracker,  # noqa: E402,F401
                                  TimeRules, main, run_session, summarize)

if __name__ == "__main__":
    main()
