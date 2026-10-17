"""Minimal local model registry for the pinned official AST checker.

No endpoint handlers are imported. LFM function names retain dots exactly;
this is the sole model-specific option used by the Python simple AST checker.
"""
from types import SimpleNamespace

MODEL_CONFIG_MAPPING = {"lfm": SimpleNamespace(underscore_to_dot=False)}
