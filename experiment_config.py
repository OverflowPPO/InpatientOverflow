import importlib
import os


CONFIG_MODULES = {
    "2": "configs.pool_2",
    "5": "configs.pool_5",
    "10": "configs.pool_10",
    "20": "configs.pool_20",
}

POOL_CONFIG = os.environ.get("PARAM_POOL_CONFIG", "10")
if POOL_CONFIG not in CONFIG_MODULES:
    raise ValueError("PARAM_POOL_CONFIG must be one of 2, 5, 10, or 20.")

_selected_module = importlib.import_module(CONFIG_MODULES[POOL_CONFIG])

for _name, _value in vars(_selected_module).items():
    if not _name.startswith("_"):
        globals()[_name] = _value

__all__ = [name for name in globals() if not name.startswith("_")]
