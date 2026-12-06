"""YAML config loading for the training and cache-building scripts.

Every option lives in the config; a command-line value overrides it. A key missing from both is an
error: there are no hidden code defaults.
"""
import argparse
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"config {path} must be a mapping at the top level")
    return config


def get_nested(config: dict[str, Any], key: str) -> Any:
    """Value of a dotted key such as 'train.batch_size'; KeyError when absent."""
    cur: Any = config
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"config key '{key}' is missing")
        cur = cur[part]
    return cur


def resolve_arg(cli_value: Any, config: dict[str, Any], key: str) -> Any:
    """The command-line value when given, else the config value."""
    return cli_value if cli_value is not None else get_nested(config, key)


def add_options(parser, options) -> None:
    """One ``--dest`` flag per ``(dest, type, config_key)`` option; bools get ``--x / --no-x``."""
    for dest, typ, _ in options:
        if typ is bool:
            parser.add_argument(f"--{dest}", action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(f"--{dest}", type=typ, default=None)


def resolve_options(args, config: dict[str, Any], options, nullable=frozenset()) -> None:
    """Set every option on ``args`` from the command line or the config, checking its type. Only
    options named in ``nullable`` may be null."""
    for dest, typ, key in options:
        value = resolve_arg(getattr(args, dest), config, key)
        if value is None and dest not in nullable:
            raise ValueError(f"config key '{key}' must not be null")
        if value is not None:
            if typ is bool and not isinstance(value, bool):
                raise TypeError(f"config key '{key}' must be true or false, got {value!r}")
            value = typ(value)
        setattr(args, dest, value)
