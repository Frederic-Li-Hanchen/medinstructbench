"""Command-line parsing with an optional YAML file of arguments.

    python training/sft/train.py training/configs/sft_7b_av.yaml --output_dir runs/x

The YAML keys are argument names (without "--"); arguments given after the file override it,
since the last occurrence of an argument wins.
"""

import sys

import yaml


def _to_cli(config: dict) -> list[str]:
    args = []
    for key, value in config.items():
        if isinstance(value, bool):
            args += [f"--{key}", "true" if value else "false"]
        elif isinstance(value, (list, tuple)):
            args += [f"--{key}", *map(str, value)]
        elif value is None:
            continue
        else:
            args += [f"--{key}", str(value)]
    return args


def parse_with_yaml(parser):
    """HfArgumentParser.parse_args_into_dataclasses, reading sys.argv[1] first if it is a YAML file."""
    argv = sys.argv[1:]
    if argv and argv[0].endswith((".yaml", ".yml")):
        with open(argv[0], encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        argv = _to_cli(config) + argv[1:]
    return parser.parse_args_into_dataclasses(args=argv)
