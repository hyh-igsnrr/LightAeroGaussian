import re
from pathlib import Path

import yaml


_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def read_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {} if data is None else data


def load_config(config_path, paths_path=None):
    config_path = Path(config_path)
    config = read_yaml(config_path)
    path_values = load_path_values(config, config_path, paths_path)
    return resolve_value(config, path_values)


def load_path_values(config, config_path, paths_path=None):
    selected = paths_path or config.get("paths_config")
    if not selected:
        return {}
    selected_path = Path(selected)
    if not selected_path.is_absolute():
        candidate = config_path.parent / selected_path
        selected_path = candidate if candidate.exists() else Path.cwd() / selected_path
    if paths_path is None and selected_path.name == "paths.yaml":
        local_path = selected_path.with_name("paths_local.yaml")
        if local_path.exists():
            selected_path = local_path
    paths_config = read_yaml(selected_path)
    values = paths_config.get("paths", paths_config)
    if not isinstance(values, dict):
        raise ValueError(f"Path config must contain a mapping: {selected_path}")
    resolved = dict(values)
    for _ in range(10):
        next_resolved = {
            key: resolve_value(value, resolved) for key, value in resolved.items()
        }
        if next_resolved == resolved:
            return next_resolved
        resolved = next_resolved
    raise ValueError(f"Path config contains recursive variables: {selected_path}")


def resolve_value(value, variables):
    if isinstance(value, dict):
        return {key: resolve_value(item, variables) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_value(item, variables) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match):
        name = match.group(1)
        if name not in variables:
            raise KeyError(f"Unknown config variable: {name}")
        return str(variables[name])

    return _VAR_PATTERN.sub(replace, value)

