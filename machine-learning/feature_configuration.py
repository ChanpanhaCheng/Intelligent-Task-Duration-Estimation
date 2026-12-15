"""Read the feature contracts for the eligible and exploratory configurations."""

import json
from pathlib import Path

from preprocessing import SNAPSHOT_FIELDS

_CONFIG_DIRECTORY = Path(__file__).with_name("feature_configs")


def load_config(config_id):
    roles = {
        "A": "eligible_development", "B": "exploratory_audit_only", "C": "eligible_if_verified",
        "C-Subset": "retrospective_verified_subset",
    }
    if config_id not in roles:
        raise ValueError(f"Unknown configuration {config_id!r}.")
    config = json.loads((_CONFIG_DIRECTORY / f"{config_id}.json").read_text(encoding="utf-8"))
    if config["id"] != config_id or config["role"] != roles[config_id]:
        raise ValueError("Feature configuration ID or role does not match its contract.")
    if set(config["snapshot_fields"]) - SNAPSHOT_FIELDS or config["assignee_history"]:
        raise ValueError("Only the declared snapshot fields are supported. History is disabled.")
    if config_id == "A" and config["snapshot_fields"]:
        raise ValueError("Configuration A is restricted to the verified calendar inputs.")
    return config
