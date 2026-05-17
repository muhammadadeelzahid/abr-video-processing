"""YAML configuration loader for the Semantic ABR pipeline."""

import yaml
import os


def load_config(config_path="config/default.yaml"):
    """Load a YAML config file and return as a dict.

    Resolves relative paths in the config relative to the project root
    (parent of the config file's directory).
    """
    config_path = os.path.abspath(config_path)
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Determine project root (parent of config/)
    project_root = os.path.dirname(os.path.dirname(config_path))
    cfg["_project_root"] = project_root

    # Resolve video input path
    if not os.path.isabs(cfg["video"]["input_path"]):
        cfg["video"]["input_path"] = os.path.join(
            project_root, cfg["video"]["input_path"]
        )

    # Resolve output directory
    if not os.path.isabs(cfg["output"]["base_dir"]):
        cfg["output"]["base_dir"] = os.path.join(
            project_root, cfg["output"]["base_dir"]
        )

    # Resolve metadata directory
    if not os.path.isabs(cfg["output"]["metadata_dir"]):
        cfg["output"]["metadata_dir"] = os.path.join(
            project_root, cfg["output"]["metadata_dir"]
        )

    return cfg
