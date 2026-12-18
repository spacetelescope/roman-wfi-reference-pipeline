from pathlib import Path

import pytest
import yaml
from jsonschema.exceptions import ValidationError

from wfi_reference_pipeline.config.config_access import (
    get_data_files_config,
    get_db_config,
    get_logging_config,
    get_pipelines_config,
    get_quality_control_config,
)

CONFIG_DIR_ENV = "WFI_REFERENCE_PIPELINE_CONFIG_DIR"
CONFIG_DIR = Path(__file__).resolve().parents[1]


def test_bad_filename_fail_with_file_not_found_error():
    """Assert that the if a bad file name is sent, we get the correct error."""
    with pytest.raises(FileNotFoundError):
        get_logging_config("bad_example_config.yml")


def test_config_directory_overrides_defaults(tmp_path, monkeypatch):
    config = yaml.safe_load((CONFIG_DIR / "example_config.yml").read_text())
    config["logging"]["log_tag"] = "CUSTOM_"
    (tmp_path / "config.yml").write_text(yaml.safe_dump(config))
    (tmp_path / "pipelines_config.yml").write_text(
        "dark:\n  multiprocess_superdark: false\n"
    )
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))

    assert get_logging_config()["log_tag"] == "CUSTOM_"
    assert get_data_files_config() == config["data_files"]
    assert get_db_config() == config["database"]
    assert get_pipelines_config("dark")["multiprocess_superdark"] is False
    assert get_quality_control_config("dark", "WFI01")


def test_explicit_paths_override_config_directory(tmp_path, monkeypatch):
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path / "missing"))
    config = yaml.safe_load((CONFIG_DIR / "example_config.yml").read_text())
    config["logging"]["log_tag"] = "EXPLICIT_"
    custom_file = tmp_path / "custom.yml"
    custom_file.write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)

    assert get_logging_config(custom_file)["log_tag"] == "EXPLICIT_"
    assert get_logging_config("./custom.yml")["log_tag"] == "EXPLICIT_"
    assert get_logging_config(Path("custom.yml"))["log_tag"] == "EXPLICIT_"


def test_missing_user_config_does_not_use_package_config(tmp_path, monkeypatch):
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="config.yml"):
        get_logging_config()


def test_missing_config_directory_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="Configuration directory"):
        get_pipelines_config("dark")


def test_bad_custom_config_is_reported(tmp_path, monkeypatch):
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    (tmp_path / "config.yml").write_text("logging: [")
    with pytest.raises(ValueError, match="Incorrectly formatted"):
        get_logging_config()


def test_custom_config_is_validated(tmp_path, monkeypatch):
    monkeypatch.setenv(CONFIG_DIR_ENV, str(tmp_path))
    (tmp_path / "config.yml").write_text("logging: {}\n")
    with pytest.raises(ValidationError):
        get_logging_config()