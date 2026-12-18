import importlib.util
import os
from importlib.resources import files
from pathlib import Path

import yaml
from jsonschema import exceptions, validate

from wfi_reference_pipeline.utilities.schemas import (
    CONFIG_SCHEMA,
    CRDS_CONFIG_SCHEMA,
    PIPELINES_CONFIG_SCHEMA,
    QC_CONFIG_SCHEMA,
)

CONFIG_RESOURCE = "wfi_reference_pipeline.config" # The importlib.resources package resource for the config directory set in pyproject.toml

def _validate_rtb_db_installed():
    """
        Verify that rtb_db can be imported.
        This should only need to be used on the initial config check to see if the user is intending to use rtbdb
    """
    return importlib.util.find_spec("rtb_db") is not None


def _validate_config(config_file_dict, schema, config_location_str):
    """Check that the config.yml file contains all the needed entries with
    expected data types

    Parameters
    ----------
    config_file_dict : dict
        The configuration YAML file loaded as a dictionary

    Notes
    -----
    See here for more information on JSON schemas:
        https://json-schema.org/learn/getting-started-step-by-step.html
    """

    try:
        # Validate YAML data against the schema
        validate(instance=config_file_dict, schema=schema)
    except exceptions.ValidationError as e:
        raise exceptions.ValidationError(
            f"Provided config file dictionary does not match the required YML schema: {e}"
        )

    # Handle errors for optional dependencies if conditions aren't met
    def _dependency_check(config_dict, key, condition_msg, config_location_str):
            if not config_dict.get(key):
                raise ValueError(f"Must supply {key} if {condition_msg} in {config_location_str}")

    if schema == CONFIG_SCHEMA:
        # Verify optional database config settings
        config_dict = config_file_dict["database"]

        if config_dict.get("use_rtbdb"):
            if _validate_rtb_db_installed():
                if config_dict.get("use_dsn"):
                    _dependency_check(config_dict, "dsn_header_str", "use_dsn is set to true", config_location_str)
                else:
                    for key in ("sql_server_str", "sql_database_str", "port"):
                        _dependency_check(config_dict, key, "use_dsn is set to false", config_location_str)
            else:
                raise ValueError("Cannot have 'use_rtbdb' set in config file without rtb_db installed."
                                 "Try 'pip install git+https://grit.stsci.edu/roman/rtb-database'")



def _get_config(config_filename):
    """
    Load a configuration file from an explicit path or a config directory

     Parameters
    ----------
    config_file : str, optional
        The name of the configuration file to load, by default "crds_submission_config.yml".

    Returns
    -------
    settings : dict
        A dictionary that holds the contents of the config file.
    config_file_location : pathlib.Path or importlib.resources.abc.Traversable
        The location of the configuration file that was loaded.
    """

    filename = os.fspath(config_filename)
    config_filename_path = Path(filename).expanduser()
    env_config_dir = os.environ.get("ROMAN_WFI_RFP_CONFIG_DIR")

    if config_filename_path.is_absolute() or os.path.dirname(filename) or isinstance(config_filename, os.PathLike):
        config_file_location = config_filename_path
    elif env_config_dir:
        directory = Path(env_config_dir).expanduser()
        if not directory.is_dir():
            raise FileNotFoundError(f"Configuration directory does not exist: {directory}")
        config_file_location = directory / config_filename_path
        # A user config.yml must never fall back to another installation's settings.
        if not config_file_location.is_file() and filename != "config.yml":
            config_file_location = files(CONFIG_RESOURCE).joinpath(filename)
    else:
        config_file_location = files(CONFIG_RESOURCE).joinpath(filename)

    if not config_file_location.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_file_location}. "
            "See the README configuration instructions."
        )

    with config_file_location.open("r", encoding="utf-8") as config_file:
        try:
            settings = yaml.safe_load(config_file)
        except yaml.YAMLError as e:
            raise ValueError(
                f"Incorrectly formatted {config_filename}. Please fix YML formatting: {e}"
            )

    return settings, config_file_location


def get_logging_config(config_file="config.yml"):
    """Get configuration settings from config.yml for logging
    Validate that the settings are in the correct format before returning

    Parameters
    ----------
    config_file : str or path-like, optional
        Configuration filename or path, by default "config.yml".

    Returns
    -------
    dict
        A dictionary containing the configuration settings.
    """
    # Ensure the file has all the needed entries with expected data types
    settings, config_str = _get_config(config_file)
    _validate_config(settings, CONFIG_SCHEMA, config_str)
    return settings["logging"]


def get_data_files_config(config_file="config.yml"):
    """Get configuration settings from config.yml for data_files
    Validate that the settings are in the correct format before returning

    Parameters
    ----------
    config_file : str or path-like, optional
        Configuration filename or path, by default "config.yml".

    Returns
    -------
    dict
        A dictionary containing the configuration settings.
    """
    settings, config_str = _get_config(config_file)
    _validate_config(settings, CONFIG_SCHEMA, config_str)
    return settings["data_files"]

def get_db_config(config_file="config.yml"):
    """Get configuration settings from config.yml for database
    Validate that the settings are in the correct format before returning

    Parameters
    ----------
    config_file : str or path-like, optional
        Configuration filename or path, by default "config.yml".

    Returns
    -------
    dict
        A dictionary containing the configuration settings.
    """
    settings, config_str = _get_config(config_file)
    _validate_config(settings, CONFIG_SCHEMA, config_str)
    return settings["database"]


def get_pipelines_config(ref_type, config_file="pipelines_config.yml"):
    """Get configuration settings from pipelines_config.yml for any reference type
    Validate that the settings are in the correct format before returning

    Parameters
    ----------
    ref_type : CONSTANT
        The defined reference type from constants.py
    config_file : str or path-like, optional
        Configuration filename or path, by default "pipelines_config.yml".

    Returns
    -------
    dict
        A dictionary containing the configuration settings.

    Raises
    ------
    KeyError
        If the ref_type hasn't been implemented yet
    """
    settings, config_str = _get_config(config_file)
    _validate_config(settings, PIPELINES_CONFIG_SCHEMA, config_str)
    try:
        ref_type_config = settings[ref_type.lower()]
    except KeyError:
        raise KeyError(f"{ref_type.lower()} has not yet been implemented in {config_file}.")
    return ref_type_config


def get_quality_control_config(ref_type, detector=None, config_file=None):
    """Get configuration settings from quality_control_config.yml for any reference type
    Validate that the settings are in the correct format before returning

    Parameters
    ----------
    ref_type : CONSTANT
        The defined reference type from constants.py
    config_file : str or path-like, optional
        Configuration filename or path, by default None.

    Returns
    -------
    dict
        A dictionary containing the configuration settings.

    Raises
    ------
    ValueError
        If the YAML file is incorrectly formatted.
    KeyError
        If the configuration can't find your ref type.
    """
    if config_file is None:
        if detector is None:
            raise ValueError("Must send in detector or config_file for Quality Control")
        config_file = f"quality_control_config_{detector}.yml"
    settings, config_str = _get_config(config_file)
    _validate_config(settings, QC_CONFIG_SCHEMA, config_str)
    try:
        ref_type_config = settings[ref_type.lower()]
    except KeyError:
        raise KeyError(f"{ref_type.lower()} has not yet been implemented in {config_file}.")
    return ref_type_config


def get_crds_submission_config(config_file="crds_submission_config.yml"):
    """
    Get configuration settings from crds_submission_config.yml.

    Parameters
    ----------
    config_file : str or path-like, optional
        Configuration filename or path, by default "crds_submission_config.yml".

    Returns
    -------
    dict
        A dictionary containing the configuration settings.

    Raises
    ------
    FileNotFoundError
        If the configuration file is not found.
    ValueError
        If the YAML file is incorrectly formatted.
    ValidationError
        If the configuration does not match the CRDS_CONFIG_SCHEMA.
    """
    settings, config_str = _get_config(config_file)
    _validate_config(settings, CRDS_CONFIG_SCHEMA, config_str)
    return settings
