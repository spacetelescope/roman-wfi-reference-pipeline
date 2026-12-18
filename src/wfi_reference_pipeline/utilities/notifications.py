"""
Tools for sending notifications from the pipeline.
"""

import json
import logging

import requests

from wfi_reference_pipeline.config.config_access import _get_config


def send_slack_message(message, token, config_file='slack_dev.yml'):
    """
    Function for sending messages to a slack channel.

    Inputs
    ------
    message (str):
        Message to send to the slack channel.

    config_file (str or path-like; optional; default="slack_dev.yml"):
        YAML filename or path containing the configuration information for the
        slack integration including optional name/icon information.

    Returns
    -------
    None
    """

    try:
        # token = os.environ['WFI_SLACK_TOKEN']
        if config_file:
            slack_config, _ = _get_config(config_file)
        else:
            slack_config = {}

        data = json.dumps({'text': message, **slack_config})
        _ = requests.post(token, data=data)

    except KeyError:
        logging.warning('No slack token was provided, so skipping '
                        'the notification...')
