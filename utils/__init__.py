"""
Utils package - Contains configuration and email generation utilities.
Supports both .eml (RFC 822) and .txt email formats.
"""
from utils.config import load_config, validate_config
from utils.email_generator import (
    generate_mock_emails, 
    save_emails_to_txt, 
    save_emails_to_eml,
    load_emails_from_txt,
    load_emails_from_directory,
    parse_eml_file,
    parse_txt_file
)

__all__ = [
    'load_config', 'validate_config',
    'generate_mock_emails', 
    'save_emails_to_txt', 
    'save_emails_to_eml',
    'load_emails_from_txt',
    'load_emails_from_directory',
    'parse_eml_file',
    'parse_txt_file'
]
