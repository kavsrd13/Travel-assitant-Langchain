"""Helpers for generating and checking local admin credentials."""

import getpass
import hashlib
import hmac
import os
import secrets

_PBKDF2_ITERATIONS = 600_000
_HASH_LENGTH = 32


def verify_admin_credentials(username: str, password: str) -> bool:
    expected_username = os.getenv("ADMIN_USERNAME")
    expected_hash = os.getenv("ADMIN_PASSWORD_HASH")
    salt_hex = os.getenv("ADMIN_PASSWORD_SALT")
    if not expected_username or not expected_hash or not salt_hex:
        return False

    try:
        salt = bytes.fromhex(salt_hex)
        expected_digest = bytes.fromhex(expected_hash)
    except ValueError:
        return False
    if len(salt) < 16 or len(expected_digest) != _HASH_LENGTH:
        return False

    candidate_digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS, dklen=_HASH_LENGTH
    )
    return hmac.compare_digest(username, expected_username) and hmac.compare_digest(
        candidate_digest, expected_digest
    )


def _generate_credentials() -> None:
    username = input("Admin username: ").strip()
    if not username:
        raise ValueError("Admin username cannot be empty.")
    password = getpass.getpass("Admin password: ")
    confirmation = getpass.getpass("Confirm admin password: ")
    if not password or password != confirmation:
        raise ValueError("Passwords must be non-empty and match.")

    salt = secrets.token_bytes(32)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS, dklen=_HASH_LENGTH
    )
    print("\nAdd these values to your local .env file or Streamlit secrets.")
    print(f"ADMIN_USERNAME={username}")
    print(f"ADMIN_PASSWORD_SALT={salt.hex()}")
    print(f"ADMIN_PASSWORD_HASH={password_hash.hex()}")


if __name__ == "__main__":
    _generate_credentials()
