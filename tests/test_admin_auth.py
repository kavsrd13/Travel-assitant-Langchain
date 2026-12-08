import hashlib
import os
import unittest
from unittest.mock import patch

from admin_auth import verify_admin_credentials


class AdminAuthTests(unittest.TestCase):
    def test_verifies_matching_credentials(self):
        salt = bytes.fromhex("01" * 32)
        password_hash = hashlib.pbkdf2_hmac(
            "sha256", b"correct-password", salt, 600_000, dklen=32
        ).hex()
        with patch.dict(
            os.environ,
            {
                "ADMIN_USERNAME": "admin",
                "ADMIN_PASSWORD_SALT": salt.hex(),
                "ADMIN_PASSWORD_HASH": password_hash,
            },
            clear=False,
        ):
            self.assertTrue(verify_admin_credentials("admin", "correct-password"))
            self.assertFalse(verify_admin_credentials("admin", "wrong-password"))
            self.assertFalse(verify_admin_credentials("other", "correct-password"))

    def test_rejects_missing_or_malformed_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(verify_admin_credentials("admin", "password"))
        with patch.dict(
            os.environ,
            {
                "ADMIN_USERNAME": "admin",
                "ADMIN_PASSWORD_SALT": "not-hex",
                "ADMIN_PASSWORD_HASH": "00",
            },
            clear=True,
        ):
            self.assertFalse(verify_admin_credentials("admin", "password"))


if __name__ == "__main__":
    unittest.main()
