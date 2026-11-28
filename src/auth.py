"""
auth.py
Simple user registration and login using SQLite.
Passwords are never stored as plain text: each one is salted and hashed (PBKDF2).
"""
import hashlib
import hmac
import os
import re
import sqlite3

import config

DB_PATH = config.BASE_DIR / "users.db"
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS users (
               email    TEXT PRIMARY KEY,
               username TEXT NOT NULL,
               salt     BLOB NOT NULL,
               pw_hash  BLOB NOT NULL,
               created  TEXT DEFAULT CURRENT_TIMESTAMP
           )"""
    )
    return conn


def _hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)


def register_user(username: str, email: str, password: str) -> tuple[bool, str]:
    """Create a new account. Returns (success, message)."""
    username, email = username.strip(), email.strip().lower()
    if len(username) < 3:
        return False, "Username must be at least 3 characters."
    if not EMAIL_PATTERN.match(email):
        return False, "Please enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    salt = os.urandom(16)
    try:
        with _connect() as conn:
            conn.execute(
                "INSERT INTO users (email, username, salt, pw_hash) VALUES (?, ?, ?, ?)",
                (email, username, salt, _hash_password(password, salt)),
            )
    except sqlite3.IntegrityError:
        return False, "An account with this email already exists."
    return True, "Account created. You can log in now."


def authenticate(email: str, password: str) -> tuple[bool, str | None]:
    """Check credentials. Returns (success, username_or_None)."""
    email = email.strip().lower()
    with _connect() as conn:
        row = conn.execute(
            "SELECT username, salt, pw_hash FROM users WHERE email = ?", (email,)
        ).fetchone()
    if row is None:
        return False, None
    username, salt, stored_hash = row
    if hmac.compare_digest(_hash_password(password, salt), stored_hash):
        return True, username
    return False, None