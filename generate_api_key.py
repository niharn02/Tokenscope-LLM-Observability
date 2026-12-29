"""Create an application-scoped TokenScope API key.

Usage:
    python generate_api_key.py "my-application"

The plaintext key is displayed once. Store it in your application's secret
manager or environment; TokenScope stores only its SHA-256 hash.
"""
from __future__ import annotations

import argparse
import hashlib
import secrets

from tracker.db import APIKey, SessionLocal, create_tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a TokenScope API key.")
    parser.add_argument("app_name", help="Application name associated with this key")
    args = parser.parse_args()

    app_name = args.app_name.strip()
    if not app_name or len(app_name) > 100:
        parser.error("app_name must contain between 1 and 100 characters")

    create_tables()

    api_key = "ts_live_" + secrets.token_urlsafe(32)
    key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()

    with SessionLocal() as session:
        session.add(APIKey(key_hash=key_hash, app_name=app_name))
        session.commit()

    print("TokenScope API key created.")
    print(f"Application: {app_name}")
    print("Store this key securely; it cannot be retrieved again:")
    print(api_key)


if __name__ == "__main__":
    main()
