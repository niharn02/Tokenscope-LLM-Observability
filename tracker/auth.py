import hashlib

from tracker.db import SessionLocal, APIKey


def verify_api_key(api_key):

    if not api_key:
        return None

    key_hash = hashlib.sha256(
        api_key.encode()
    ).hexdigest()

    with SessionLocal() as session:
        record = session.get(APIKey, key_hash)

        if record is None:
            return None

        if record.revoked_at is not None:
            return None

        return record.app_name