import hashlib
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(
            lambda: file.read(chunk_size), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def sha256_text(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def verify_sha256(path, expected_hash):
    actual = sha256_file(path)

    if actual != expected_hash:
        raise ValueError(
            f"SHA-256 incorrect pour {Path(path).name}: "
            f"attendu={expected_hash}, obtenu={actual}"
        )

    return True


def verify_registry(registry):
    for path, expected_hash in registry.items():
        verify_sha256(path, expected_hash)

    return True
