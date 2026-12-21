"""Encryption at rest.

A random 256-bit key is created on first run. On Windows the key file is protected
with DPAPI, so only your Windows account on this PC can unlock it. Data files are
encrypted with AES-256-GCM.
"""
from __future__ import annotations

import os
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .config import app_home

MAGIC = b"MAENC1"


# ---------------------------------------------------------------- DPAPI (Windows)
def _dpapi(data: bytes, protect: bool) -> bytes:
    import ctypes
    from ctypes import wintypes

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    buf = ctypes.create_string_buffer(data, len(data))
    blob_in = DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    blob_out = DATA_BLOB()
    crypt32 = ctypes.windll.crypt32
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    ok = fn(ctypes.byref(blob_in), None, None, None, None, 0x1, ctypes.byref(blob_out))  # UI_FORBIDDEN
    if not ok:
        raise OSError("Windows could not unlock the encryption key (DPAPI).")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(blob_out.pbData)


def _key_path() -> Path:
    return app_home() / "key.bin"


def get_key() -> bytes:
    p = _key_path()
    if p.exists():
        raw = p.read_bytes()
        return _dpapi(raw, protect=False) if os.name == "nt" else raw
    key = AESGCM.generate_key(bit_length=256)
    stored = _dpapi(key, protect=True) if os.name == "nt" else key
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(stored)
    if os.name != "nt":
        os.chmod(tmp, 0o600)
    os.replace(tmp, p)
    return key


def encrypt(data: bytes, key: bytes) -> bytes:
    nonce = os.urandom(12)
    return MAGIC + nonce + AESGCM(key).encrypt(nonce, data, MAGIC)


def decrypt(blob: bytes, key: bytes) -> bytes:
    if not blob.startswith(MAGIC):
        raise ValueError("Not an encrypted Meeting Assistant file")
    nonce = blob[len(MAGIC):len(MAGIC) + 12]
    return AESGCM(key).decrypt(nonce, blob[len(MAGIC) + 12:], MAGIC)


def write_encrypted(path: Path, data: bytes, key: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(encrypt(data, key))
    os.replace(tmp, path)


def read_encrypted(path: Path, key: bytes) -> bytes:
    return decrypt(path.read_bytes(), key)
