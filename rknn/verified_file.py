# Keeps the binaries this plugin depends on (librknnrt.so, the model) verified
# against a known sha256.
#
# Standard library only, on purpose: tests/test_verified_file.py loads this
# file by path, without rknnlite or Scrypted.

import hashlib
import os
import shutil


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def is_verified(path, expected_sha256):
    return os.path.isfile(path) and sha256_of(path) == expected_sha256


def copy_atomically(src, dst):
    # copy next to dst and rename, so an interrupted copy can never leave a
    # truncated file at dst
    tmp = dst + '.tmp'
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def sync_verified(system_path, cache_path, expected_sha256, download, log=print):
    """Make system_path a verified copy, keeping a verified copy at cache_path.

    cache_path lives in the plugin volume, which survives the container being
    recreated; system_path (/usr/lib) does not. download(cache_path) must write
    the file to cache_path and is only called when neither copy is valid.

    Returns what was done: 'ok', 'cached', 'restored' or 'downloaded'.
    """
    if is_verified(system_path, expected_sha256):
        if is_verified(cache_path, expected_sha256):
            return 'ok'
        copy_atomically(system_path, cache_path)
        return 'cached'

    if os.path.isfile(system_path):
        log('{} does not match the expected checksum (sha256 {}), replacing it'.format(
            system_path, sha256_of(system_path)))

    action = 'restored'
    if not is_verified(cache_path, expected_sha256):
        if os.path.isfile(cache_path):
            os.remove(cache_path)
        download(cache_path)
        if not is_verified(cache_path, expected_sha256):
            actual = 'missing'
            if os.path.isfile(cache_path):
                actual = sha256_of(cache_path)
                os.remove(cache_path)
            raise RuntimeError('checksum mismatch for {}: expected {}, got {}'.format(
                os.path.basename(cache_path), expected_sha256, actual))
        action = 'downloaded'

    copy_atomically(cache_path, system_path)
    return action
