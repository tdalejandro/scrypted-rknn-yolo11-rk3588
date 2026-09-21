# Tests for rknn/verified_file.py: the logic that keeps librknnrt.so verified
# and cached in the plugin volume. Standard library only:
#
#   python3 tests/test_verified_file.py
#   python3 -m unittest tests/test_verified_file.py

import hashlib
import importlib.util
import os
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# load by path: importing the rknn package would pull in rknnlite
spec = importlib.util.spec_from_file_location('verified_file', os.path.join(REPO, 'rknn', 'verified_file.py'))
verified_file = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verified_file)

GOOD = b'the real library' * 1000
EXPECTED = hashlib.sha256(GOOD).hexdigest()


class SyncVerified(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # system_path stands in for /usr/lib, cache_path for the plugin volume
        self.system_path = os.path.join(self.tmp.name, 'usr-lib', 'librknnrt.so')
        self.cache_path = os.path.join(self.tmp.name, 'volume', 'files', 'librknnrt-x.so')
        os.makedirs(os.path.dirname(self.system_path))
        self.downloads = 0
        self.served = GOOD
        self.logged = []

    def write(self, path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(data)

    def read(self, path):
        with open(path, 'rb') as f:
            return f.read()

    def download(self, path):
        self.downloads += 1
        if self.served is not None:
            self.write(path, self.served)

    def sync(self):
        return verified_file.sync_verified(self.system_path, self.cache_path, EXPECTED, self.download, self.logged.append)

    def assertBothGood(self):
        self.assertEqual(self.read(self.system_path), GOOD)
        self.assertEqual(self.read(self.cache_path), GOOD)
        leftovers = [name for _, _, names in os.walk(self.tmp.name) for name in names if name.endswith('.tmp')]
        self.assertEqual(leftovers, [])

    def test_both_valid_does_nothing(self):
        self.write(self.system_path, GOOD)
        self.write(self.cache_path, GOOD)
        self.assertEqual(self.sync(), 'ok')
        self.assertEqual(self.downloads, 0)
        self.assertBothGood()

    def test_valid_library_seeds_the_cache(self):
        # first start after installing the patch: /usr/lib already has the library
        self.write(self.system_path, GOOD)
        self.assertEqual(self.sync(), 'cached')
        self.assertEqual(self.downloads, 0)
        self.assertBothGood()

    def test_recreated_container_restores_from_cache_offline(self):
        self.write(self.cache_path, GOOD)
        self.served = None  # no network
        self.assertEqual(self.sync(), 'restored')
        self.assertEqual(self.downloads, 0)
        self.assertBothGood()

    def test_nothing_anywhere_downloads(self):
        self.assertEqual(self.sync(), 'downloaded')
        self.assertEqual(self.downloads, 1)
        self.assertBothGood()

    def test_truncated_library_is_replaced(self):
        # what an interrupted urlretrieve straight into /usr/lib used to leave behind
        self.write(self.system_path, GOOD[:100])
        self.write(self.cache_path, GOOD)
        self.assertEqual(self.sync(), 'restored')
        self.assertEqual(self.downloads, 0)
        self.assertBothGood()
        self.assertEqual(len(self.logged), 1)
        self.assertIn('does not match the expected checksum', self.logged[0])

    def test_corrupt_cache_is_downloaded_again(self):
        self.write(self.cache_path, b'garbage')
        self.assertEqual(self.sync(), 'downloaded')
        self.assertEqual(self.downloads, 1)
        self.assertBothGood()

    def test_bad_download_raises_and_leaves_nothing_behind(self):
        self.served = b'not the library'
        with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
            self.sync()
        self.assertFalse(os.path.exists(self.system_path))
        self.assertFalse(os.path.exists(self.cache_path))

    def test_failed_download_raises_and_keeps_system_untouched(self):
        self.write(self.system_path, GOOD[:100])
        self.served = None
        with self.assertRaisesRegex(RuntimeError, 'got missing'):
            self.sync()
        self.assertEqual(self.read(self.system_path), GOOD[:100])

    def test_sha256_of(self):
        self.write(self.cache_path, GOOD)
        self.assertEqual(verified_file.sha256_of(self.cache_path), EXPECTED)
        self.assertTrue(verified_file.is_verified(self.cache_path, EXPECTED))
        self.assertFalse(verified_file.is_verified(self.cache_path, '0' * 64))
        self.assertFalse(verified_file.is_verified(self.system_path, EXPECTED))


if __name__ == '__main__':
    sys.exit(not unittest.main(exit=False, verbosity=2).result.wasSuccessful())
