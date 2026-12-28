import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clearcam import config
from clearcam.config import Config


class SettingsFile(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "new folder" / "config.json"

    def write(self, data: bytes):
        self.path.parent.mkdir(exist_ok=True)
        self.path.write_bytes(data)

    def test_round_trip(self):
        settings = Config("Où ça.jpg", "blur", False, 2)
        settings.save(self.path)
        self.assertEqual(config.load(self.path), settings)
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["config.json"])

    def test_missing_or_corrupt_gives_defaults(self):
        self.assertEqual(config.load(self.path), Config())
        for data in (b"", b"{", b"\xff\xfe\x00", b"[]", b"null", b"3", b"[" * 200_000):
            with self.subTest(data=data[:10]):
                self.write(data)
                self.assertEqual(config.load(self.path), Config())

    def test_bad_values_keep_only_the_good_ones(self):
        self.write(json.dumps({"background": 5, "mode": "loud", "enhance": "no",
                               "camera_index": 3, "extra": 1}).encode())
        self.assertEqual(config.load(self.path), Config(camera_index=3))
        for key, value in (("camera_index", True), ("camera_index", -1), ("camera_index", 1.0),
                           ("mode", []), ("enhance", 0), ("background", "..\\x.jpg"),
                           ("background", " "), ("background", None)):
            with self.subTest(key=key, value=value):
                self.write(json.dumps({key: value}).encode())
                self.assertEqual(config.load(self.path), Config())

    def test_failed_save_keeps_the_old_file(self):
        Config(camera_index=1).save(self.path)
        with mock.patch("clearcam.config.os.replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                Config(camera_index=2).save(self.path)
        self.assertEqual(config.load(self.path).camera_index, 1)
        self.assertEqual(len(list(self.path.parent.iterdir())), 1)


class Autostart(unittest.TestCase):
    """The registry is always replaced by a stand-in here."""

    def setUp(self):
        patch = mock.patch("clearcam.config.winreg")
        self.registry = patch.start()
        self.addCleanup(patch.stop)

    def test_on(self):
        config.set_autostart(True, '"C:\\ClearCam.exe" --tray')
        key = self.registry.CreateKeyEx.return_value.__enter__.return_value
        self.registry.SetValueEx.assert_called_once_with(
            key, "ClearCam", 0, self.registry.REG_SZ, '"C:\\ClearCam.exe" --tray')
        self.assertEqual(self.registry.CreateKeyEx.call_args.args[:2],
                         (self.registry.HKEY_CURRENT_USER,
                          r"Software\Microsoft\Windows\CurrentVersion\Run"))

    def test_off_is_fine_when_already_off(self):
        self.registry.DeleteValue.side_effect = FileNotFoundError
        config.set_autostart(False, "")
        self.assertEqual(self.registry.DeleteValue.call_args.args[1], "ClearCam")

    def test_is_autostart(self):
        self.registry.QueryValueEx.return_value = ("command", 1)
        self.assertTrue(config.is_autostart())
        self.registry.QueryValueEx.side_effect = FileNotFoundError
        self.assertFalse(config.is_autostart())


if __name__ == "__main__":
    unittest.main()
