import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from clearcam import backgrounds, config


class Backgrounds(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patch = mock.patch.object(config, "DATA_DIR", self.folder / "data")
        patch.start()
        self.addCleanup(patch.stop)

    def picture(self, name="photo.png", size=(64, 48), mode="RGB", colour=(200, 30, 10), **options):
        path = self.folder / name
        Image.new(mode, size, colour).save(path, **options)
        return path

    def test_built_ins(self):
        listed = backgrounds.list_backgrounds()
        self.assertEqual(listed[0][1].name, config.DEFAULT_BACKGROUND)
        self.assertEqual(listed[0][0], "Bright office")
        self.assertGreaterEqual(len(listed), 6)
        for label, path in listed:
            with self.subTest(label):
                self.assertEqual(backgrounds.load_image(path).shape, (1080, 1920, 3))
                self.assertLess(path.stat().st_size, 300_000)

    def test_custom_follow_built_in(self):
        added = backgrounds.add_custom(self.picture("My café & me.png"))
        self.assertEqual(backgrounds.list_backgrounds()[-1], ("My café & me", added))
        self.assertEqual(backgrounds.find("my CAFÉ & me.jpg"), added)
        self.assertEqual(backgrounds.find("gone.jpg").name, config.DEFAULT_BACKGROUND)
        self.assertEqual(added.read_bytes()[:3], b"\xff\xd8\xff")

    def test_large_pictures_shrink_to_cover_and_small_stay(self):
        for size, expected in (((4000, 3000), (1920, 1440)), ((5000, 1200), (4500, 1080)),
                               ((800, 600), (800, 600))):
            with self.subTest(size), Image.open(backgrounds.add_custom(self.picture(size=size))) as got:
                self.assertEqual(got.size, expected)

    def test_turned_phone_photo_is_upright(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        with Image.open(backgrounds.add_custom(self.picture("p.jpg", (60, 40), exif=exif))) as got:
            self.assertEqual(got.size, (40, 60))
            self.assertNotIn(0x0112, got.getexif())

    def test_unusual_colour_modes(self):
        clear = backgrounds.load_image(backgrounds.add_custom(
            self.picture("a.png", mode="RGBA", colour=(0, 0, 0, 0))))
        self.assertGreater(clear.min(), 250)  # see-through parts become white
        deep = self.folder / "deep.png"
        Image.fromarray(np.full((20, 20), 32768, np.uint16)).save(deep)
        self.assertAlmostEqual(backgrounds.load_image(backgrounds.add_custom(deep)).mean(), 128, delta=2)
        backgrounds.add_custom(self.picture("c.jpg", mode="CMYK", colour=(0, 0, 0, 0)))

    def test_never_overwrites(self):
        first = backgrounds.add_custom(self.picture())
        before = first.read_bytes()
        second = backgrounds.add_custom(self.picture("PHOTO.png", colour=(0, 0, 255)))
        self.assertEqual(second.name, "PHOTO (2).jpg")
        self.assertEqual(first.read_bytes(), before)
        same = backgrounds.add_custom(self.picture(config.DEFAULT_BACKGROUND))
        self.assertNotEqual(same.name, config.DEFAULT_BACKGROUND)

    def test_rejects_what_is_not_a_picture(self):
        text = self.folder / "notes.jpg"
        text.write_text("hello")
        cut = self.folder / "cut.png"
        noise = np.random.default_rng(1).integers(0, 255, (99, 99, 3), np.uint8)
        Image.fromarray(noise).save(cut)
        cut.write_bytes(cut.read_bytes()[:9000])
        for path in (text, cut, self.folder / "missing.png", self.folder):
            with self.subTest(path.name), self.assertRaisesRegex(ValueError, path.name):
                backgrounds.add_custom(path)
        self.assertEqual(backgrounds.list_custom(), [])

    def test_remove_stays_inside_the_custom_folder(self):
        added = backgrounds.add_custom(self.picture())
        outside = self.picture("keep.jpg")
        for path in (outside, backgrounds.custom_dir() / ".." / ".." / "keep.jpg",
                     backgrounds.custom_dir(), backgrounds.list_builtin()[0][1]):
            with self.subTest(path), self.assertRaises(ValueError):
                backgrounds.remove_custom(path)
            self.assertTrue(path.exists())
        backgrounds.remove_custom(added)
        self.assertFalse(added.exists())

    def test_load_image(self):
        image = backgrounds.load_image(self.picture("画像.png"))
        self.assertEqual((image.dtype, image[0, 0].tolist()), (np.uint8, [10, 30, 200]))
        empty = self.folder / "empty.jpg"
        empty.touch()
        for path in (empty, self.folder / "missing.jpg", self.folder):
            self.assertIsNone(backgrounds.load_image(path))


if __name__ == "__main__":
    unittest.main()
