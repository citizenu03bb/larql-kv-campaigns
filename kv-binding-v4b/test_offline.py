import unittest
from replay_slot import here, splice


class Validation(unittest.TestCase):
    def setUp(self):
        self.c, self.x = [(here / f"run/slot0{i}_0.kv").read_bytes() for i in [0, 1]]

    def test_slot(self):
        for mode in "IV":
            b = splice(self.c, self.x, mode)
            self.assertEqual(b, (here / f"run/rest{mode}0.input").read_bytes())
            self.assertEqual(splice(b, self.c, mode), self.c)

    def test_invalid(self):
        for x in (
            self.x[1:],
            self.x + b"0",
            self.x[:9] + bytes([self.x[9] ^ 1]) + self.x[10:],
        ):
            with self.assertRaises(ValueError):
                splice(self.c, x, "I")
