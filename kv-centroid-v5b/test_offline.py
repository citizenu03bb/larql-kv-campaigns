from controller import derive, modify, pack
from offline import transform
import unittest
import numpy as np


class Checks(unittest.TestCase):
    def test_both(self):
        p, d, _ = derive()
        vec = {k: v for k, v in d.items() if k[1] == "V"}
        data = pack(p, 5)
        v = np.concatenate(list(vec.values()))
        for r in (0, 1):
            self.assertEqual(
                transform(data, v, 1 - 2 * r), pack(modify(p, "V", r, {"V": vec}), 5)
            )
        for x in (data[:-1], data[1:], data + b"1"):
            with self.assertRaises(ValueError):
                transform(x, v, 1)
        with self.assertRaises(ValueError):
            transform(data, v[:-1], 1)
