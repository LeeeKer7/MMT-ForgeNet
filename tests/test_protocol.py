
import tempfile
import unittest
from pathlib import Path
import torch
from PIL import Image
from mmt.metrics import probability, roc_area
from mmt.frames import ClipReader
from test import infer, read_scores


class Fixture(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = x.mean((1, 2, 3, 4))
        return torch.stack((-value, value), dim=1)


class Checks(unittest.TestCase):
    def test_metrics(self):
        self.assertEqual(probability([-1, 1, 2, -2]), 0.5)
        self.assertEqual(roc_area({"a": 1, "b": 0}, {"a": 1, "b": 1}), 0.5)
        with self.assertRaises(ValueError):
            roc_area({"a": 1, "b": 0}, {"a": 1})

    def test_pipeline(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            truth = {"sample_a": 0, "sample_b": 1}
            reader = ClipReader()
            self.assertEqual(reader.indices[2].tolist(), list(range(2, 32, 4)))
            for key, label in truth.items():
                folder = root / key
                folder.mkdir()
                for j in range(32):
                    Image.new("L", (20, 30), 200 * label + j).save(
                        folder / f"frame_{j:03d}.jpg"
                    )
            example = root / "example.pt"
            torch.jit.script(Fixture()).save(str(example))
            out = root / "example.csv"
            infer(torch.jit.load(str(example)), root, truth, out, "cpu")
            self.assertEqual(roc_area(truth, read_scores(out, truth)), 1.0)
            with self.assertRaises(ValueError):
                reader.read(root)


if __name__ == "__main__":
    unittest.main()
