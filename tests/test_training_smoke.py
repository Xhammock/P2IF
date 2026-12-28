import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class TrainingSmokeTest(unittest.TestCase):
    def test_training_exports_fused_embeddings_and_requires_the_configured_od(self):
        config = json.loads(
            (ROOT / "config/p2if_2024_clean_dst200_gated_skip_r15.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            ids = np.arange(100, 124)
            rng = np.random.default_rng(42)
            features = pd.DataFrame(rng.normal(size=(len(ids), 979)))
            features.insert(0, "GWBH", ids)
            features.to_csv(root / "features.csv", index=False)
            adjacency = np.roll(np.eye(len(ids), dtype=int), 1, axis=1)
            pd.DataFrame(adjacency, index=ids, columns=ids).to_csv(root / "adj.csv")
            np.savetxt(root / "ids.txt", ids, fmt="%d")
            pd.DataFrame(
                {"destination_id": ids, "origin_id": np.roll(ids, 3), "flow": np.arange(1, len(ids) + 1)}
            ).to_csv(root / "od.csv", index=False)
            config["data"].update(
                root=str(root), feature_file="features.csv", spatial_adj="adj.csv",
                spatial_ids="ids.txt", od_edgelist="od.csv",
            )
            config["train"].update(epochs=1, save_every=1, out_dir=str(root / "out"))
            path = root / "config.json"
            command = [sys.executable, str(ROOT / "train_urban_unsup.py"), "--config", str(path)]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2"}
            path.write_text(json.dumps(config), encoding="utf-8")
            run = subprocess.run(command, cwd=root, env=env, capture_output=True, timeout=120)
            self.assertEqual(run.returncode, 0, run.stderr.decode("utf-8", errors="replace"))
            (embeddings,) = (root / "out").glob("train_*/best_embeddings.npz")
            with np.load(embeddings, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["node_ids"], ids)
                self.assertEqual(data["h_fused"].shape, (len(ids), 256))
                self.assertTrue(np.isfinite(data["h_fused"]).all())

            config["data"]["od_edgelist"] = "not-restored.csv"
            path.write_text(json.dumps(config), encoding="utf-8")
            run = subprocess.run(command, cwd=root, env=env, capture_output=True, timeout=120)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b"Configured OD edge list is missing", run.stderr)


if __name__ == "__main__":
    unittest.main()
