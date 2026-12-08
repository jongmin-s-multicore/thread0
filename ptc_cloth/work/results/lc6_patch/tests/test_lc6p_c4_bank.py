"""Deterministic tiny-mmap CPU checks; no native data, jobs, or training.

Run this file in an isolated Python process so lc6p_c4 authenticates the bundled
scene_physics package, rather than a main-study package imported by another suite.
Latents are dimensionless, flattened patch-major/channel-minor. Clip frame t is
raw start+FS*t, t=0..T-1; these tests use FS=2, not a physical time in seconds.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lc6p_c4  # noqa: E402  authenticates and installs the exact vendor package
import lc6p_c4_bank as B  # noqa: E402
from scene_physics.research.covariant_geometry import TrainingLatentGeometry  # noqa: E402


class _Dataset:
    def __getitem__(self, index):
        raise AssertionError("bank must not read action/target dataset items")


class _Fixture:
    def __init__(self, root):
        self.root = root
        self.cache, self.stats, self.eval = root / "cache", root / "stats.npz", root / "eval"
        self.cache.mkdir()
        self.eps = [
            {"split": "a040_train", "name": f"episode{i}.mp4", "offset": 19 * i, "n_obs": 19}
            for i in range(4)
        ]
        self.ds = _Dataset()
        self.ds.eps = self.eps
        self.ds.T = 8
        self.ds.clips = [(e, start) for e in range(4) for start in range(3)]
        self.train, self.val = [0, 1, 3, 6, 7, 9], [5, 11]
        self.native = SimpleNamespace(
            FS=2, P=SimpleNamespace(
                CACHE=self.cache, STATS=self.stats, EVTOK=self.eval,
                L=SimpleNamespace(SETS={
                    "nine/a040": ("unused/cloth_sim", "a040_test"),
                    "ln1/a010": ("unused/cloth_sim_ladder", "a010_test_n1"),
                    "pr350/a350": ("unused/p350", "a350_pair_n1"),
                }),
            ),
        )
        self.mu = np.array([-0.2, 0.3, 1.2], dtype=np.float64)
        self.sd = np.array([0.31, 1.7, 2.4], dtype=np.float64)
        self.write_index()
        self.write_stats()
        tokens = np.lib.format.open_memmap(
            self.cache / "train_tokens.npy", mode="w+", dtype=np.float16, shape=(76, 2, 3),
        )
        tokens[:] = np.random.default_rng(322).normal(size=tokens.shape)
        tokens.flush()
        del tokens

    def write_index(self, **extra):
        (self.cache / "index.json").write_text(json.dumps({"sets": {"train": {"episodes": self.eps}}, **extra}))

    def write_stats(self):
        np.savez(self.stats, token_mean=self.mu, token_std=self.sd)

    def open(self, train=None, val=None):
        return lc6p_c4.open_bank(
            self.native, self.ds, self.train if train is None else train,
            self.val if val is None else val,
        )

    @staticmethod
    def expected_rows():
        # E0/E2 starts 0 and 1 give raw rows 0..15; E1/E3 are fully withheld
        # because validation touches their start=2 clips, not their train clips.
        return np.array([*range(16), *range(38, 54)], dtype="<i8")

    def states(self, rows=None):
        # Independent, in-memory application of the native torch expression.
        tokens = np.load(self.cache / "train_tokens.npy", allow_pickle=False)
        raw = torch.from_numpy(tokens[self.expected_rows() if rows is None else rows].copy())
        mu, sd = torch.as_tensor(self.mu, dtype=torch.float32), torch.as_tensor(self.sd, dtype=torch.float32)
        return ((raw.float() - mu) / sd).flatten(1)

    def write_eval(self, sets):
        self.eval.mkdir(exist_ok=True)
        (self.eval / "index.json").write_text(json.dumps({"sets": sets}))


class BankTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="lc6p-c4-bank-")
        self.addCleanup(self.temp.cleanup)
        self.f = _Fixture(Path(self.temp.name))

    def assert_chart_equal(self, actual, expected):
        for field in ("anchor", "basis", "linear", "quadratic", "training_coordinate_center"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field), rtol=0, atol=0)
        self.assertEqual(actual.fit_diagnostics.sample_count, expected.fit_diagnostics.sample_count)

    def test_full_validation_exclusion_and_exact_clip_union(self):
        bank = self.f.open()
        np.testing.assert_array_equal(bank._rows, self.f.expected_rows())
        identity = bank.identity
        self.assertEqual(identity["row_selection"]["count"], 32)
        self.assertEqual(identity["exclusions"], {
            "validation_episode_count": 2, "excluded_training_episode_entries": 2,
            "excluded_training_episode_count": 2, "excluded_training_clip_count": 2,
            "excluded_training_row_count": 16,
        })
        self.assertEqual(
            identity["row_selection"]["sha256"],
            hashlib.sha256(self.f.expected_rows().tobytes()).hexdigest(),
        )
        # Restricting actual optimizer clips removes E0's odd raw rows. Other
        # starts/whole episodes must not be silently added back to reach K.
        narrow = self.f.open(train=[0, 6, 7, 9], val=[5, 11])
        np.testing.assert_array_equal(narrow._rows, [*range(0, 16, 2), *range(38, 54)])
        self.assertNotEqual(narrow.identity["row_selection"]["sha256"], identity["row_selection"]["sha256"])

    def test_episode_identity_not_entry_index_or_basename(self):
        # A second cache entry for the same physical ID is also withheld.
        self.f.eps[3]["name"] = self.f.eps[1]["name"]
        self.f.write_index()
        bank = self.f.open(val=[5])
        np.testing.assert_array_equal(bank._rows, self.f.expected_rows())
        self.assertEqual(bank.identity["exclusions"]["excluded_training_episode_entries"], 2)
        # Conversely, identical names in different physical splits are NOT the
        # same identity. E0 must remain eligible when validation touches E1.
        self.f.eps[1]["name"] = self.f.eps[0]["name"]
        self.f.eps[1]["split"] = "a040_test"
        self.f.write_index()
        bank = self.f.open(val=[5, 11])
        self.assertIn(0, bank._rows)

    def test_native_normalization_and_in_memory_chart_parity(self):
        states = self.f.states()
        for dtype in (torch.float32, torch.float64):
            q = (states[3] + torch.tensor([0.11, -0.04, 0.03, -0.02, 0.06, 0.01])).to(dtype)
            expected = TrainingLatentGeometry(
                states.to(dtype), split="train", neighbor_count=24, rank=3, ridge=1e-3,
            ).chart_at_point(q)
            with patch.object(B, "_MAX_CHUNK_ROWS", 3), patch.object(B, "_CHUNK_BYTES", 2 * 6 * 22):
                bank = self.f.open()
            normalized = bank._normalized(self.f.expected_rows()[:2])
            torch.testing.assert_close(normalized, states[:2], rtol=0, atol=0)
            direct_cdist = torch.cdist
            seen = []

            def observed_cdist(a, b, **kw):
                seen.append((a.device.type, b.shape[0], kw["compute_mode"]))
                return direct_cdist(a, b, **kw)

            with patch.object(B.torch, "cdist", side_effect=observed_cdist):
                actual = bank.chart_at_point(q)
            self.assertTrue(seen)
            self.assertTrue(all(dev == "cpu" and n <= 2 and mode == "donot_use_mm_for_euclid_dist"
                                for dev, n, mode in seen))
            self.assert_chart_equal(actual, expected)
            torch.testing.assert_close(actual.reconstruct(q.new_zeros(3)), q, rtol=0, atol=0)

    def test_stable_top24_ties_span_chunks_and_gather_in_row_order(self):
        self.f.mu[:], self.f.sd[:] = 0, 1
        self.f.write_stats()
        rows = self.f.expected_rows()
        tokens = np.load(self.f.cache / "train_tokens.npy", mmap_mode="r+")
        for i, row in enumerate(rows):
            tokens[row] = 0
            tokens[row].flat[(i // 2) % 6] = 1 if i % 2 == 0 else -1
        tokens.flush()
        del tokens
        states, q = self.f.states(), torch.zeros(6)
        expected = TrainingLatentGeometry(
            states, split="train", neighbor_count=24, rank=3, ridge=1e-3,
        ).chart_at_point(q)
        for size in (2, 7, 64):
            with patch.object(B, "_MAX_CHUNK_ROWS", size):
                bank = self.f.open()
            np.testing.assert_array_equal(bank._nearest_rows(q), rows[:24])
            fit = B.QuadraticChart._fit_at_point
            with patch.object(B.QuadraticChart, "_fit_at_point", wraps=fit) as observed_fit:
                actual = bank.chart_at_point(q)
            supplied_q, supplied_neighbors, rank, ridge = observed_fit.call_args.args
            self.assertIs(supplied_q, q)
            torch.testing.assert_close(supplied_neighbors, states[:24], rtol=0, atol=0)
            self.assertEqual(supplied_neighbors.device, q.device)
            self.assertEqual((rank, ridge), (3, 1e-3))
            self.assert_chart_equal(actual, expected)

    def test_excluded_and_unselected_future_rows_cannot_affect_chart(self):
        q = self.f.states()[4] + 0.05
        first = self.f.open().chart_at_point(q)
        tokens = np.load(self.f.cache / "train_tokens.npy", mmap_mode="r+")
        excluded = np.ones(len(tokens), dtype=bool)
        excluded[self.f.expected_rows()] = False
        tokens[excluded] = np.nan
        tokens.flush()
        del tokens
        # Full payload identity changes, but neither validation nor unselected
        # raw frames can enter normalization, neighbor selection, or fitting.
        second = self.f.open().chart_at_point(q)
        self.assert_chart_equal(first, second)

    def test_identity_reconstruction_portability_and_optional_eval_audit(self):
        bank = self.f.open()
        identity = bank.identity
        body = dict(identity)
        recorded = body.pop("sha256")
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.assertEqual(recorded, hashlib.sha256(canonical.encode()).hexdigest())
        self.assertEqual(identity, json.loads(json.dumps(identity)))
        self.assertEqual(identity, self.f.open(train=list(reversed(self.f.train))).identity)
        self.f.write_eval({"nine/a040": {"names": ["episode0.mp4"]}})
        # Native map says a040_test, not a040_train: same basename is disjoint.
        self.assertEqual(identity, self.f.open().identity)
        copy_root = self.f.root / "copy"
        copy_root.mkdir()
        shutil.copytree(self.f.cache, copy_root / "cache")
        shutil.copyfile(self.f.stats, copy_root / "stats.npz")
        native = SimpleNamespace(FS=2, P=SimpleNamespace(
            CACHE=copy_root / "cache", STATS=copy_root / "stats.npz",
            EVTOK=copy_root / "missing-eval", L=self.f.native.P.L,
        ))
        self.assertEqual(identity, B.open_bank(native, self.f.ds, self.f.train, self.f.val).identity)
        identity["configuration"]["rank"] = 99
        self.assertEqual(bank.identity["configuration"]["rank"], 3)

    def test_eval_overlap_rejected_using_native_physical_set_map(self):
        for key, split in (("nine/a040", "a040_test"), ("ln1/a010", "a010_test_n1"),
                           ("pr350/a350", "a350_pair_n1")):
            with self.subTest(key=key):
                self.f.eps[0]["split"] = split
                self.f.write_index()
                self.f.write_eval({key: {"names": ["episode0.mp4"]}})
                with self.assertRaisesRegex(ValueError, "overlaps evaluation episode identities"):
                    self.f.open()

    def test_content_mutations_change_identity_and_invalidate_open_bank(self):
        bank = self.f.open()
        previous = bank.identity
        tokens = np.load(self.f.cache / "train_tokens.npy", mmap_mode="r+")
        tokens[0, 0, 0] += np.float16(1)
        tokens.flush()
        del tokens
        with self.assertRaisesRegex(RuntimeError, "cache changed"):
            bank.chart_at_point(torch.zeros(6))
        bank = self.f.open()
        current = bank.identity
        self.assertNotEqual(previous["cache_payload"]["sha256"], current["cache_payload"]["sha256"])
        self.assertNotEqual(previous["sha256"], current["sha256"])
        self.f.mu += 0.125
        self.f.write_stats()
        with self.assertRaisesRegex(RuntimeError, "cache changed"):
            _ = bank.identity
        bank = self.f.open()
        changed_stats = bank.identity
        self.assertNotEqual(current["stats_sha256"], changed_stats["stats_sha256"])
        self.f.write_index(cache_fixture_revision=2)
        with self.assertRaisesRegex(RuntimeError, "cache changed"):
            bank.chart_at_point(torch.zeros(6))
        changed_index = self.f.open().identity
        self.assertNotEqual(changed_stats["cache_index_sha256"], changed_index["cache_index_sha256"])

    def test_readonly_mmap_and_explicit_failures_without_fallback(self):
        bank = self.f.open()
        self.assertIsInstance(bank._tokens, np.memmap)
        self.assertFalse(bank._tokens.flags.writeable)
        with self.assertRaises(ValueError):
            bank._tokens[0] = 0
        with self.assertRaisesRegex(ValueError, "at least 24 eligible"):
            self.f.open(train=[0])
        with self.assertRaisesRegex(ValueError, "at least 24 eligible"):
            self.f.open(val=list(range(len(self.f.ds.clips))))
        tokens = np.load(self.f.cache / "train_tokens.npy", mmap_mode="r+")
        tokens[:] = 0
        tokens.flush()
        del tokens
        bank = self.f.open()
        with self.assertRaisesRegex(ValueError, "insufficient numerical tangent rank"):
            bank.chart_at_point(torch.zeros(6))
        tokens = np.load(self.f.cache / "train_tokens.npy", mmap_mode="r+")
        tokens[0] = np.nan
        tokens.flush()
        del tokens
        with self.assertRaisesRegex(ValueError, "nonfinite direct distances"):
            self.f.open().chart_at_point(torch.zeros(6))
        self.f.sd[0] = 0
        self.f.write_stats()
        with self.assertRaisesRegex(ValueError, "positive std"):
            self.f.open()

    def test_affine_limit_and_normal_offset_causality(self):
        self.f.mu[:], self.f.sd[:] = 0, 1
        self.f.write_stats()
        tokens = np.load(self.f.cache / "train_tokens.npy", mmap_mode="r+")
        coordinates = np.random.default_rng(104).integers(-4, 5, size=(76, 3))
        tokens[:] = 0
        tokens[:, 0, :] = coordinates
        tokens.flush()
        del tokens
        bank = self.f.open()
        q = torch.tensor([0.2, -0.1, 0.4, 1.5, -2, 3], dtype=torch.float64)
        chart = bank.chart_at_point(q)
        # The affine plane has exactly zero normal curvature. Error here is
        # eigensolver/regression roundoff, not an integration tolerance.
        tolerance = 64 * 24 * torch.finfo(q.dtype).eps
        torch.testing.assert_close(chart.quadratic, torch.zeros_like(chart.quadratic), rtol=0, atol=tolerance)
        tangent = q.new_tensor([0.7, -0.8, 0.2, 0, 0, 0])
        normal = q.new_tensor([0, 0, 0, 1, -1, 2])
        torch.testing.assert_close(chart.project(q, tangent), tangent, rtol=0, atol=tolerance)
        torch.testing.assert_close(chart.project(q, normal), torch.zeros_like(normal), rtol=0, atol=tolerance)
        shifted = bank.chart_at_point(q + normal)
        torch.testing.assert_close(shifted.linear, chart.linear, rtol=0, atol=tolerance)
        torch.testing.assert_close(shifted.quadratic, chart.quadratic, rtol=0, atol=tolerance)
        torch.testing.assert_close(shifted.anchor, q + normal, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
