"""Tests of the BEES tools (tools/bees): conversion, prior file layout, tiling / stitching, spikes, table.

Run (repo root): python -m unittest tests.test_bees
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "bees"))
sys.path.insert(0, os.path.join(ROOT, "tools", "v18"))

import aggregate_bees  # noqa: E402
import convert_bees  # noqa: E402
import tiles  # noqa: E402
from dataset.stream_windows import load_npz_events  # noqa: E402


def fake_bees(rng, n=6000, n_bee=1500):
    """x, y, p, t_us rows sorted by t; returns (all, bee rows, background rows)."""
    x = rng.randint(0, 1280, n)
    y = rng.randint(0, 720, n)
    p = rng.randint(0, 2, n)
    t = np.sort(rng.randint(5000, 4999999, n))
    a = np.stack([x, y, p, t], 1).astype(np.int64)
    a = np.unique(a, axis=0)
    a = a[np.argsort(a[:, 3], kind="stable")]
    bee = np.zeros(len(a), bool)
    bee[rng.choice(len(a), n_bee, replace=False)] = True
    return a, a[bee], a[~bee]


class TestConvert(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        rng = np.random.RandomState(0)
        self.all, self.bee, self.bg = fake_bees(rng)
        for name, a in (("bees.csv", self.all), ("bees_only.csv", self.bee), ("background_only.csv", self.bg)):
            np.savetxt(os.path.join(self.tmp, name), a, fmt="%d", delimiter=",")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_labels_partition(self):
        allev, label = convert_bees.load_bees(self.tmp)
        self.assertEqual(len(allev), len(self.all))
        self.assertEqual(int(label.sum()), len(self.bee))
        k = convert_bees.event_key
        self.assertTrue(np.array_equal(np.sort(k(allev[label])), np.sort(k(self.bee))))

    def test_bad_partition_raises(self):
        np.savetxt(os.path.join(self.tmp, "background_only.csv"), self.bg[:-5], fmt="%d", delimiter=",")
        with self.assertRaises(ValueError):
            convert_bees.load_bees(self.tmp)

    def test_binning_and_read_back(self):
        allev, label = convert_bees.load_bees(self.tmp)
        for f in (1, 2, 4):
            ev_loc, evs_norm, (h, w) = convert_bees.convert(allev, label, f)
            self.assertEqual((h, w), (720 // f, 1280 // f))
            self.assertTrue(np.array_equal(ev_loc[:, 0], allev[:, 0] // f))
            self.assertTrue(np.array_equal(ev_loc[:, 2], allev[:, 3] // 1000))
            self.assertTrue(np.array_equal(evs_norm[:, 4] > 0.5, label))
            self.assertTrue(np.array_equal(evs_norm[:, 3], allev[:, 2].astype(np.float32)))
            path = os.path.join(self.tmp, "x%d.npz" % f)
            np.savez(path, ev_loc=ev_loc, evs_norm=evs_norm)
            seq = load_npz_events(path, h, w, 50, 0, 5)
            self.assertEqual(seq.n_events, len(allev))
            self.assertEqual(seq.n_windows, int(ev_loc[:, 2].max()) // 50 + 1)


class TestPriorLayout(unittest.TestCase):
    def test_z0_file_reads_in_sdm_loader(self):
        import common as C
        from probe_bees import write_z0
        tmp = tempfile.mkdtemp()
        try:
            rng = np.random.RandomState(1)
            n = 500
            loc = np.stack([rng.randint(0, 1280, n), rng.randint(0, 720, n), np.sort(rng.randint(0, 5000, n))], 1)
            lab = rng.rand(n) < 0.3
            norm = np.zeros((n, 6), np.float32)
            norm[:, 3], norm[:, 4], norm[:, 5] = rng.randint(0, 2, n), lab, lab
            os.makedirs(os.path.join(tmp, "data", "test"))
            np.savez(os.path.join(tmp, "data", "test", "bees.npz"), ev_loc=loc.astype(np.int64), evs_norm=norm)
            logit = rng.randn(n).astype(np.float32)
            write_z0(os.path.join(tmp, "z0", "z0_test", "bees.npz"), logit, lab, np.log(30.0), 50)
            recs = C.load_split(os.path.join(tmp, "z0"), os.path.join(tmp, "data"), "test", 11)
            self.assertEqual(len(recs), 1)
            r = recs[0]
            self.assertTrue(np.allclose(r["z0"], np.clip(logit - np.log(30.0), -20, 20), atol=1e-5))
            # the report threshold 0.9 on the raw logit sits at tau on the calibrated scale
            self.assertAlmostEqual(C.tau_of(r["log_w"]), np.log(9.0) - np.log(30.0), places=5)
            self.assertEqual(r["n_win"], int(loc[:, 2].max()) // 50 + 1)
        finally:
            shutil.rmtree(tmp)


class TestTiles(unittest.TestCase):
    def test_every_event_once_and_stitch_is_exact(self):
        tmp = tempfile.mkdtemp()
        try:
            rng = np.random.RandomState(2)
            n = 20000
            x, y = rng.randint(0, 1280, n), rng.randint(0, 720, n)
            t = np.sort(rng.randint(0, 5000, n))
            lab = rng.rand(n) < 0.3
            norm = np.zeros((n, 6), np.float32)
            norm[:, 4], norm[:, 5] = lab, lab
            src = os.path.join(tmp, "bees.npz")
            np.savez(src, ev_loc=np.stack([x, y, t], 1).astype(np.int64), evs_norm=norm)
            tiles.make(src, os.path.join(tmp, "tiles"))
            with np.load(os.path.join(tmp, "tiles", "index.npz")) as idx:
                self.assertTrue((idx["owner"] >= 0).all())
                geo = {str(nm): np.array(g) for nm, g in zip(idx["names"], idx["geometry"])}
            pred = os.path.join(tmp, "pred")
            os.makedirs(pred)
            for nm, g in geo.items():
                with np.load(os.path.join(tmp, "tiles", "test", nm)) as d:
                    loc = np.array(d["ev_loc"])
                # inside the EV-UAV sensor: the baseline evaluator's 260 x 346 false-alarm frame
                self.assertLessEqual(int(loc[:, 0].max()), 345)
                self.assertLessEqual(int(loc[:, 1].max()), 259)
                gx = loc[:, 0] + g[2]                    # global x of the tile's events
                np.savez(os.path.join(pred, nm), prob=(gx % 3 == 0).astype(np.float32))
            prob = tiles.stitch_probs(os.path.join(tmp, "tiles", "index.npz"), pred)
            self.assertTrue(np.array_equal(prob > 0.5, x % 3 == 0))
            res = tiles.stitch(os.path.join(tmp, "tiles", "index.npz"), src, pred, os.path.join(tmp, "m", "m.json"))
            self.assertAlmostEqual(res["acc"], float(np.mean((x % 3 == 0)[lab])), places=6)
        finally:
            shutil.rmtree(tmp)


class TestFolds(unittest.TestCase):
    def test_seconds_and_splits(self):
        import make_folds
        tmp = tempfile.mkdtemp()
        try:
            rng = np.random.RandomState(3)
            n = 3000
            t = np.sort(rng.randint(5, 5000, n))
            loc = np.stack([rng.randint(0, 1280, n), rng.randint(0, 720, n), t], 1).astype(np.int64)
            norm = np.zeros((n, 6), np.float32)
            norm[:, 4] = rng.rand(n) < 0.3
            os.makedirs(os.path.join(tmp, "data", "test"))
            np.savez(os.path.join(tmp, "data", "test", "bees.npz"), ev_loc=loc, evs_norm=norm)
            os.makedirs(os.path.join(tmp, "z0", "z0_test"))
            traj = np.arange(n, dtype=np.float32)[:, None]
            np.savez(os.path.join(tmp, "z0", "z0_test", "bees.npz"), traj=traj, labels=norm[:, 4],
                     log_w=np.float32(np.log(30.0)), window_ms=np.int64(50))
            secs = make_folds.seconds_of(os.path.join(tmp, "data"), os.path.join(tmp, "z0"))
            self.assertEqual(sum(len(s["traj"]) for s in secs), n)
            for s, rec in enumerate(secs):
                self.assertTrue((rec["ev_loc"][:, 2] >= 0).all() and (rec["ev_loc"][:, 2] < 1000).all())
                orig = traj[(t >= 1000 * s) & (t < 1000 * (s + 1)), 0]
                self.assertTrue(np.array_equal(rec["traj"][:, 0], orig))       # priors follow their events
            root, card = make_folds.write_fold(os.path.join(tmp, "folds"), 4, secs, (720, 1280))
            self.assertEqual(card["splits"]["test"], ["bees_s4.npz"])
            self.assertEqual(card["splits"]["val"], ["bees_s0.npz"])
            self.assertEqual(len(card["splits"]["train"]), 3)
            self.assertEqual(card["valid_resolution"], [1280, 720])
            self.assertTrue(os.path.exists(os.path.join(root, "z0_val", "bees_s0.npz")))
        finally:
            shutil.rmtree(tmp)


class TestSpikes(unittest.TestCase):
    def test_commit_and_spike_window(self):
        import eval_sdnet_bees as E
        rec = {"x": np.array([5, 6, 7], np.int32), "y": np.array([1, 2, 3], np.int32),
               "win": np.array([0, 2, 4], np.int32), "F": np.array([3, 3, 1], np.int16),
               "z0": np.array([10.0, 0.0, 0.1], np.float32)}
        U = np.array([[9.0, 9.0, 9.0], [0.5, 3.0, 3.0], [0.0, -5.0, -5.0]], np.float32)
        cols = E.commit_columns([rec], [U], 0.0, [2.0, 2.0, 2.0, 0.0])
        Z, last, L = cols[0]
        self.assertEqual(list(L), [0, 2, 2])                   # confident prior / wait one window / deadline
        msg = E.spikes_of([rec], cols, 0.0)[0]
        self.assertEqual(list(msg["own_step"]), [-1, 1, 1])
        self.assertEqual(list(msg["mwin"]), [3, 5])            # spike in window win + L - 1
        self.assertEqual(list(msg["mtype"]), [1, 0])


class TestChangeRate(unittest.TestCase):
    def test_change_rates(self):
        import eval_sdnet_bees as E
        # 3 events, columns [z0, u1, u2]; tau 0; deadline = last column
        Z = np.array([[5.0, 4.0, 3.0], [-1.0, 1.0, 2.0], [0.5, -2.0, -3.0]])
        last = np.array([2, 2, 2])
        L = np.array([0, 1, 0])                    # committed at arrival / step 1 / arrival
        r = E.change_rates([(Z, last, L)], 0.0)
        # event 0: + vs + ; event 1: + vs + ; event 2: + vs - (a change, not entered)
        self.assertAlmostEqual(r["change_rate_all"], 1 / 3.0)
        self.assertAlmostEqual(r["change_rate_born"], 0.0)


class TestStreamFolds(unittest.TestCase):
    def test_masks_and_policies(self):
        import eval_stream_folds as S
        sec = np.array([0, 0, 1, 2, 3, 4, 4])
        test, cal = S.fold_masks(sec, 4, 5, "other")
        self.assertEqual(list(test), [False] * 5 + [True, True])
        self.assertTrue(np.array_equal(cal, ~test))
        test, cal = S.fold_masks(sec, 4, 5, "val")
        self.assertEqual(list(np.nonzero(cal)[0]), [0, 1])          # val second of fold 4 = second 0
        Z = np.array([[3.0, 3.0, 3.0], [0.5, 2.0, 2.0], [0.1, -0.2, 0.3]])
        last = np.array([2, 2, 1])
        cols = S.policy_columns(Z, last, 0.0, [1.0, 1.5, 0.0])
        self.assertEqual(list(cols["sdnet"]), [0, 1, 1])
        self.assertEqual(list(cols["sdnet_deadline"]), [2, 2, 1])
        self.assertEqual(list(cols["sdnet_own_slice"]), [1, 1, 1])
        self.assertEqual(list(cols["sdnet_entry_wait0"]), [0, 1, 1])  # decisive prior stays at arrival

    def test_pool_sums_over_folds(self):
        import eval_stream_folds as S
        p = S.Pool()
        lab = np.array([True, True, False, False])
        up = np.array([True, False, True, False])
        p.add(np.array([True, False, True, False]), lab, up)
        p.add(np.array([True, True, False, False]), lab, up)
        r = p.result()
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (3, 1, 1))
        self.assertAlmostEqual(r["iou"], 3 / 5.0)
        self.assertEqual(len(r["iou_per_fold"]), 2)


class TestStitchDecisions(unittest.TestCase):
    def test_split_policy_files(self):
        import stitch_decisions as D
        tmp = tempfile.mkdtemp()
        try:
            dec = {"names": np.array(["tile_a.npz", "tile_b.npz"]), "start": np.array([0, 2, 5]),
                   "z_sdnet": np.array([-5.0, 5.0, 0.0, 1.0, -1.0], np.float32)}
            D.split_policy(dec, "z_sdnet", np.log(30.0), tmp)
            with np.load(os.path.join(tmp, "tile_b.npz")) as d:
                p = d["prob"]
            self.assertEqual(len(p), 3)
            self.assertAlmostEqual(float(p[0]), 30.0 / 31.0, places=5)   # sigmoid(0 + log 30)
        finally:
            shutil.rmtree(tmp)


class TestTileFolds(unittest.TestCase):
    def test_seconds_tiles_and_splits(self):
        import make_tile_folds as M
        tmp = tempfile.mkdtemp()
        try:
            rng = np.random.RandomState(4)
            n = 6000
            t = np.sort(rng.randint(5, 5000, n))
            loc = np.stack([rng.randint(0, 1280, n), rng.randint(0, 720, n), t], 1).astype(np.int64)
            norm = np.zeros((n, 6), np.float32)
            norm[:, 3] = rng.randint(0, 2, n)
            norm[:, 4] = norm[:, 5] = rng.rand(n) < 0.3
            os.makedirs(os.path.join(tmp, "x1", "test"))
            src = os.path.join(tmp, "x1", "test", "bees.npz")
            np.savez(src, ev_loc=loc, evs_norm=norm)
            out = os.path.join(tmp, "tf")
            counts = [M.write_second(loc, norm, s, out) for s in range(5)]
            self.assertEqual(sum(counts), n)
            for s in range(5):
                with np.load(os.path.join(out, "seconds", "s%d" % s, "full", "test", "bees.npz")) as d:
                    tl = np.asarray(d["ev_loc"])[:, 2]
                self.assertTrue((tl >= 0).all() and (tl < 1000).all())
                names = sorted(os.listdir(os.path.join(out, "seconds", "s%d" % s, "test")))
                self.assertEqual(len(names), 12)
                self.assertTrue(all(nm.startswith("s%d_tile_" % s) for nm in names))
                with np.load(os.path.join(out, "seconds", "s%d" % s, "index.npz")) as idx:
                    self.assertTrue((idx["owner"] >= 0).all())
                    self.assertEqual(sorted(str(v) for v in idx["names"]), names)
            self.assertEqual(M.split_of(4), {"test": [4], "val": [0], "train": [1, 2, 3]})
        finally:
            shutil.rmtree(tmp)


class TestFoldConfig(unittest.TestCase):
    def test_d1_d2(self):
        import make_fold_config as F
        base = {"root": "/evuav", "n_windows": 160, "epochs": 50, "stats_path": "configs/s.json", "seed": 37,
                "segments": [[0, 15], [144, 159]], "save_root": "log/x"}
        c1 = F.fold_config(base, "/tf/f0", "D1", "/run/f0/backbone", 37, "/ck/bb.pt")
        self.assertEqual((c1["root"], c1["n_windows"]), ("/tf/f0", 0))
        self.assertEqual(c1["stats_path"], os.path.join("/run/f0", "train_stats.json"))  # mixed stats, outside save_root
        self.assertTrue(c1["init_from"].endswith("bb.pt"))
        self.assertTrue(all(b <= 19 for _, b in c1["segments"]))
        c2 = F.fold_config(base, "/tf/f0", "D2", "/run/f0/backbone", 37, "/ck/bb.pt", epochs=3)
        self.assertNotIn("init_from", c2)
        self.assertEqual(c2["stats_path"], os.path.join("/run/f0", "train_stats.json"))      # outside save_root
        self.assertEqual(c2["epochs"], 3)
        self.assertEqual(base["n_windows"], 160)                     # the checkpoint config is not modified


class TestMixStats(unittest.TestCase):
    def test_q99_from_pretrained_balance_from_fold(self):
        import torch
        import mix_stats
        tmp = tempfile.mkdtemp()
        try:
            ev = {"q99": [1.0] * 12, "pos_weight": 30.0, "train_neg": 900, "train_pos": 10}
            bees = {"q99": [5.0] * 12, "pos_weight": 2.5, "train_neg": 250, "train_pos": 100}
            for name, s in (("ev.json", ev), ("bees.json", bees)):
                with open(os.path.join(tmp, name), "w") as fh:
                    json.dump(s, fh)
            torch.save({"config": {"stats_path": os.path.join(tmp, "ev.json")}}, os.path.join(tmp, "ck.pt"))
            sys.argv = ["mix_stats.py", "--bees", os.path.join(tmp, "bees.json"), "--checkpoint",
                        os.path.join(tmp, "ck.pt"), "--out", os.path.join(tmp, "out.json")]
            mix_stats.main()
            with open(os.path.join(tmp, "out.json")) as fh:
                out = json.load(fh)
            self.assertEqual(out["q99"], [1.0] * 12)              # input scale of the pretrained network
            self.assertEqual(out["pos_weight"], 2.5)               # class balance of the BEES fold
            self.assertEqual((out["train_neg"], out["train_pos"]), (250, 100))
        finally:
            shutil.rmtree(tmp)


class TestAggregateAll(unittest.TestCase):
    def test_groups(self):
        import aggregate_all as A
        tmp = tempfile.mkdtemp()
        try:
            m = {"all": {"iou": 0.5, "acc": 0.6, "precision": 0.7}}
            os.makedirs(os.path.join(tmp, "v5s37", "probe"))
            with open(os.path.join(tmp, "v5s37", "probe", "metrics.json"), "w") as fh:
                json.dump(m, fh)
            for k in range(5):
                d = os.path.join(tmp, "dfolds", "cmp_D2", "PACT", "f%d" % k)
                os.makedirs(d)
                with open(os.path.join(d, "metrics.json"), "w") as fh:
                    json.dump({"tp": 3, "fp": 1, "fn": 1, "iou": 0.6}, fh)
            sys.argv = ["aggregate_all.py", "--root", tmp]
            A.main()
            with open(os.path.join(tmp, "summary_all.json")) as fh:
                s = json.load(fh)
            rows = {r["method"]: r for r in s["rows"]}
            self.assertAlmostEqual(rows["PACT (D2; offline)"]["stats"]["iou"]["mean"], 15 / 25.0)
            self.assertAlmostEqual(rows["Streaming SNN, full frame (Z1)"]["stats"]["iou"]["mean"], 0.5)
        finally:
            shutil.rmtree(tmp)


class TestAggregate(unittest.TestCase):
    def test_table(self):
        tmp = tempfile.mkdtemp()
        try:
            for i, tag in enumerate(("v5s37", "v5s38")):
                os.makedirs(os.path.join(tmp, tag, "probe"))
                m = {"all": {"iou": 0.5 + 0.1 * i, "acc": 0.6, "precision": 0.7},
                     "upper_half": {"iou": 0.8}, "lower_half": {"iou": 0.4}}
                with open(os.path.join(tmp, tag, "probe", "metrics.json"), "w") as fh:
                    json.dump(m, fh)
                os.makedirs(os.path.join(tmp, tag, "coopw_s0"))
                pol = {"iou": 0.4, "acc": 0.5, "precision": 0.9, "born_frac": 0.3, "latency_ms_target": 90.0,
                       "iou_upper_half": 0.7, "iou_lower_half": 0.2}
                with open(os.path.join(tmp, tag, "coopw_s0", "eval_bees.json"), "w") as fh:
                    json.dump({"sdnet": pol, "one_pop": pol}, fh)
            sys.argv = ["aggregate_bees.py", "--root", tmp]
            aggregate_bees.main()
            with open(os.path.join(tmp, "summary.json")) as fh:
                s = json.load(fh)
            self.assertAlmostEqual(s["table"]["backbone"]["iou"]["mean"], 0.55)
            self.assertEqual(s["table"]["sdnet"]["iou"]["n"], 2)
            self.assertTrue(os.path.exists(os.path.join(tmp, "summary.md")))
        finally:
            shutil.rmtree(tmp)

    def test_infold_pooling(self):
        tmp = tempfile.mkdtemp()
        try:
            folds = [(10, 5, 5, 100.0), (30, 5, 10, 200.0)]          # tp, fp, fn, target latency (ms)
            for k, (tp, fp, fn, lat) in enumerate(folds):
                d = os.path.join(tmp, "infold_v5s37_s0", "f%d" % k, "eval")
                os.makedirs(d)
                pol = {"iou": tp / (tp + fp + fn), "tp": tp, "fp": fp, "fn": fn, "born_frac": 1.0,
                       "latency_ms_target": lat}
                with open(os.path.join(d, "eval_bees.json"), "w") as fh:
                    json.dump({"events": 1000, "backbone": {"iou": 0.1, "tp": 1, "fp": 1, "fn": 1},
                               "one_pop": pol, "sdnet_own_slice": pol, "sdnet": pol, "sdnet_deadline": pol}, fh)
            rows = {r["policy"]: r for r in aggregate_bees.infold_rows(tmp)}
            self.assertEqual(set(rows), {"backbone", "one_pop", "sdnet_own_slice", "sdnet", "sdnet_deadline"})
            s = rows["sdnet"]
            self.assertEqual((s["tp"], s["fp"], s["fn"]), (40, 10, 15))
            self.assertAlmostEqual(s["iou"], 40 / 65.0)
            self.assertAlmostEqual(s["latency_ms_target"], (100.0 * 15 + 200.0 * 40) / 55.0)   # weighted by tp + fn
            self.assertIsNone(rows["backbone"]["latency_ms_target"])
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
