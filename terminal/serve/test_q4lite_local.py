"""fork: a run config that names its own strata-q4-lite file (serve/q4lite_local.py). No engine, no model, no GPU."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import q4lite_local, qwen4_kind, server  # noqa: E402
from strata_control import qwen4_move  # noqa: E402


class LocalQ4Lite(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name in ("df2.pack", "MTP.strata"):
            (self.dir / name).write_bytes(b"x")
        for target, value in (("_reserves", lambda args, cfg: args), ("_picture_reserve", lambda args, cfg: args), ("reads_pictures", lambda exe, cfg: True)):
            patch = mock.patch.object(q4lite_local, target, value)
            patch.start()
            self.addCleanup(patch.stop)

    def cfg(self, **more) -> dict:
        exe = str(self.dir / ("strata-q4-lite.exe" if os.name == "nt" else "strata-q4-lite"))
        return {"exe": exe, "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-balanced", "mtp": False, "qwen4_df2": str(self.dir / "df2.pack"),
                "qwen4_mtp": str(self.dir / "MTP.strata"), "args": ["--model", "Balanced.strata", "--max-ctx", "204800", "--vision", "V.strata"], **more}

    def args(self, **more) -> list:
        return server.engine_args(self.cfg(**more), announce=False)

    def test_only_a_file_path_is_local_and_it_is_never_moved(self):
        self.assertTrue(q4lite_local.is_local(self.cfg()))
        self.assertFalse(qwen4_kind.needs_move_before_start(self.cfg()))
        model = self.dir / "Qwen4-35B-A3B-Balanced.strata"
        model.write_bytes(b"x")
        self.assertIsNone(qwen4_move.of_config(self.cfg(args=["--model", str(model)])))
        reference = self.cfg(exe="component:strata-q4-lite/strata-q4-lite")
        self.assertFalse(q4lite_local.is_local(reference))
        self.assertTrue(qwen4_kind.needs_move_before_start(reference))

    def test_df2_wins_over_the_mtp_layer_and_off_means_off(self):
        on = self.args(qwen4_df2_mode="on")
        self.assertEqual(on[-2:], ["--df2", str(self.dir / "df2.pack")])
        self.assertNotIn("--mtp", on)
        mtp = self.args(mtp=True)
        self.assertEqual(mtp[-4:], ["--mtp", str(self.dir / "MTP.strata"), "--spec", "2"])
        off = self.args()
        self.assertFalse({"--df2", "--mtp", "--spec"} & set(off))

    def test_the_helper_card_once_and_no_unknown_flag(self):
        got = self.args(expert_gpu="GPU-x", args=["--model", "Balanced.strata", "--kv-grow", "--prefill", "4096", "--parallel", "3"])
        self.assertEqual(got, ["--model", "Balanced.strata", "--expert-gpu", "1"])
        self.assertEqual(self.args(expert_gpu="GPU-x", args=["--model", "m", "--expert-gpu", "1"]).count("--expert-gpu"), 1)

    def test_an_engine_without_the_picture_reader_starts_for_text(self):
        with mock.patch.object(q4lite_local, "reads_pictures", lambda exe, cfg: False):
            self.assertNotIn("--vision", self.args())

    def test_the_gen_keys(self):
        keys = server.StrataEngine.sampling_keys({"temperature": 0.7, "top_p": 0.95, "top_k": 100, "min_p": 0.0, "presence_penalty": 1.5, "seed": 7, "loop_passes": 1,
                                                  "strata_hy4_images": ["/a b.png"]}, q4s=True)
        self.assertEqual(keys, " temperature=0.7 top_p=0.95 top_k=64 penalty_present=1.5 penalty_last_n=64 seed=7 image=/a%20b.png")

    def test_logprobs_are_refused(self):
        engine = mock.Mock(q4s_engine=True)
        with self.assertRaises(ValueError):
            q4lite_local.refuse(engine, {"logit_bias": {"1": 2}})
        q4lite_local.refuse(mock.Mock(q4s_engine=False), {"logit_bias": {"1": 2}})


if __name__ == "__main__":
    unittest.main()
