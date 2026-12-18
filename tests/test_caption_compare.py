"""Decoder comparison: the selection rule, the fairness check, the bootstrap and one whole run on tiny files."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import torch

from src.caption_compare import (check_same_protocol, comparison_table, load_captions, paired_bootstrap,
                                 run_comparison, select_decoder)
from src.evaluation.captioning import caption_scores

RUN = {"encoder_checkpoint": "models/encoder.pth", "data": {"min_freq": 5}, "train_captions": 10,
       "generation": {"beam_size": 3}, "decoder_parameters": 100,
       "training": {"epochs": 20, "early_stopping": 8, "metric": "cider", "seed": 42, "lr": 0.1}}
REFERENCES = [["a red bird with a crown", "this red bird has a crown"], ["a blue bird", "this bird is blue"],
              ["a green duck with a long neck", "a duck that is green"]]
CAPTIONS = {"gru": ["a red bird with a crown", "a blue bird", "a green duck"], "lstm": ["a bird", "a bird", "a bird"]}


def scores(rows):
    return pd.DataFrame(rows, columns=["decoder", "split", "beam_size", "cider"])


class SelectionTests(unittest.TestCase):
    def test_uses_validation_and_the_beam_size_only(self):
        table = scores([("lstm", "validation", 3, 0.5), ("gru", "validation", 3, 0.6),
                        ("lstm", "validation", 1, 0.9), ("lstm", "test", 3, 0.9), ("gru", "test", 3, 0.1)])
        self.assertEqual(select_decoder(table), "gru")
        self.assertEqual(select_decoder(table, beam_size=1), "lstm")

    def test_needs_validation_scores(self):
        with self.assertRaises(ValueError):
            select_decoder(scores([("gru", "test", 3, 0.6)]))

    def test_table_keeps_only_the_named_runs(self):
        results = scores([("lstm", "validation", 3, 0.9), ("lstm", "validation", 3, 0.5), ("gru", "validation", 3, 0.6)])
        results["checkpoint"] = ["lstm_old.pth", "lstm_new.pth", "gru_new.pth"]
        table = comparison_table(results, {"lstm": "lstm_new", "gru": "gru_new"})
        self.assertEqual(list(table["cider"]), [0.5, 0.6])
        self.assertEqual(list(table["selected"]), [False, True])
        with self.assertRaisesRegex(ValueError, "transformer_new"):
            comparison_table(results, {"transformer": "transformer_new"})


class ProtocolTests(unittest.TestCase):
    def test_own_optimizer_settings_are_allowed(self):
        other = copy.deepcopy(RUN)
        other["training"]["lr"] = 0.5
        check_same_protocol({"lstm": RUN, "gru": other})

    def test_another_encoder_or_patience_is_refused(self):
        encoder, patience = copy.deepcopy(RUN), copy.deepcopy(RUN)
        encoder["encoder_checkpoint"] = "models/other.pth"
        patience["training"]["early_stopping"] = 4
        with self.assertRaisesRegex(ValueError, "encoder_checkpoint"):
            check_same_protocol({"lstm": RUN, "gru": encoder})
        with self.assertRaisesRegex(ValueError, "early_stopping"):
            check_same_protocol({"lstm": RUN, "gru": patience})


class BootstrapTests(unittest.TestCase):
    def test_clear_difference_excludes_zero(self):
        result = paired_bootstrap([2.0, 3.1, 4.0, 5.2] * 20, [1.0, 2.0, 3.0, 4.0] * 20)
        self.assertAlmostEqual(result["difference"], 1.075)
        self.assertGreater(result["low"], 0)
        self.assertLess(result["low"], result["high"])

    def test_no_difference_includes_zero(self):
        result = paired_bootstrap([1.0, 0.0] * 50, [0.0, 1.0] * 50)
        self.assertLess(result["low"], 0)
        self.assertGreater(result["high"], 0)


class RunComparisonTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        rows = []
        for decoder, captions in CAPTIONS.items():
            history = [{"epoch": e, "val_loss": 2.0 / e, "cider": 0.1 * e, "seconds": 2.0} for e in [1, 2]]
            torch.save({"run": RUN, "history": history, "epoch": 2}, self.root / f"{decoder}_run.pth")
            for split in ["validation", "test"]:
                for beam in [3, 1]:
                    items = [{"index": i, "caption": c, "references": r}
                             for i, (c, r) in enumerate(zip(captions, REFERENCES))]
                    (self.root / f"{decoder}_run_{split}_beam{beam}.json").write_text(json.dumps(items))
                    rows.append({"checkpoint": f"{decoder}_run.pth", "decoder": decoder, "split": split,
                                 "beam_size": beam, "images": 3, **caption_scores(captions, REFERENCES),
                                 "distinct_captions": 0.5, "best_epoch": 2})
        pd.DataFrame(rows).to_csv(self.root / "caption_results.csv", index=False)
        pd.DataFrame([{"split": "test", "baseline": b, "cider": 0.2} for b in ["constant", "human"]]
                     ).to_csv(self.root / "caption_baselines.csv", index=False)

    def run_it(self):
        return run_comparison(self.root, self.root, self.root, self.root / "figures",
                              runs={"lstm": "lstm_run", "gru": "gru_run"}, workers=1)

    def test_writes_every_table_and_figure(self):
        table = self.run_it()
        self.assertEqual(set(table.loc[table["selected"], "decoder"]), {"gru"})
        beam = table[(table["beam_size"] == 3) & (table["split"] == "test")].set_index("decoder")
        self.assertEqual(beam["different_captions"].to_dict(), {"lstm": 1, "gru": 3})
        for name in ["decoder_comparison.csv", "decoder_histories.csv", "decoder_differences.csv",
                     "figures/decoder_comparison.png", "figures/decoder_training_curves.png"]:
            self.assertTrue((self.root / name).is_file(), name)

    def test_refuses_captions_that_do_not_match_the_scores(self):
        path = self.root / "gru_run_test_beam3.json"
        items = json.loads(path.read_text())
        items[0]["caption"] = "a purple fish"
        path.write_text(json.dumps(items))
        with self.assertRaisesRegex(ValueError, "do not give the CIDEr"):
            self.run_it()

    def test_refuses_captions_out_of_order(self):
        path = self.root / "shuffled.json"
        path.write_text(json.dumps([{"index": 1, "caption": "a", "references": ["a"]},
                                    {"index": 0, "caption": "b", "references": ["b"]}]))
        with self.assertRaisesRegex(ValueError, "order"):
            load_captions(path)


if __name__ == "__main__":
    unittest.main()
