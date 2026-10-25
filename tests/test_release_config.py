"""Static checks for the paper's fixed L7 configuration family."""

from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("BUSI", "Kvasir", "BTMRI", "ISIC", "Covid19", "EUS")
TARGETS = (
    "BUSBRA", "BUSUC", "BUID", "UDIAT", "ColonDB", "ClinicDB",
    "CVC300", "BKAI", "BRISC", "UWaterlooSkinCancer",
)


class L7ConfigTests(unittest.TestCase):
    def test_all_configs_are_strict_l7(self):
        for name in SOURCES + TARGETS:
            with self.subTest(dataset=name):
                path = ROOT / "configs" / f"{name}.yaml"
                self.assertTrue(path.is_file())
                config = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertEqual(set(config), {"DATASET", "TRAIN", "TEST", "MODEL", "FG_ALIGN", "MAIL"})
                self.assertEqual(config["DATASET"]["NAME"], name)
                self.assertEqual(config["MODEL"]["CLIP_MODEL"], "unimedclip")
                self.assertEqual(config["MODEL"]["BACKBONE"], "ViT-B/16")
                self.assertEqual(config["MODEL"]["LAYERS"], list(range(1, 11)))
                self.assertTrue(config["FG_ALIGN"]["ENABLED"])
                self.assertAlmostEqual(config["FG_ALIGN"]["WEIGHT"], 0.02)
                self.assertAlmostEqual(config["FG_ALIGN"]["ANCHOR_WEIGHT"], 0.1)
                self.assertEqual(config["FG_ALIGN"]["ANCHOR_SCHEDULE"], "fixed")
                self.assertTrue(config["FG_ALIGN"]["STOP_GRAD_VISUAL"])
                self.assertTrue(config["MAIL"]["ENABLED"])
                self.assertEqual(config["MAIL"]["RANK"], 8)
                self.assertEqual((config["MAIL"]["START_LAYER"], config["MAIL"]["END_LAYER"]), (8, 10))
                self.assertEqual(config["MAIL"]["INJECTION_POINTS"], ["pre_pvl", "pvl_output", "pre_encoder"])
                self.assertTrue(config["TEST"]["USE_LATEST"])
                self.assertFalse(config["TRAIN"]["SAVE_BEST"])
                self.assertEqual(config["TRAIN"]["NUM_EPOCHS"], 10 if name == "EUS" else 100)


if __name__ == "__main__":
    unittest.main()
