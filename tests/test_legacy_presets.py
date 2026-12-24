import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from modules_forge import presets


ROOT = Path(__file__).resolve().parents[1]


class LegacyPresetTests(unittest.TestCase):
    def test_migrates_sampling_and_keeps_edited_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            shutil.copyfile(ROOT / "presets" / "builtin.json", path / "builtin.json")
            settings = {
                "forge_preset": "anima",
                "forge_checkpoint_anima": "anima.safetensors",
                "forge_additional_modules_anima": ["vae.safetensors"],
                "anima_t2i_step": 23,
                "anima_t2i_hr_step": 0,
                "anima_t2i_dcfg": 4.0,
                "anima_show_shift": True,
                "flux_t2i_dcfg": 3.5,
            }
            with patch.object(presets, "presets_dir", directory):
                presets.migrate_legacy_presets(settings)
                _, loaded = presets.load_presets(set(), log=False)
                self.assertEqual(loaded["Anima"].t2i.step, 23)
                self.assertEqual(loaded["Anima"].hr.step, 0)
                self.assertEqual(loaded["Anima"].t2i.shift, 4.0)
                self.assertEqual(loaded["Flux.1-Dev"].t2i.dcfg, 3.5)
                self.assertTrue(loaded["Anima"].shift)
                self.assertEqual(settings["forge_preset_models"]["Anima"], {
                    "checkpoint": "anima.safetensors", "modules": ["vae.safetensors"]
                })
                self.assertEqual(settings["forge_checkpoint_anima"], "anima.safetensors")

                overrides = path / "overrides.json"
                edited = json.loads(overrides.read_text(encoding="utf-8"))
                edited["anima"]["t2i"]["step"] = 29
                overrides.write_text(json.dumps(edited), encoding="utf-8")
                presets.migrate_legacy_presets(settings)
                _, loaded = presets.load_presets(set(), log=False)
                self.assertEqual(loaded["Anima"].t2i.step, 29)

    def test_fresh_settings_do_not_generate_an_override_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            shutil.copyfile(ROOT / "presets" / "builtin.json", path / "builtin.json")
            with patch.object(presets, "presets_dir", directory):
                presets.migrate_legacy_presets({})
            self.assertFalse((path / "overrides.json").exists())
