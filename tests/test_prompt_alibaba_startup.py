"""Keep optional Alibaba translation dependencies out of first launch."""
import importlib.util
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import Mock, call, patch

EXTENSION = Path(__file__).resolve().parents[1] / "extensions/sd-webui-prompt-all-in-one-neo"
SDK = {
    "aliyunsdkcore": "aliyun-python-sdk-core",
    "aliyunsdkalimt": "aliyun-python-sdk-alimt",
}


class PromptAlibabaStartupTests(unittest.TestCase):
    def test_clean_startup_does_not_enter_the_alibaba_install(self):
        def run_pip(command, _description):
            if any(package in command for package in SDK.values()):
                raise AssertionError("first startup reached the Alibaba pip step")
        launch = types.SimpleNamespace(is_installed=Mock(return_value=False), run_pip=Mock(side_effect=run_pip))
        with patch.dict(sys.modules, {"launch": launch}):
            runpy.run_path(str(EXTENSION / "install.py"), run_name="__main__")
        self.assertIn(call("install PyExecJS", "sd-webui-prompt-all-in-one: execjs"), launch.run_pip.call_args_list)
        commands = [entry.args[0] for entry in launch.run_pip.call_args_list]
        self.assertIn("install openai", commands)
        self.assertFalse(set(SDK.values()) & {command.split()[-1] for command in commands})

    def test_existing_environment_does_not_repeat_installs(self):
        launch = types.SimpleNamespace(is_installed=Mock(return_value=True), run_pip=Mock())
        with patch.dict(sys.modules, {"launch": launch}):
            runpy.run_path(str(EXTENSION / "install.py"), run_name="__main__")
        launch.run_pip.assert_not_called()

    def test_both_optional_packages_remain_available_for_manual_install(self):
        installed = set()
        def run_pip(command, _description):
            installed.add(command.split()[-1])
        launch = types.SimpleNamespace(is_installed=installed.__contains__, run_pip=Mock(side_effect=run_pip))
        fake_lang = types.ModuleType("scripts.physton_prompt.get_lang")
        fake_lang.get_lang = lambda key, _args: key
        spec = importlib.util.spec_from_file_location("prompt_packages_test", EXTENSION / "scripts/physton_prompt/packages.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"launch": launch, fake_lang.__name__: fake_lang}):
            spec.loader.exec_module(module)
            before = {item["name"]: item for item in module.get_packages_state()}
            for name, package in SDK.items():
                with self.subTest(package=package):
                    self.assertFalse(before[name]["state"])
                    self.assertEqual(before[name]["package"], package)
                    self.assertTrue(module.install_package(name, package)["state"])
            after = {item["name"]: item for item in module.get_packages_state()}
            self.assertTrue(all(after[name]["state"] for name in SDK))
            self.assertEqual(launch.run_pip.call_count, 2)


if __name__ == "__main__":
    unittest.main()
