# Checks which model rknn/plugin.py picks for each stored setting and CPU, and
# that every model family gets its own input size, labels and postprocessing.
#
# rknn/plugin.py imports the Scrypted SDK, RKNNLite and numpy at module level,
# none of which exist off the device, so they are replaced by empty stand-ins
# before the file is loaded. Only the pure selection logic is exercised here;
# loading and running the models is checked on the RK3588 itself.
#
# Run from the repository root: python3 tests/test_model_selection.py

import importlib.util
import os
import sys
import types
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def stub(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def anything(name):
    """A stand-in for one SDK class: subclassable, instantiable, indexable.
    Each call returns a distinct class, because a class cannot list the same
    base twice (RKNNPlugin derives from three SDK classes)."""
    return type(name, (), {
        '__init__': lambda self, *args, **kwargs: None,
        '__class_getitem__': classmethod(lambda cls, item: cls),
    })


def load_plugin_module():
    stub('numpy')
    stub('PIL')
    stub('PIL.Image', Image=anything('X'))
    stub('rknnlite')
    stub('rknnlite.api', RKNNLite=anything('X'))
    stub('common')
    stub('common.yolo', parse_yolov9=lambda *a, **k: None)
    stub('common.softmax', softmax=lambda *a, **k: None)  # imported by upstream's yolo.py
    stub('predict', PredictPlugin=anything('PredictPlugin'), Prediction=anything('Prediction'))
    stub('predict.rectangle', Rectangle=anything('X'))
    stub('scrypted_sdk', DeviceProvider=anything('DeviceProvider'), ScryptedDeviceType=anything('ScryptedDeviceType'),
         ScryptedInterface=anything('ScryptedInterface'), Setting=anything('Setting'), Settings=anything('Settings'),
         SettingValue=anything('SettingValue'))

    # the two postprocessing modules and verified_file are plain Python
    package = stub('rknn')
    package.__path__ = [os.path.join(REPO, 'rknn')]
    optimized = stub('rknn.optimized')
    optimized.__path__ = [os.path.join(REPO, 'rknn', 'optimized')]
    stub('rknn.text_recognition', TEXT_RECOGNITION_NATIVE_ID='x', TextRecognition=anything('X'))

    # yolo.py / yolo11.py import numpy; give them the one function they use at import time
    sys.modules['numpy'].float32 = float

    for sub, path in (('rknn.verified_file', 'rknn/verified_file.py'),):
        spec = importlib.util.spec_from_file_location(sub, os.path.join(REPO, path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[sub] = module
        spec.loader.exec_module(module)

    for sub, path in (('rknn.optimized.yolo', 'rknn/optimized/yolo.py'),
                      ('rknn.optimized.yolo11', 'rknn/optimized/yolo11.py')):
        spec = importlib.util.spec_from_file_location(sub, os.path.join(REPO, path))
        module = importlib.util.module_from_spec(spec)
        sys.modules[sub] = module
        spec.loader.exec_module(module)
        setattr(optimized, sub.rsplit('.', 1)[1], module)

    spec = importlib.util.spec_from_file_location('rknn.plugin', os.path.join(REPO, 'rknn', 'plugin.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules['rknn.plugin'] = module
    spec.loader.exec_module(module)
    return module


plugin = load_plugin_module()


class ModelSelection(unittest.TestCase):
    def test_rk3588_defaults_to_the_community_yolo11n(self):
        self.assertEqual(plugin.resolve_model(None, 'rk3588'), 'yolo11n')
        self.assertEqual(plugin.resolve_model('Default', 'rk3588'), 'yolo11n')

    def test_other_cpus_keep_upstream_defaults(self):
        self.assertEqual(plugin.resolve_model(None, 'rk3576'), 'yolov6n')  # no Scrypted model published for it
        self.assertEqual(plugin.resolve_model(None, 'rk3566'), 'yolov6n')

    def test_community_model_is_only_offered_on_rk3588(self):
        self.assertIn('yolo11n', plugin.available_models('rk3588'))
        for cpu in ('rk3562', 'rk3566', 'rk3568', 'rk3576'):
            self.assertNotIn('yolo11n', plugin.available_models(cpu))

    def test_every_listed_choice_resolves_to_itself(self):
        for choice in plugin.available_models('rk3588'):
            if choice != 'Default':
                self.assertEqual(plugin.resolve_model(choice, 'rk3588'), choice)

    def test_unknown_stored_value_falls_back_to_the_default(self):
        self.assertEqual(plugin.resolve_model('not_a_model', 'rk3588'), 'yolo11n')
        self.assertEqual(plugin.resolve_model('yolo11n', 'rk3576'), 'yolov6n')

    def test_choices_start_with_default_and_end_with_the_fallback(self):
        choices = plugin.available_models('rk3588')
        self.assertEqual(choices[0], 'Default')
        self.assertEqual(choices[-1], 'yolov6n')
        self.assertEqual(len(choices), len(set(choices)))


class ModelFamilies(unittest.TestCase):
    def test_each_model_belongs_to_one_family(self):
        self.assertEqual(plugin.model_family('yolo11n'), plugin.FAMILY_YOLO11)
        self.assertEqual(plugin.model_family('yolov6n'), plugin.FAMILY_YOLOV6)
        for name in plugin.scrypted_models['rk3588']:
            self.assertEqual(plugin.model_family(name), plugin.FAMILY_YOLOV9)

    def test_input_sizes_are_what_each_model_was_built_for(self):
        self.assertEqual(plugin.yolo11.IMG_SIZE, (960, 544))
        self.assertEqual(plugin.yolov6.IMG_SIZE, (640, 640))
        self.assertEqual(plugin.scrypted_yolov9_size, (320, 320))

    def test_yolo11_keeps_the_coco_names_the_nvr_knows(self):
        # the whole reason for the patch's label fix: Scrypted NVR drops "motorbike"
        self.assertIn('motorcycle', plugin.yolo11.CLASSES)
        self.assertNotIn('motorbike', plugin.yolo11.CLASSES)
        self.assertEqual(len(plugin.yolo11.CLASSES), 80)

    def test_the_two_postprocessing_modules_are_not_the_same_code(self):
        self.assertIsNot(plugin.yolo11.post_process, plugin.yolov6.post_process)

    def test_community_model_checksum_matches_the_installer(self):
        with open(os.path.join(REPO, 'scripts', 'install-docker.sh')) as f:
            installer = f.read()
        self.assertIn(plugin.COMMUNITY_MODEL_SHA256, installer)


if __name__ == '__main__':
    unittest.main()
