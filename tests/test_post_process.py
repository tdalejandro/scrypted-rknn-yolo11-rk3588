# Checks that rknn/optimized/yolo11.py post_process() returns the same detections
# as the reference implementation it replaced (tests/reference_yolo.py).
#
# Needs only numpy; no NPU, no rknnlite, no Scrypted:
#
#   python3 tests/test_post_process.py          # tests + timing
#   python3 -m unittest tests/test_post_process.py

import importlib.util
import os
import sys
import time
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# the reference implementation imports common.softmax
sys.path.insert(0, REPO)


def load(name, relpath):
    # load by path: importing the rknn package would pull in rknnlite
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, relpath))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


yolo = load('patched_yolo11', 'rknn/optimized/yolo11.py')
reference = load('reference_yolo', 'tests/reference_yolo.py')

WIDTH, HEIGHT = yolo.IMG_SIZE
STRIDES = (8, 16, 32)


def synthetic_outputs(rng, objects_per_branch, with_score_sum=True, dfl=True):
    """Fake NPU outputs shaped like the 960x544 model: per branch a box tensor,
    a sigmoid class tensor and (optionally) the score_sum tensor."""
    outputs = []
    for stride in STRIDES:
        h, w = HEIGHT // stride, WIDTH // stride
        box_channels = 64 if dfl else 4
        box = rng.normal(0, 2, (1, box_channels, h, w)).astype(np.float32)
        if not dfl:
            box = np.abs(box)
        cls = (1 / (1 + np.exp(-rng.normal(-7, 1, (1, 80, h, w))))).astype(np.float32)
        for _ in range(objects_per_branch):
            y, x, c = rng.integers(h), rng.integers(w), rng.integers(80)
            cls[0, c, y, x] = rng.uniform(0.3, 0.95)
        outputs += [box, cls]
        if with_score_sum:
            outputs.append(np.clip(cls.sum(1, keepdims=True), 0, 1).astype(np.float32))
    return outputs


def canonical(result):
    """Sort detections so two results can be compared regardless of order."""
    boxes, classes, scores = result
    if len(classes) == 0:
        return np.zeros((0, 6))
    rows = np.column_stack((np.asarray(classes, float), np.asarray(scores, float), np.asarray(boxes, float)))
    return rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]


class PostProcessMatchesReference(unittest.TestCase):
    def assertSameDetections(self, outputs):
        expected = canonical(reference.post_process(outputs))
        actual = canonical(yolo.post_process(outputs))
        self.assertEqual(expected.shape, actual.shape)
        np.testing.assert_allclose(actual, expected, atol=1e-3)
        return len(expected)

    def test_empty_scene(self):
        outputs = synthetic_outputs(np.random.default_rng(1), 0)
        self.assertEqual(self.assertSameDetections(outputs), 0)
        self.assertEqual(yolo.post_process(outputs), ([], [], []))

    def test_random_scenes(self):
        rng = np.random.default_rng(2)
        for objects in (1, 5, 40):
            for _ in range(5):
                self.assertGreater(self.assertSameDetections(synthetic_outputs(rng, objects)), 0)

    def test_model_without_score_sum(self):
        outputs = synthetic_outputs(np.random.default_rng(3), 5, with_score_sum=False)
        self.assertGreater(self.assertSameDetections(outputs), 0)

    def test_model_without_dfl(self):
        outputs = synthetic_outputs(np.random.default_rng(4), 5, dfl=False)
        self.assertGreater(self.assertSameDetections(outputs), 0)

    def test_score_exactly_at_threshold_is_kept(self):
        outputs = synthetic_outputs(np.random.default_rng(5), 0)
        outputs[1][0, 2, 10, 20] = np.float32(yolo.OBJ_THRESH)
        self.assertEqual(self.assertSameDetections(outputs), 1)

    def test_class_tie_picks_lowest_class_id(self):
        outputs = synthetic_outputs(np.random.default_rng(6), 0)
        outputs[1][0, 7, 3, 4] = outputs[1][0, 2, 3, 4] = np.float32(0.8)
        self.assertSameDetections(outputs)
        self.assertEqual(int(yolo.post_process(outputs)[1][0]), 2)

    def test_grid_corners(self):
        outputs = synthetic_outputs(np.random.default_rng(7), 0)
        for branch, stride in enumerate(STRIDES):
            h, w = HEIGHT // stride, WIDTH // stride
            for y, x in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)):
                outputs[branch * 3 + 1][0, branch, y, x] = np.float32(0.9)
        self.assertEqual(self.assertSameDetections(outputs), 12)


# plugins/openvino/src/common/coco.py in koush/scrypted
SCRYPTED_COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant",
    "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]

# the class names Scrypted NVR groups as "Vehicle"; anything it does not know is dropped
NVR_VEHICLE_CLASSES = ["bicycle", "car", "motorcycle", "bus", "train", "truck"]


class Labels(unittest.TestCase):
    def test_match_scrypted_coco_labels(self):
        self.assertEqual(list(yolo.CLASSES), SCRYPTED_COCO_LABELS)

    def test_only_the_names_changed(self):
        # same 80 classes in the same order as the model was trained with
        changed = {i for i, (a, b) in enumerate(zip(yolo.CLASSES, reference.CLASSES)) if a != b}
        self.assertEqual(changed, {3, 4, 57, 58, 60, 62})

    def test_every_nvr_vehicle_class_is_emitted(self):
        for name in NVR_VEHICLE_CLASSES:
            self.assertIn(name, yolo.CLASSES)


def timing():
    rng = np.random.default_rng(8)
    for objects in (0, 5, 40):
        outputs = synthetic_outputs(rng, objects)
        line = 'objects/branch={:3d}'.format(objects)
        for name, fn in (('reference', reference.post_process), ('patched', yolo.post_process)):
            for _ in range(5):
                fn(outputs)
            start = time.perf_counter()
            for _ in range(50):
                fn(outputs)
            line += '  {} {:6.2f} ms'.format(name, (time.perf_counter() - start) * 1000 / 50)
        print(line)


if __name__ == '__main__':
    result = unittest.main(exit=False, verbosity=2).result
    if result.wasSuccessful():
        timing()
    sys.exit(not result.wasSuccessful())
