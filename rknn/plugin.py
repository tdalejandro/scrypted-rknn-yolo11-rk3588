import asyncio
import concurrent.futures
import os
import platform
import sys
import threading
import traceback
from typing import Any, Coroutine, List, Tuple

import numpy as np
from PIL.Image import Image
from rknnlite.api import RKNNLite

from predict import PredictPlugin, Prediction
from predict.rectangle import Rectangle

import scrypted_sdk
from scrypted_sdk import DeviceProvider, ScryptedDeviceType, ScryptedInterface

# for Rockchip-optimized models, the postprocessing is slightly different from the original models
from .optimized.yolo import post_process, IMG_SIZE, CLASSES

from .text_recognition import TEXT_RECOGNITION_NATIVE_ID, TextRecognition
from .verified_file import sha256_of, sync_verified


rknn_verbose = False
LIB_VERSION = '2.3.2'
LIB_SHA256 = 'd31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8'
lib_download = 'https://github.com/airockchip/rknn-toolkit2/raw/v{}/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so'.format(LIB_VERSION)
# pinned to a commit rather than a branch, so the file behind the URL can never
# drift away from MODEL_SHA256
model_download_tmpl = 'https://github.com/tdalejandro/scrypted-rknn-yolo11-rk3588/raw/cc877aceeab6ccf7854c45eb81cd68318a112d4b/models/{}_{}_optimized.rknn'
MODEL_SHA256 = 'f0ef2a43d4e9bc3ac56b9b2da2d02b60a3826887d624b9924da31539b74feeae'
lib_path = '/usr/lib/librknnrt.so'
DEFAULT_MAX_WORKERS = 4
stderr_filter_lock = threading.Lock()


def ensure_compatibility_and_get_cpu():
    err_msg = 'RKNN plugin is only supported on Linux/ARM64 platform with a Rockchip CPU'
    if platform.machine() != 'aarch64':
        raise RuntimeError(err_msg)

    if platform.system() != 'Linux':
        raise RuntimeError(err_msg)

    try:
        with open('/proc/device-tree/compatible') as f:
            device_compatible_str = f.read()
            if 'rk3562' in device_compatible_str:
                return 'rk3562'
            elif 'rk3566' in device_compatible_str:
                return 'rk3566'
            elif 'rk3568' in device_compatible_str:
                return 'rk3568'
            elif 'rk3576' in device_compatible_str:
                return 'rk3576'
            elif 'rk3588' in device_compatible_str:
                return 'rk3588'
            else:
                raise RuntimeError(err_msg)
    except IOError as e:
        print('Failed to read /proc/device-tree/compatible: {}'.format(e))
        print('If you are running this via Docker, ensure you are launching the container with --privileged option')
        raise


def parse_int(value, default, minimum=None, maximum=None):
    try:
        ret = int(value)
    except (TypeError, ValueError):
        ret = default
    if minimum is not None:
        ret = max(ret, minimum)
    if maximum is not None:
        ret = min(ret, maximum)
    return ret


# Noise emitted by the RKNN runtime when querying dynamic ranges on a
# static-shape model; harmless per Rockchip, so it is filtered from the logs.
INIT_LOG_IGNORED_PATTERNS = (
    'RKNN_QUERY_INPUT_DYNAMIC_RANGE',
    'RKNN_ERR_MODEL_INVALID',
    'If it is a static shape RKNN model, please ignore',
)


def init_runtime_quiet(rknn):
    """Run rknn.init_runtime() while filtering known static-shape warnings.

    The RKNN runtime logs directly to the process stdout/stderr file
    descriptors, so both are temporarily redirected into a pipe. The pipe is
    drained on a helper thread while init_runtime() runs, so a chatty runtime
    can never fill the pipe buffer and deadlock the init call. The captured
    output is then replayed with the ignored patterns removed.
    """
    with stderr_filter_lock:
        read_fd, write_fd = os.pipe()
        chunks = []

        def drain():
            with os.fdopen(read_fd, 'rb') as reader:
                chunks.append(reader.read())

        drain_thread = threading.Thread(target=drain, name='rknn-init-log-drain')
        saved_stdout_fd = os.dup(1)
        saved_stderr_fd = os.dup(2)
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(write_fd, 1)
        os.dup2(write_fd, 2)
        os.close(write_fd)
        drain_thread.start()
        try:
            ret = rknn.init_runtime()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_stdout_fd, 1)
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)
            # stdout/stderr no longer reference the pipe, so the drain thread
            # sees EOF and finishes.
            drain_thread.join()

        captured = b''.join(chunks).decode(errors='replace').splitlines()
        for line in captured:
            if not any(pattern in line for pattern in INIT_LOG_IGNORED_PATTERNS):
                print(line)
        return ret


class RKNNPlugin(PredictPlugin, DeviceProvider):
    labels = {i: CLASSES[i] for i in range(len(CLASSES))}
    rknn_runtimes: dict
    executor: concurrent.futures.ThreadPoolExecutor
    text_recognition: TextRecognition = None
    cpu: str

    def __init__(self, nativeId=None):
        super().__init__(nativeId)
        self.cpu = ensure_compatibility_and_get_cpu()
        if self.cpu != 'rk3588':
            raise RuntimeError(
                'This community YOLO11n patch only ships an RK3588 model, but detected {}. '
                'Restore the original @scrypted/rknn plugin for other Rockchip SoCs.'.format(self.cpu))
        self.modelName = 'yolo11n'

        self.rknn_runtimes = {}
        self.max_workers = parse_int(os.environ.get('SCRYPTED_RKNN_MAX_WORKERS'), DEFAULT_MAX_WORKERS, 1, 4)
        print('RKNN max workers: {}'.format(self.max_workers))

        files_path = os.path.join(os.environ['SCRYPTED_PLUGIN_VOLUME'], 'files')

        installation = os.environ.get('SCRYPTED_INSTALL_ENVIRONMENT')
        if installation in ('docker', 'lxc'):
            # /usr/lib is lost every time the container is recreated. Keep a
            # verified copy in the plugin volume and only go to the network
            # when neither copy is valid, so the detector still starts offline
            # and a truncated download can never be mistaken for the library.
            lib_cache = os.path.join(files_path, 'librknnrt-{}.so'.format(LIB_VERSION))
            action = sync_verified(lib_path, lib_cache, LIB_SHA256,
                                   lambda path: self.downloadFile(lib_download, os.path.basename(path)))
            print('librknnrt.so {}: {}'.format(LIB_VERSION, action))
        elif not os.path.exists(lib_path):
            raise RuntimeError('librknnrt.so not found. Please download it from {} and place it at {}'.format(lib_download, lib_path))

        model_download = model_download_tmpl.format(self.modelName, self.cpu)
        model_file = os.path.basename(model_download)
        model_was_present = os.path.isfile(os.path.join(files_path, model_file))
        model_path = self.downloadFile(model_download, model_file)
        model_sha256 = sha256_of(model_path)
        # Only a model this plugin had to download is enforced. One already in
        # files/ was put there by the installer (which checks it) or by hand.
        if not model_was_present and model_sha256 != MODEL_SHA256:
            os.remove(model_path)
            raise RuntimeError('model checksum mismatch: expected {}, got {}'.format(MODEL_SHA256, model_sha256))
        print('Using model {} (YOLO11n {}x{} static shape)'.format(model_path, IMG_SIZE[0], IMG_SIZE[1]))
        print('Model sha256: {}'.format(model_sha256))

        test_rknn = RKNNLite(verbose=rknn_verbose)
        ret = test_rknn.load_rknn(model_path)
        if ret != 0:
            raise RuntimeError('Failed to load model: {}'.format(ret))

        ret = init_runtime_quiet(test_rknn)
        if ret != 0:
            raise RuntimeError('Failed to init runtime: {}'.format(ret))
        test_rknn.release()

        def executor_initializer():
            thread_name = threading.current_thread().name
            rknn = RKNNLite(verbose=rknn_verbose)
            ret = rknn.load_rknn(model_path)
            if ret != 0:
                raise RuntimeError('Failed to load model: {}'.format(ret))

            ret = init_runtime_quiet(rknn)
            if ret != 0:
                raise RuntimeError('Failed to init runtime: {}'.format(ret))

            self.rknn_runtimes[thread_name] = rknn
            print('RKNNLite runtime initialized on thread {}'.format(thread_name))

        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix=type(self).__name__, initializer=executor_initializer)

        asyncio.create_task(self.discoverRecognitionModels())

    async def discoverRecognitionModels(self) -> None:
        devices = [
            {
                "nativeId": TEXT_RECOGNITION_NATIVE_ID,
                "name": "Rockchip NPU Text Recognition",
                "type": ScryptedDeviceType.API.value,
                "interfaces": [
                    ScryptedInterface.ObjectDetection.value,
                ],
            }
        ]
        await scrypted_sdk.deviceManager.onDevicesChanged({
            "devices": devices,
        })

    async def getDevice(self, nativeId: str) -> TextRecognition:
        try:
            if nativeId == TEXT_RECOGNITION_NATIVE_ID:
                self.text_recognition = self.text_recognition or TextRecognition(nativeId, self.cpu)
                return self.text_recognition
        except:
            traceback.print_exc()
            raise

    def get_input_details(self) -> Tuple[int, int, int]:
        return (IMG_SIZE[0], IMG_SIZE[1], 3)

    def get_input_size(self) -> Tuple[int, int]:
        return IMG_SIZE

    async def detect_once(self, input: Image, settings: Any, src_size, cvss) -> Coroutine[Any, Any, Any]:
        def inference(input_tensor):
            rknn = self.rknn_runtimes[threading.current_thread().name]
            outputs = rknn.inference(inputs=[input_tensor])
            return outputs

        async def predict(input_tensor):
            fut = asyncio.wrap_future(self.executor.submit(inference, input_tensor))
            outputs = await fut
            boxes, classes, scores = post_process(outputs)

            predictions: List[Prediction] = []
            for i in range(len(classes)):
                #print(CLASSES[classes[i]], scores[i])
                predictions.append(Prediction(
                    classes[i],
                    float(scores[i]),
                    Rectangle(float(boxes[i][0]), float(boxes[i][1]), float(boxes[i][2]), float(boxes[i][3]))
                ))

            return self.create_detection_result(predictions, src_size, cvss)
        input_tensor = np.expand_dims(np.asarray(input), axis=0)
        return await predict(input_tensor)
