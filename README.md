# Scrypted RKNN YOLO11 RK3588 Patch

Community patch for the official Scrypted Rockchip RKNN object detection plugin.

This repository is not a standalone Scrypted plugin package. It patches an existing
installed `@scrypted/rknn` plugin in place.

This version targets RK3588 only (the plugin refuses to start on other
Rockchip SoCs, since no model is published for them) and uses:

- `rknn_toolkit_lite2 2.3.2`
- `librknnrt.so 2.3.2`
- YOLO11n RKNN model
- static input shape `960x544`
- default `SCRYPTED_RKNN_MAX_WORKERS=4`
- filtered static-shape RKNN dynamic-range warnings during runtime init
- post-processing that thresholds the class scores before the DFL box decode,
  like the RKNN Model Zoo C++ demo does (~17 ms -> ~0.3-1.4 ms per frame on an
  RK3588, same detections)

## Status

Tested on:

- Scrypted `0.143.0` and `0.147.0`
- Rockchip RK3588
- Linux ARM64
- RKNN driver `0.9.8`
- RKNN model version `6`

Expected startup log:

```text
Using model .../yolo11n_rk3588_optimized.rknn (YOLO11n 960x544 static shape)
RKNN Runtime Information, librknnrt version: 2.3.2
RKNN Driver Information, version: 0.9.8
RKNN Model Information, version: 6, toolkit version: 2.3.2
model inference type: static_shape
```

## Model

Expected model filename:

```text
yolo11n_rk3588_optimized.rknn
```

The model is included under:

```text
models/yolo11n_rk3588_optimized.rknn
```

Reference model URL:

```text
https://github.com/tdalejandro/scrypted-rknn-yolo11-rk3588/raw/main/models/yolo11n_rk3588_optimized.rknn
```

Recommended checksum for the tested 960x544 model:

```text
sha256 f0ef2a43d4e9bc3ac56b9b2da2d02b60a3826887d624b9924da31539b74feeae
```

Do not publish private camera images, RTSP URLs, Scrypted backups, or credentials.

## Docker Patch Install

This installer does not register a new Scrypted plugin. It patches the existing
installed `@scrypted/rknn` plugin in place so Scrypted NVR can keep using the
normal `@scrypted/rknn` detector.

It will:

- verify the sha256 checksum of the bundled model before touching anything
- back up the current `@scrypted/rknn` plugin files
- replace the plugin Python files with this YOLO11n version
- copy `models/yolo11n_rk3588_optimized.rknn` into the plugin `files/` directory
- refresh the plugin zip so Scrypted cannot revert the patch by re-extracting
  the original archive (uses `zip` inside the container, with a `python3`
  fallback)

After installation, restart the existing **Rockchip NPU Object Detection** plugin
from the Scrypted UI.

Run from the repository root on the Docker host:

```sh
sh scripts/install-docker.sh
```

Defaults:

```text
SCRYPTED_CONTAINER=scrypted
SCRYPTED_RKNN_PLUGIN_DIR=/server/volume/plugins/@scrypted/rknn
SCRYPTED_RKNN_MODEL=yolo11n_rk3588_optimized.rknn
```

Set `SCRYPTED_RKNN_MODEL_SHA256` to pin a custom model checksum, or set it to
an empty string to skip verification.

The installer creates a backup under the plugin `backups/` directory before patching files.

## Restore / Rollback

To undo the patch and return to the stock `@scrypted/rknn` files, restore the
backup created during installation:

```sh
sh scripts/restore-docker.sh
```

Without arguments it restores the most recent `community-yolo11-install-*`
backup (pass a backup name to pick a specific one), restores the original
plugin zip, and removes the YOLO11n model file. Restart the **Rockchip NPU
Object Detection** plugin from the Scrypted UI afterwards.

## Tests

The post-processing is checked against the implementation it replaced
(`tests/reference_yolo.py`). It needs only numpy, no NPU:

```sh
python3 tests/test_post_process.py
```

The `tests/` directory is not copied into the plugin by the installer.

## Notes

This is not an official Scrypted plugin release. Treat it as a community patch
for testing on RK3588.

Review the licenses of Scrypted, Rockchip RKNN tooling, RKNN Model Zoo, and Ultralytics YOLO11 before publishing binaries or trained/exported model artifacts.
