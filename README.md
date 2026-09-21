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
- a sha256-verified `librknnrt.so`, kept in the plugin volume so it is not
  downloaded again every time the container is recreated
- post-processing that thresholds the class scores before the DFL box decode,
  like the RKNN Model Zoo C++ demo does: same detections, and the plugin's CPU
  time per detection measured in production on an RK3588 went from ~9.4 ms to
  ~1-2 ms

## Status

Tested on:

- Scrypted `0.143.0` and `0.147.0`
- Rockchip RK3588
- Linux ARM64
- RKNN driver `0.9.8`
- RKNN model version `6`

Expected startup log:

```text
librknnrt.so 2.3.2: ok
Using model .../yolo11n_rk3588_optimized.rknn (YOLO11n 960x544 static shape)
Model sha256: f0ef2a43d4e9bc3ac56b9b2da2d02b60a3826887d624b9924da31539b74feeae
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

## Runtime library

In Docker and LXC installs the plugin manages `/usr/lib/librknnrt.so` itself.
That path is lost whenever the container is recreated (for example on every
Scrypted image update), so a copy is kept in the plugin volume as
`files/librknnrt-2.3.2.so` and both copies are checked against a pinned sha256
on every start. The startup log says what happened:

- `ok`: both copies were already valid
- `cached`: `/usr/lib` was valid and the volume copy was created from it
- `restored`: `/usr/lib` was missing or did not match, and was rebuilt from the
  volume copy, without touching the network
- `downloaded`: neither copy was valid, so it was downloaded and verified

A `librknnrt.so` that does not match the pinned checksum (a truncated download,
or a different version) is replaced. Outside Docker and LXC the library is left
alone, as before.

The model is only checked against its sha256 when the plugin had to download it.
A model already present in `files/` is used as is, and its sha256 is logged.

## Tests

The post-processing is checked against the implementation it replaced
(`tests/reference_yolo.py`); it needs only numpy, no NPU. The runtime library
logic needs only the standard library:

```sh
python3 tests/test_post_process.py
python3 tests/test_verified_file.py
```

The `tests/` directory is not copied into the plugin by the installer.

## Notes

This is not an official Scrypted plugin release. Treat it as a community patch
for testing on RK3588.

Review the licenses of Scrypted, Rockchip RKNN tooling, RKNN Model Zoo, and Ultralytics YOLO11 before publishing binaries or trained/exported model artifacts.
