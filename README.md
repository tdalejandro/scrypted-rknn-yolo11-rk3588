# Scrypted RKNN YOLO11 RK3588 Patch

Community patch for the official Scrypted Rockchip RKNN object detection plugin
(`@scrypted/rknn` **0.2.0**).

This repository is not a standalone Scrypted plugin package. It is the 0.2.0
plugin code plus a `yolo11n` model option, and it is applied on top of an
already installed `@scrypted/rknn` 0.2.0.

On RK3588, `yolo11n` appears in the plugin's **Model** setting and is the
default there. The models that 0.2.0 ships stay selectable, so they can be
compared on the same cameras:

| Model | Input | Classes |
|---|---|---|
| `yolo11n` (this patch, RK3588 only) | 960x544 | the 80 COCO classes |
| `scrypted_yolov9{t,s,m,c}_relu_test` (upstream) | 320x320 | `person`, `vehicle`, `animal` |
| `yolov6n` (upstream, used if the chosen model fails to load) | 640x640 | COCO, with VOC-style names |

Besides the model, the patch also gives you:

- `rknn_toolkit_lite2 2.3.2` and `librknnrt.so 2.3.2`
- default `SCRYPTED_RKNN_MAX_WORKERS=4`
- filtered static-shape RKNN dynamic-range warnings during runtime init
- a sha256-verified `librknnrt.so`, kept in the plugin volume so it is not
  downloaded again every time the container is recreated
- post-processing that thresholds the class scores before the DFL box decode,
  like the RKNN Model Zoo C++ demo does: same detections, and the plugin's CPU
  time per detection measured in production on an RK3588 went from ~9.4 ms to
  ~1-2 ms
- Scrypted's own COCO class names (`motorcycle`, not `motorbike`), so the NVR
  keeps motorcycle detections

Everything else is upstream's 0.2.0 code as published, except `rknn/plugin.py`
and `requirements.txt` (which asks for `rknn_toolkit_lite2` 2.3.2). The YOLO11n
post-processing lives in `rknn/optimized/yolo11.py`; upstream's
`rknn/optimized/yolo.py` is left as published and only serves `yolov6n`.

## Status

Tested on:

- Scrypted `0.150.0`, `@scrypted/rknn` `0.2.0`
- Rockchip RK3588, Linux ARM64
- RKNN driver `0.9.8`
- RKNN model version `6`

Expected startup log:

```text
RKNN max workers: 4
librknnrt.so 2.3.2: ok
Using model .../yolo11n_rk3588_optimized.rknn (YOLO11n 960x544 static shape)
Model sha256: f0ef2a43d4e9bc3ac56b9b2da2d02b60a3826887d624b9924da31539b74feeae
RKNN Runtime Information, librknnrt version: 2.3.2
RKNN Model Information, version: 6, toolkit version: 2.3.2
model inference type: static_shape
```

The **Active Model** setting of the plugin shows which model is running.

## Model

Expected model filename:

```text
yolo11n_rk3588_optimized.rknn
```

The model is included under:

```text
models/yolo11n_rk3588_optimized.rknn
```

The plugin downloads it from a URL pinned to a commit of this repository
(see `community_model_download_tmpl` in `rknn/plugin.py`) and checks its sha256
when it had to download it:

```text
sha256 f0ef2a43d4e9bc3ac56b9b2da2d02b60a3826887d624b9924da31539b74feeae
```

Do not publish private camera images, RTSP URLs, Scrypted backups, or credentials.

## Docker Install

Order matters, because Scrypted keeps the installed plugin version in its own
database and compares it against npm every day (the `Autoupdate Plugins`
automation):

1. **Update the plugin to 0.2.0 from the Scrypted UI first.** After that the
   stored version equals npm's, so the daily update says `up to date` and
   leaves the patch alone. The installer refuses to run on an older base.
2. On the Docker host, from the repository root:

   ```sh
   sh scripts/install-docker.sh
   ```

   It verifies the bundled model's sha256 before touching anything, backs up the
   current `@scrypted/rknn` plugin files, copies this tree over the installed one,
   copies the model into the plugin `files/` directory, and rebuilds the plugin
   zip so Scrypted cannot revert the patch by re-extracting the original archive
   (uses `zip` inside the container, with a `python3` fallback).
3. Restart the **Rockchip NPU Object Detection** plugin **once** from the
   Scrypted UI and wait about a minute. This first restart reinstalls the Python
   dependencies (`rknn_toolkit_lite2` 2.3.2 instead of the 2.0.0b0 that 0.2.0
   asks for, about 35 s here), and the log shows `plugin killed` and
   `unexpectedly exited` while it does. That is normal. Restarting again during
   that minute interrupts it.

Do not press **Update** or **Reinstall** for this plugin afterwards: it
re-extracts the stock zip from Scrypted's database and erases the patch. When
upstream publishes a version newer than 0.2.0 the daily update will do the same;
update to it, then run the installer again.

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

```sh
sh scripts/restore-docker.sh
```

Without arguments it restores the most recent `community-yolo11-install-*`
backup (pass a backup name to pick a specific one), restores the plugin zip saved
with it and removes the model file the installer added. It does not change the
version Scrypted has stored. Restart the
**Rockchip NPU Object Detection** plugin from the Scrypted UI afterwards.
Reinstalling the plugin from the Scrypted UI also brings back the stock 0.2.0.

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
logic and the model selection need only the standard library:

```sh
python3 tests/test_post_process.py
python3 tests/test_model_selection.py
python3 tests/test_verified_file.py
```

The `tests/` directory is not copied into the plugin by the installer.

## Notes

This is not an official Scrypted plugin release. Treat it as a community patch
for testing on RK3588.

Review the licenses of Scrypted, Rockchip RKNN tooling, RKNN Model Zoo, and Ultralytics YOLO11 before publishing binaries or trained/exported model artifacts.
