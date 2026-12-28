#!/usr/bin/env sh
set -eu

CONTAINER="${SCRYPTED_CONTAINER:-scrypted}"
PLUGIN_DIR="${SCRYPTED_RKNN_PLUGIN_DIR:-/server/volume/plugins/@scrypted/rknn}"
MODEL_NAME="${SCRYPTED_RKNN_MODEL:-yolo11n_rk3588_optimized.rknn}"

DEFAULT_MODEL_NAME="yolo11n_rk3588_optimized.rknn"
DEFAULT_MODEL_SHA256="f0ef2a43d4e9bc3ac56b9b2da2d02b60a3826887d624b9924da31539b74feeae"

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
MODEL_SRC="$REPO_DIR/models/$MODEL_NAME"
REMOTE_TMP="/tmp/scrypted-rknn-yolo11-rk3588-install"
BACKUP_NAME="community-yolo11-install-$(date +%Y%m%dT%H%M%S%z)"

if ! command -v docker >/dev/null 2>&1; then
    echo "docker command not found" >&2
    exit 1
fi

if [ ! -f "$MODEL_SRC" ]; then
    echo "missing model: $MODEL_SRC" >&2
    exit 1
fi

# Verify the model checksum before touching the container. An explicit
# SCRYPTED_RKNN_MODEL_SHA256 always wins (set it empty to skip); otherwise the
# known checksum is enforced for the default model only.
if [ -n "${SCRYPTED_RKNN_MODEL_SHA256+x}" ]; then
    EXPECTED_SHA256="$SCRYPTED_RKNN_MODEL_SHA256"
elif [ "$MODEL_NAME" = "$DEFAULT_MODEL_NAME" ]; then
    EXPECTED_SHA256="$DEFAULT_MODEL_SHA256"
else
    EXPECTED_SHA256=""
fi

if [ -n "$EXPECTED_SHA256" ]; then
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL_SHA256=$(sha256sum "$MODEL_SRC" | awk '{print $1}')
        if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
            echo "model checksum mismatch: $MODEL_SRC" >&2
            echo "  expected: $EXPECTED_SHA256" >&2
            echo "  actual:   $ACTUAL_SHA256" >&2
            echo "set SCRYPTED_RKNN_MODEL_SHA256 to the correct checksum, or set it empty to skip" >&2
            exit 1
        fi
        echo "model checksum verified: $ACTUAL_SHA256"
    else
        echo "warning: sha256sum not found; skipping model checksum verification" >&2
    fi
fi

if ! docker exec "$CONTAINER" test -d "$PLUGIN_DIR/zip/unzipped"; then
    echo "plugin directory not found in container '$CONTAINER': $PLUGIN_DIR/zip/unzipped" >&2
    echo "install the @scrypted/rknn plugin from the Scrypted UI first," >&2
    echo "or set SCRYPTED_CONTAINER / SCRYPTED_RKNN_PLUGIN_DIR" >&2
    exit 1
fi

# This tree is @scrypted/rknn 0.2.0 plus the YOLO11n model. Scrypted keeps the
# installed version in its database, so the plugin has to be at 0.2.0 already
# (updated from the Scrypted UI); copying these files over an older plugin would
# leave the database saying 0.1.x and the daily auto-update would undo the patch.
if ! docker exec "$CONTAINER" grep -q get_available_models "$PLUGIN_DIR/zip/unzipped/rknn/plugin.py" 2>/dev/null; then
    echo "the installed @scrypted/rknn is older than 0.2.0 (rknn/plugin.py has no model selector)" >&2
    echo "update the plugin to 0.2.0 from the Scrypted UI first, then run this again" >&2
    exit 1
fi

docker exec "$CONTAINER" mkdir -p "$PLUGIN_DIR/backups/$BACKUP_NAME" "$PLUGIN_DIR/files"

docker exec "$CONTAINER" cp -a "$PLUGIN_DIR/zip/unzipped" "$PLUGIN_DIR/backups/$BACKUP_NAME/unzipped"
docker exec "$CONTAINER" sh -c "cp -a '$PLUGIN_DIR'/zip/*.zip '$PLUGIN_DIR/backups/$BACKUP_NAME/' 2>/dev/null || true"

tar -C "$REPO_DIR" -cf - \
    README.md \
    requirements.txt \
    main.py \
    common \
    det_utils \
    detect \
    predict \
    rec_utils \
    rknn \
    scrypted_sdk \
    | docker exec -i "$CONTAINER" sh -c "rm -rf '$REMOTE_TMP' && mkdir -p '$REMOTE_TMP' && tar -C '$REMOTE_TMP' -xf -"

docker exec "$CONTAINER" sh -c "cp -a '$REMOTE_TMP'/. '$PLUGIN_DIR/zip/unzipped/' && rm -rf '$REMOTE_TMP'"
docker cp "$MODEL_SRC" "$CONTAINER:$PLUGIN_DIR/files/$MODEL_NAME"

# Refresh the plugin zip so Scrypted cannot revert the patch by re-extracting
# the original archive. Prefer the zip binary, fall back to python3.
ZIP_FILE=$(docker exec "$CONTAINER" sh -c "find '$PLUGIN_DIR/zip' -maxdepth 1 -name '*.zip' | head -n 1")
if [ -z "$ZIP_FILE" ]; then
    echo "warning: no plugin zip found under $PLUGIN_DIR/zip; patched unzipped tree only" >&2
elif docker exec "$CONTAINER" sh -c "command -v zip >/dev/null 2>&1"; then
    docker exec "$CONTAINER" sh -c "cd '$PLUGIN_DIR/zip/unzipped' && zip -qr '$ZIP_FILE' ."
elif docker exec "$CONTAINER" sh -c "command -v python3 >/dev/null 2>&1"; then
    docker exec -i "$CONTAINER" python3 - "$ZIP_FILE" "$PLUGIN_DIR/zip/unzipped" <<'PYEOF'
import os
import sys
import zipfile

zip_path, root = sys.argv[1], sys.argv[2]
tmp_path = zip_path + '.tmp'
# rebuild the archive from the patched tree (a superset of the original zip)
with zipfile.ZipFile(tmp_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for base, _, files in os.walk(root):
        for name in files:
            full = os.path.join(base, name)
            zf.write(full, os.path.relpath(full, root))
os.replace(tmp_path, zip_path)
PYEOF
else
    echo "warning: neither zip nor python3 found in container; patched unzipped tree only" >&2
fi

echo "installed YOLO11n RKNN patch into $CONTAINER:$PLUGIN_DIR"
echo "backup: $PLUGIN_DIR/backups/$BACKUP_NAME"
echo "restart the Rockchip NPU Object Detection plugin ONCE from the Scrypted UI and wait about a minute:"
echo "the first restart reinstalls the Python dependencies (rknn_toolkit_lite2 2.3.2), do not press Update/Reinstall"
