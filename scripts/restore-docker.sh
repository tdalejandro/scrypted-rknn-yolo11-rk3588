#!/usr/bin/env sh
set -eu

# Restores an @scrypted/rknn backup created by install-docker.sh.
# Usage: sh scripts/restore-docker.sh [backup-name]
# Without an argument, the most recent community-yolo11-install-* backup is used.

CONTAINER="${SCRYPTED_CONTAINER:-scrypted}"
PLUGIN_DIR="${SCRYPTED_RKNN_PLUGIN_DIR:-/server/volume/plugins/@scrypted/rknn}"
MODEL_NAME="${SCRYPTED_RKNN_MODEL:-yolo11n_rk3588_optimized.rknn}"
BACKUP_NAME="${1:-}"

if ! command -v docker >/dev/null 2>&1; then
    echo "docker command not found" >&2
    exit 1
fi

if ! docker exec "$CONTAINER" test -d "$PLUGIN_DIR/backups"; then
    echo "no backups directory in container '$CONTAINER': $PLUGIN_DIR/backups" >&2
    exit 1
fi

if [ -z "$BACKUP_NAME" ]; then
    BACKUP_NAME=$(docker exec "$CONTAINER" sh -c "ls -1 '$PLUGIN_DIR/backups' 2>/dev/null | grep '^community-yolo11-install-' | sort | tail -n 1 || true")
fi

if [ -z "$BACKUP_NAME" ]; then
    echo "no community-yolo11-install-* backup found under $PLUGIN_DIR/backups" >&2
    echo "pass a backup name explicitly: sh scripts/restore-docker.sh <backup-name>" >&2
    exit 1
fi

BACKUP_DIR="$PLUGIN_DIR/backups/$BACKUP_NAME"

if ! docker exec "$CONTAINER" test -d "$BACKUP_DIR/unzipped"; then
    echo "backup not found or incomplete: $BACKUP_DIR/unzipped" >&2
    exit 1
fi

echo "restoring backup: $BACKUP_NAME"

# restore the extracted plugin tree
docker exec "$CONTAINER" sh -c "rm -rf '$PLUGIN_DIR/zip/unzipped' && cp -a '$BACKUP_DIR/unzipped' '$PLUGIN_DIR/zip/unzipped'"

# restore the plugin zip(s) only when the backup actually contains them,
# so a broken backup cannot leave the plugin without any archive
if docker exec "$CONTAINER" sh -c "ls '$BACKUP_DIR'/*.zip >/dev/null 2>&1"; then
    docker exec "$CONTAINER" sh -c "rm -f '$PLUGIN_DIR'/zip/*.zip && cp -a '$BACKUP_DIR'/*.zip '$PLUGIN_DIR/zip/'"
else
    echo "warning: backup contains no plugin zip; only the unzipped tree was restored" >&2
fi

# drop the model file the patch installer added
docker exec "$CONTAINER" rm -f "$PLUGIN_DIR/files/$MODEL_NAME"

echo "restored $CONTAINER:$PLUGIN_DIR from $BACKUP_NAME"
echo "restart the Rockchip NPU Object Detection plugin from Scrypted UI"
