#!/usr/bin/env bash
set -euo pipefail

# Określenie katalogu projektu (skrypt działa z dowolnego miejsca)
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Read version from blender_manifest.toml
VERSION=$(grep '^version' "$PROJECT_DIR/src/autotrack_pointcloud/blender_manifest.toml" | sed 's/version = //' | tr -d '"')
BLENDER_PATH="${BLENDER:-$(command -v blender || true)}"
SOURCE_DIR="$PROJECT_DIR/src/autotrack_pointcloud"
DIST_DIR="$PROJECT_DIR/dist"

# Check if Blender exists
if [ ! -x "$BLENDER_PATH" ]; then
    echo "Nie znaleziono Blendera. Podaj ścieżkę: BLENDER=/sciezka/do/blender ./zbuduj.sh" >&2
    exit 1
fi

# Create dist directory if it doesn't exist
mkdir -p "$DIST_DIR"

# Build the addon using Blender
echo "Budowanie dodatku..."
"$BLENDER_PATH" -c extension build --source-dir "$SOURCE_DIR" --output-dir "$DIST_DIR"

# Validate the built file
echo "Weryfikacja dodatku..."
"$BLENDER_PATH" -c extension validate "$DIST_DIR/autotrack_pointcloud-${VERSION}.zip"

# Find the zip file
ZIP_FILE="$DIST_DIR/autotrack_pointcloud-${VERSION}.zip"

if [ ! -f "$ZIP_FILE" ]; then
    echo "Nie znaleziono pliku zip: $ZIP_FILE" >&2
    exit 1
fi

# Verify zip does not contain __pycache__
if zipinfo -1 "$ZIP_FILE" | grep -q '__pycache__'; then
    echo "Plik zip zawiera __pycache__ - odrzucam" >&2
    exit 1
fi

# Provide path and size
FILE_SIZE=$(stat -c '%s' "$ZIP_FILE")
echo "Plik zip: $ZIP_FILE"
echo "Rozmiar: $FILE_SIZE bajtów"