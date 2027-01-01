# AutoTrack Point Cloud

**One-click camera tracking and wall detection for Blender. Free and open source.**

⬇️ [Download](https://github.com/piotrploszaj90-art/autotrack-pointcloud/releases/latest) · 📖 [Full guide](docs/guide.md) · 🇵🇱 [Po polsku](README.pl.md)

Open a video clip, press one button, and get a tracked camera, a point cloud, a depth mesh and
simple floor, ceiling and wall objects in your 3D scene.

## Features

- Automatic camera tracking with [COLMAP](https://colmap.github.io), or with Blender's own tracker if COLMAP is not installed
- Automatic removal of weak points to lower the solve error, plus optional camera smoothing
- AI depth mesh (the model is downloaded once; the calculation runs on your computer)
- Floor, ceiling and wall detection, with the scene levelled to the floor
- Export to FBX, Alembic, USD, PLY and OBJ

Your video is processed locally and is not uploaded anywhere.

## Install

1. Download the ZIP from [Releases](https://github.com/piotrploszaj90-art/autotrack-pointcloud/releases/latest). Do not unpack it.
2. In Blender: **Edit > Preferences > Add-ons > Install from Disk...** and pick the ZIP.
3. Recommended: install [COLMAP](https://colmap.github.io) and point the add-on to it: **Edit > Preferences > Add-ons > AutoTrack Point Cloud**, field **COLMAP**.
4. Open your clip in the Movie Clip Editor, press **N**, open the **AutoTrack** tab and click
   **Do Everything: Camera and Walls**.

**Step by step: [full guide](docs/guide.md) · [troubleshooting](docs/problems.md) · [changelog](CHANGELOG.md)**

Wall detection needs the depth model: click **Install Depth Model** once.
For that download, switch on **Edit > Preferences > System > Allow Online Access**.

## Good to know

- The interface is in English. It switches to Polish when Blender is set to Polish.
- Made for Blender 5.2 or newer. Tested on Linux with Blender 5.3; Windows and macOS have not been tested.
- Film in good light and walk sideways, do not only turn the phone. Show the floor.
- Wall detection is approximate and still being improved. Dark or blurry clips give weaker results.

## For developers

```bash
# build the ZIP
BLENDER=/path/to/blender ./zbuduj.sh

# unit tests (Python with numpy)
python3 -B -m unittest discover -s tests

# one Blender test
blender -b --factory-startup --python-exit-code 1 --python tests/blender_detect_walls.py
```

Code: `src/autotrack_pointcloud`, tests: `tests`, guides: `docs`.

## License

[GPL-3.0-or-later](LICENSE)
