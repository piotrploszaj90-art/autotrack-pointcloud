# AutoTrack Point Cloud

**One-click camera tracking and wall detection for Blender. Free and open source.**

🇵🇱 [Opis po polsku](#po-polsku) · ⬇️ [Download / Pobierz](https://github.com/piotrploszaj90-art/autotrack-pointcloud/releases/latest)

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
   **Zrób wszystko: kamera i ściany** ("Do everything: camera and walls").

**Full step-by-step guide: [docs/guide.md](docs/guide.md)**

Wall detection needs the depth model: click **Zainstaluj model głębi** ("Install depth model") once.
For that download, switch on **Edit > Preferences > System > Allow Online Access**.

## Good to know

- The interface is in **Polish** for now. The [English guide](docs/guide.md) translates every button you need.
- Made for Blender 5.2 or newer. Tested on Linux with Blender 5.3; Windows and macOS have not been tested.
- Film in good light and walk sideways, do not only turn the phone. Show the floor.
- Wall detection is approximate and still being improved. Dark or blurry clips give weaker results.

---

## Po polsku

**Darmowy dodatek do Blendera: jednym kliknięciem śledzi ruch kamery z filmu i wykrywa ściany.**

1. Pobierz plik ZIP z [wydań](https://github.com/piotrploszaj90-art/autotrack-pointcloud/releases/latest). Nie rozpakowuj go.
2. W Blenderze wybierz **Edit > Preferences > Add-ons > Install from Disk...** i wskaż ten plik.
3. Najlepiej zainstaluj też [COLMAP](https://colmap.github.io) i wskaż go w polu **COLMAP** (**Edit > Preferences > Add-ons > AutoTrack Point Cloud**).
4. Otwórz film w edytorze klipów, naciśnij **N**, wejdź w zakładkę **AutoTrack** i kliknij
   **Zrób wszystko: kamera i ściany**.

Film jest liczony na Twoim komputerze i nigdzie nie jest wysyłany. Dodatek sprawdzono na Linuksie
z Blenderem 5.3. Na Windowsie i macOS nikt go jeszcze nie testował. Wykrywanie ścian jest przybliżone
i dalej poprawiane.

- **[Pełny poradnik: pobranie, instalacja, używanie](docs/poradnik.md)**
- [Szybki start](docs/szybki-start.md)
- [Instrukcja](docs/instrukcja.md)
- [Coś nie działa](docs/problemy.md)
- [Co nowego](docs/co-nowego.md)

---

## For developers / Dla programistów

```bash
# build the ZIP / zbuduj paczkę
BLENDER=/path/to/blender ./zbuduj.sh

# unit tests (Python with numpy) / testy jednostkowe
python3 -B -m unittest discover -s tests

# one Blender test / jeden test w Blenderze
blender -b --factory-startup --python-exit-code 1 --python tests/blender_detect_walls.py
```

Code: `src/autotrack_pointcloud`, tests: `tests`, guides: `docs`.

## License

[GPL-3.0-or-later](LICENSE)
