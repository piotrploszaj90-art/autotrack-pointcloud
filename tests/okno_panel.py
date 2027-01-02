"""Próba dodatku w prawdziwym oknie Blendera, ale ukrytym (cage bez ekranu).

Uruchomienie (zwykły Python; nic nie pojawia się na ekranie):
  BLENDER=/ścieżka/blender AUTOTRACK_COLMAP=/folder/colmap AUTOTRACK_DEPTH=/folder/depth \\
      python3 tests/okno_panel.py FOLDER_NA_ZRZUTY

Film jest wymyślony (pokój z plamami, liczony tutaj), profil Blendera osobny i tymczasowy.
Kliknięcia i Esc idą przez window.event_simulate, czyli tą samą drogą co od człowieka.
Kod wyjścia 0: wszystko dobrze, 1: coś nie działa, 2: okno nie wystartowało.
"""

import faulthandler
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 480  # s, cała próba (sama głębia bez karty graficznej trwa ponad minutę)
ESC_LIMIT = 4.0  # s, tyle najwyżej może trwać anulowanie
LONG_FILTER = 12.0  # s, tyle trwa filtr słabych klatek na długim filmie


def launcher():
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="autotrack-okno-")
    try:
        for name in ("run", "config", "scripts/addons", "data", "cache", "robocze", "home"):
            os.makedirs(os.path.join(tmp, name), mode=0o700)
        os.symlink(ROOT / "src" / "autotrack_pointcloud", os.path.join(tmp, "scripts/addons/autotrack_pointcloud"))
        env = {k: v for k, v in os.environ.items()
               if k not in {"DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS"}}
        env.update(WLR_BACKENDS="headless", WLR_LIBINPUT_NO_DEVICES="1",
                   XDG_RUNTIME_DIR=os.path.join(tmp, "run"), XDG_CACHE_HOME=os.path.join(tmp, "cache"),
                   HOME=os.path.join(tmp, "home"), PYTHONDONTWRITEBYTECODE="1",
                   BLENDER_USER_CONFIG=os.path.join(tmp, "config"),
                   BLENDER_USER_SCRIPTS=os.path.join(tmp, "scripts"),
                   BLENDER_USER_DATAFILES=os.path.join(tmp, "data"),
                   AUTOTRACK_OKNO_TMP=tmp, AUTOTRACK_OKNO_OUT=out)
        log_path = os.path.join(tmp, "blender.log")
        with open(log_path, "wb") as log:
            try:
                subprocess.run(["cage", "--", env.get("BLENDER", "blender"), "--factory-startup",
                                "--enable-event-simulate", "--python", os.path.abspath(__file__)],
                               env=env, cwd=tmp, stdout=log, stderr=subprocess.STDOUT, timeout=LIMIT)
            except subprocess.TimeoutExpired:
                print("PRZERWANO po %d s" % LIMIT)
        text = Path(log_path).read_text(errors="replace")
        lines = [ln for ln in text.splitlines() if "[INFO] [" not in ln]
        print("\n".join(lines[-int(env.get("OKNO_LINIE", "120")):]))
        try:
            result = json.loads(Path(tmp, "wynik.json").read_text())
        except OSError:
            print("OKNO: próba nie doszła do końca")
            return 2
        bad = [ln for ln in lines if "rna_uiItem" in ln or "Traceback" in ln]
        for name, ok, note in result + [["brak błędów rysowania w dzienniku", not bad, " / ".join(bad[:3])]]:
            print("%-5s %s%s" % ("OK" if ok else "BŁĄD", name, " (%s)" % note if note else ""))
        return 0 if not bad and all(ok for _n, ok, _t in result) else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if "AUTOTRACK_OKNO_TMP" not in os.environ:
    sys.exit(launcher())


# ---------------------------------------------------------------------------
# Od tego miejsca: wewnątrz Blendera
# ---------------------------------------------------------------------------

import addon_utils  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402

TMP = os.environ["AUTOTRACK_OKNO_TMP"]
OUT = os.environ["AUTOTRACK_OKNO_OUT"]
WORK = os.path.join(TMP, "robocze")
MODULE = "autotrack_pointcloud"

sys.stdout.reconfigure(line_buffering=True)  # dziennik dodatku na bieżąco, także gdy próba zostanie przerwana

results = []
draws = {"n": 0, "errors": [], "advanced": 0}
pipes = []


def check(name, ok, note=""):
    results.append([name, bool(ok), str(note)])
    print("OKNO", "OK" if ok else "BŁĄD", name, note, flush=True)


def make_movie(path, frames=40, w=640, h=360):
    """Kamera idzie w bok przez pokój 4 x 5 x 2,5 m o plamistych ścianach."""
    rng = np.random.default_rng(7)
    textures = []
    for _ in range(6):
        tex = np.zeros((1024, 1024, 3))
        for cells, weight in ((8, 0.35), (32, 0.45), (64, 0.2)):
            tex += weight * np.kron(rng.random((cells, cells, 3)), np.ones((1024 // cells, 1024 // cells, 1)))
        textures.append(tex)
    size = np.array([4.0, 5.0, 2.5])
    xs, ys = np.meshgrid(np.arange(w) + 0.5 - w / 2, h / 2 - np.arange(h) - 0.5)
    focal = 0.8 * w
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h),
                           "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", path],
                          stdin=subprocess.PIPE)
    for i in range(frames):
        a = i / (frames - 1)
        pos = np.array([0.8 + 2.2 * a, 0.7 + 0.5 * a, 1.2 + 0.2 * np.sin(3 * a)])
        yaw, pitch = 0.25 - 0.5 * a, -0.12
        forward = np.array([np.sin(-yaw) * -1, np.cos(yaw), 0.0]) * np.cos(pitch) + np.array([0, 0, np.sin(pitch)])
        right = np.cross(forward, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rays = forward * focal + xs[..., None] * right + ys[..., None] * up
        with np.errstate(divide="ignore"):
            far = np.where(rays > 0, (size - pos) / rays, -pos / rays)
        axis = np.argmin(far, axis=2)
        hit = pos + rays * np.take_along_axis(far, axis[..., None], 2)
        img = np.zeros((h, w, 3))
        for ax in range(3):
            u, v = [k for k in range(3) if k != ax]
            for side in (0, 1):
                m = (axis == ax) & ((rays[..., ax] > 0) == bool(side))
                uv = np.clip(hit[m][:, (u, v)] / 5.0 * 1023, 0, 1023).astype(int)
                img[m] = textures[2 * ax + side][uv[:, 0], uv[:, 1]]
        ff.stdin.write((255 * np.clip(img, 0, 1)).astype(np.uint8).tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg nie zrobił filmu")


def window():
    return bpy.context.window_manager.windows[0]


def region(area, kind):
    return next(r for r in area.regions if r.type == kind)


def click(x, y):
    win = window()
    win.event_simulate(type='MOUSEMOVE', value='NOTHING', x=int(x), y=int(y))
    win.event_simulate(type='LEFTMOUSE', value='PRESS', x=int(x), y=int(y))
    win.event_simulate(type='LEFTMOUSE', value='RELEASE', x=int(x), y=int(y))


def press_esc():
    win = window()
    x, y = win.width // 3, win.height // 2
    win.event_simulate(type='ESC', value='PRESS', x=x, y=y)
    win.event_simulate(type='ESC', value='RELEASE', x=x, y=y)


def shot(name):
    with bpy.context.temp_override(window=window()):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, name + ".png"), check_existing=False)


def our_colmaps():
    """Żywe procesy COLMAP-a tej próby (inne boty mogą mieć własne)."""
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            args = Path("/proc", pid, "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(os.path.basename(a) == b"colmap" for a in args[:6]) and TMP.encode() in b" ".join(args):
            found.append(int(pid))
    return found


class OpenPanels:
    """Układ, w którym wszystkie zwijane części są otwarte, żeby narysować każdą z nich."""

    def __init__(self, layout):
        object.__setattr__(self, "_layout", layout)

    def __getattr__(self, name):
        return getattr(self._layout, name)

    def __setattr__(self, name, value):
        setattr(self._layout, name, value)

    def panel(self, idname, default_closed=False):
        header, body = self._layout.panel(idname + "_okno", default_closed=False)
        return header, OpenPanels(body) if body else None


def watch_draws(ui, preferences):
    def wrap(cls):
        original = cls.draw

        def draw(self, context):
            draws["n"] += 1
            try:
                original(self, context)
            except Exception:
                draws["errors"].append(traceback.format_exc(limit=-2))
                raise
        cls.draw = draw
    for cls in ui.CLASSES + (preferences,):
        wrap(cls)
    tracking = ui._draw_tracking

    def draw_tracking(*args):
        draws["advanced"] += 1
        tracking(*args)
    ui._draw_tracking = draw_tracking


def panel_ok(name, before):
    new = draws["errors"][before[1]:]
    check("panel: " + name, draws["n"] > before[0] and not new, new[0] if new else "")


def scenario():
    prefs_view = bpy.context.preferences.view
    prefs_view.show_splash = False
    addon_utils.enable(MODULE, default_set=True)
    at = sys.modules[MODULE]
    engine, ui, run = at.colmap_engine, at.ui, at.utils.RunState
    prefs = bpy.context.preferences.addons[MODULE].preferences
    prefs.workspace_dir = WORK
    prefs.colmap_path = os.environ.get("AUTOTRACK_COLMAP", "")
    prefs.depth_dir = os.environ.get("AUTOTRACK_DEPTH", "")
    watch_draws(ui, at.properties.AutoTrackPreferences)
    init = engine.ColmapPipeline.__init__

    def remember(self, *args, **kwargs):
        init(self, *args, **kwargs)
        pipes.append(self)
    engine.ColmapPipeline.__init__ = remember
    yield 1.0

    scene = bpy.context.scene
    s = scene.autotrack_pc
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    check("COLMAP i model głębi są dostępne", engine.find_colmap() and at.depth.ready(s))
    area = next(a for a in window().screen.areas if a.type == 'VIEW_3D')

    def show_tab():
        area.spaces.active.show_region_ui = True
        yield 0.5
        region(area, 'UI').active_panel_category = "AutoTrack"
        area.tag_redraw()
        yield 0.7

    def picture(name, label):
        before = (draws["n"], len(draws["errors"]))
        area.tag_redraw()
        yield 0.5
        shot(name)
        panel_ok(label, before)

    def scroll(op):
        with bpy.context.temp_override(window=window(), area=area, region=region(area, 'UI')):
            for _ in range(14):
                op()

    # 1. Panel bez filmu i z filmem
    yield from show_tab()
    yield from picture("01_widok3d_bez_filmu", "widok 3D bez filmu")
    area.ui_type = 'CLIP_EDITOR'
    yield 0.5
    yield from show_tab()
    yield from picture("02_film_bez_filmu", "edytor filmu bez filmu")
    movie = os.path.join(TMP, "wymyslony_pokoj.mp4")
    make_movie(movie)
    clip = bpy.data.movieclips.load(movie)
    area.spaces.active.clip = clip
    s.clip = clip
    yield 0.5
    yield from picture("03_film_wczytany", "edytor filmu z filmem")

    # Zaawansowane: klikam od dołu w górę, pierwsza rzecz w panelu to jego nagłówek
    ui_region = region(area, 'UI')
    y = ui_region.y + 6
    while not draws["advanced"] and y < ui_region.y + ui_region.height - 120:
        click(ui_region.x + ui_region.width * 0.35, y)
        y += 10
        yield 0.06
    yield 0.3
    check("kliknięcie rozwija Zaawansowane", draws["advanced"])
    yield from picture("04_zaawansowane", "Zaawansowane rozwinięte")
    original_advanced = ui._draw_advanced

    def everything_open(label, prefix):
        ui._draw_advanced = lambda layout, *args: original_advanced(OpenPanels(layout), *args)
        yield from picture(prefix + "a", label + ", wszystkie części otwarte")
        for letter in "bcd":
            scroll(bpy.ops.view2d.scroll_down)
            yield 0.3
            yield from picture(prefix + letter, label + ", niżej")
        for _ in range(6):
            scroll(bpy.ops.view2d.scroll_up)
        ui._draw_advanced = original_advanced
        yield 0.3
    yield from everything_open("Advanced", "05_zaawansowane_")

    def start(label):
        r = region(area, 'UI')
        for down in (96, 88, 104, 76, 56):  # przycisk jest pod nagłówkiem i wierszem z następnym krokiem
            click(r.x + r.width * 0.4, r.y + r.height - down)
            yield 0.4
            if run.running:
                break
        check(label, run.running)
        if not run.running:
            with bpy.context.temp_override(window=window(), area=area, region=region(area, 'WINDOW')):
                bpy.ops.autotrack.track_solve('INVOKE_DEFAULT', mode='ALL')
            yield 0.3

    def cancel(where):
        t0 = time.time()
        press_esc()
        yield 0.05
        while run.running and time.time() - t0 < 30:
            yield 0.05
        took = time.time() - t0
        check("Esc %s kończy szybko" % where, not run.running and took < ESC_LIMIT, "%.1f s" % took)
        yield 0.5
        check("Esc %s: brak procesów colmap" % where, not our_colmaps(), our_colmaps() or "")
        left = [str(p.relative_to(WORK)) for p in Path(WORK).rglob("*")]
        check("Esc %s: pusty folder roboczy" % where, not left, ", ".join(left[:4]))
        check("Esc %s: brak wyniku" % where, not s.result_valid)

    # 3a. Esc w trakcie COLMAP-a
    yield from start("przycisk Zrób wszystko startuje")
    t0 = time.time()
    while run.running and not our_colmaps() and time.time() - t0 < 40:
        yield 0.05
    check("COLMAP pracuje w tle", our_colmaps(), run.message)
    yield 0.3
    yield from picture("06_liczenie", "w trakcie liczenia")
    yield from cancel("w COLMAP-ie")
    yield from picture("07_po_esc", "po Esc")

    # 3b. Esc w trakcie filtra słabych klatek. Krótki film liczy się w ułamku sekundy, więc
    # filtr jest powtarzany tyle, ile trwa na długim filmie, a próg błędu wymusza jego użycie.
    filtering = {"on": False}
    original_filter = engine.observation_filter.filter_text_model
    targets = engine.TARGET_ERROR_SMOOTH, engine.TARGET_ERROR_NO_SMOOTH

    def long_filter(*args, **kwargs):
        filtering["on"] = True
        end = time.time() + LONG_FILTER
        while True:
            stats = original_filter(*args, **kwargs)
            if time.time() > end:
                return stats
    engine.observation_filter.filter_text_model = long_filter
    engine.TARGET_ERROR_SMOOTH = engine.TARGET_ERROR_NO_SMOOTH = 0.0
    yield from start("ponowny start po Esc w COLMAP-ie")
    while run.running and not filtering["on"]:
        yield 0.05
    check("filtr słabych klatek pracuje", filtering["on"] and run.running, run.message or s.result_message)
    yield 0.5
    yield from cancel("w filtrze")
    engine.observation_filter.filter_text_model = original_filter
    engine.TARGET_ERROR_SMOOTH, engine.TARGET_ERROR_NO_SMOOTH = targets

    # 2 i 4. Ponowny start, całość do końca, pasek postępu
    yield from picture("07_po_esc_w_filtrze", "po Esc w filtrze")
    yield from start("ponowny start po Esc w filtrze")
    progress, t0, pictured = [], time.time(), False
    while run.running:
        progress.append(run.progress)
        if run.progress > 0.5 and not pictured:
            pictured = True
            yield from picture("08_pasek_postepu", "pasek postępu")
        yield 0.1
    print("OKNO czas liczenia %.0f s, błąd %.2f px, %s" % (time.time() - t0, s.result_error, s.result_message))
    steps = sorted({round(p, 2) for p in progress})
    check("pasek postępu rośnie", len(steps) >= 8 and steps[-1] > 0.9, "%d kroków, do %.2f" % (len(steps), steps[-1]))
    walls = [o.name for o in scene.objects if o.get("autotrack_surface") == o.name]
    check("kamera policzona", s.result_valid and s.camera_object, s.result_message)
    check("siatka głębi i ściany powstały", s.depth_object and walls, ", ".join(walls) or s.depth_message)
    left = [str(p.relative_to(WORK)) for p in Path(WORK).rglob("*")]
    check("po liczeniu pusty folder roboczy", not left, ", ".join(left[:4]))

    # 1. Panel po liczeniu i ustawienia dodatku
    yield from picture("09_film_po_liczeniu", "edytor filmu po liczeniu")
    area.ui_type = 'VIEW_3D'
    yield 0.5
    yield from show_tab()
    with bpy.context.temp_override(window=window(), area=area, region=region(area, 'WINDOW')):
        bpy.ops.autotrack.frame_cloud()
    yield 0.5
    yield from picture("10_widok3d_po_liczeniu", "widok 3D po liczeniu")
    yield from everything_open("widok 3D", "11_widok3d_")
    check("chmura w widoku bez błędu", not at.overlay._state["error"], at.overlay._state["error"] or "")
    area.ui_type = 'PREFERENCES'
    bpy.context.preferences.active_section = 'ADDONS'
    bpy.context.window_manager.addon_search = "AutoTrack"
    bpy.ops.preferences.addon_expand(module=MODULE)
    yield 0.7
    yield from picture("12_ustawienia_dodatku", "ustawienia dodatku")


steps = scenario()
alive = {"tick": time.time(), "ticks": 0, "where": None, "since": time.time()}


def run_is_idle():
    return not pipes or not sys.modules[MODULE].utils.RunState.running


def watchdog():
    """Gdy przez 20 s nic się nie zmienia, wypisuje, gdzie stoi Blender i co robią jego procesy."""
    dumped = 0
    while dumped < 2:
        time.sleep(2)
        now = time.time()
        pipe = pipes[-1] if pipes else None
        where = (len(results), pipe.progress if pipe else 0)
        if where != alive["where"]:
            alive.update(where=where, since=now)
        if now - alive["since"] < 20 or run_is_idle():
            continue
        dumped += 1
        alive["since"] = now
        print("OKNO BEZRUCH: tik %.1f s temu (razem %d), %s, postęp %s" % (
            now - alive["tick"], alive["ticks"], pipe and pipe.message, where), flush=True)
        faulthandler.dump_traceback(all_threads=True)
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                args = Path("/proc", pid, "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                if TMP in args:
                    stat = Path("/proc", pid, "stat").read_text().rsplit(")", 1)[1].split()
                    print("  proces", pid, "stan", stat[0], "czas", stat[11], stat[12],
                          Path("/proc", pid, "wchan").read_text(), args[:160], flush=True)
            except OSError:
                pass
        for log in Path(WORK).rglob("*.log"):
            print("  ", log.name, log.read_text(errors="replace")[-600:], flush=True)


def tick():
    alive.update(tick=time.time(), ticks=alive["ticks"] + 1)
    faulthandler.dump_traceback_later(25, exit=True)  # działa też, gdy Python stoi w kodzie Blendera
    try:
        return next(steps)
    except StopIteration:
        pass
    except Exception:
        check("próba przeszła do końca", False, traceback.format_exc())
    faulthandler.cancel_dump_traceback_later()
    Path(TMP, "wynik.json").write_text(json.dumps(results))
    bpy.ops.wm.quit_blender()
    return None


threading.Thread(target=watchdog, daemon=True).start()
bpy.app.timers.register(tick, first_interval=1.0)
