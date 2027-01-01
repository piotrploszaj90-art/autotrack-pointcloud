# SPDX-License-Identifier: GPL-3.0-or-later
"""Add-on settings stored on the scene."""

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import utils

PRESETS = {
    'FAST': {
        "target_features": 150,
        "motion_model": 'Loc',
        "pattern_size": 21,
        "use_normalization": False,
        "track_backwards": False,
        "max_refine_iterations": 3,
    },
    'BALANCED': {
        "target_features": 300,
        "motion_model": 'Affine',
        "pattern_size": 21,
        "use_normalization": False,
        "track_backwards": True,
        "max_refine_iterations": 6,
    },
    # Location-only tracking with a larger pattern. On real handheld phone footage it
    # gave a lower solve error than Balanced (1.05 vs 1.62 px), on clean synthetic
    # footage it is less accurate, so it is a separate choice and not the default.
    'HANDHELD': {
        "target_features": 300,
        "motion_model": 'Loc',
        "pattern_size": 31,
        "use_normalization": False,
        "track_backwards": True,
        "max_refine_iterations": 6,
    },
    'PRECISE': {
        "target_features": 600,
        "motion_model": 'Affine',
        "pattern_size": 21,
        "use_normalization": True,
        "track_backwards": True,
        "max_refine_iterations": 10,
    },
}


def _apply_preset(self, _context):
    for name, value in PRESETS.get(self.preset, {}).items():
        setattr(self, name, value)


def _redraw(_self, _context):
    utils.redraw_all(('VIEW_3D',))


def _invalidate(_self, _context):
    from . import overlay
    overlay.invalidate()
    utils.redraw_all(('VIEW_3D',))


def _get_depth_show(self):
    ob = self.depth_object
    try:
        return ob is not None and not ob.hide_viewport
    except ReferenceError:
        return False


def _set_depth_show(self, value):
    ob = self.depth_object
    try:
        if ob is not None:
            ob.hide_viewport = not value
            ob.hide_render = not value
    except ReferenceError:
        pass


def _get_depth_catcher(self):
    ob = self.depth_object
    try:
        return ob is not None and ob.is_shadow_catcher
    except ReferenceError:
        return False


def _set_depth_catcher(self, value):
    ob = self.depth_object
    try:
        if ob is not None:
            ob.is_shadow_catcher = value
    except ReferenceError:
        pass


class AutoTrackSettings(bpy.types.PropertyGroup):
    # -- what to work on ------------------------------------------------
    clip: PointerProperty(
        name="Film", type=bpy.types.MovieClip,
        description="Materiał filmowy do śledzenia, gdy w edytorze klipów wideo nie jest otwarty żaden klip")

    # -- engine -----------------------------------------------------------
    engine: EnumProperty(
        name="Silnik",
        description="Program śledzący materiał i obliczający kamerę",
        items=[
            ('AUTO', "Auto", "COLMAP, gdy jest zainstalowany (w preferencjach dodatku), w przeciwnym razie wbudowany moduł śledzenia"),
            ('BLENDER', "Wbudowany", "Wbudowany moduł śledzenia i solver kamery w Blenderze"),
            ('COLMAP', "COLMAP", "Cechy SIFT i dopasowanie wiązek COLMAP: mniejszy błąd i znacznie więcej "
             "punktów na prawdziwym nagraniu. Wymaga zainstalowanego programu COLMAP"),
        ],
        default='AUTO')
    colmap_max_error: FloatProperty(
        name="Maks. błąd", description="Obserwacje z większym błędem reprojekcji (w pikselach) są usuwane "
        "przed ostatecznym dopasowaniem wiązek w COLMAP",
        default=1.0, min=0.3, max=10.0, precision=2)
    colmap_overlap: IntProperty(
        name="Nakładanie", description="Każda klatka jest dopasowywana do tej liczby kolejnych klatek. "
        "W przypadku długich ujęć kluczowe klatki są oddalone co najwyżej o tę liczbę klatek",
        default=15, min=3, max=100)
    colmap_mapper: EnumProperty(
        name="Rekonstrukcja", description="Sposób budowania ścieżki kamery przez COLMAP z dopasowanych klatek",
        items=[
            ('AUTO', "Auto", "Rekonstrukcja przyrostowa; gdy pomija klatki, przejmuje ją globalny mapper"),
            ('INCREMENTAL', "Przyrostowa", "Tylko przyrostowy mapper COLMAP: klatka po klatce (przy długich ujęciach: "
             "najpierw klatki kluczowe, potem klatki pomiędzy), jak w wersji 1.3"),
            ('GLOBAL', "Globalna", "Globalny mapper COLMAP (GLOMAP) najpierw: wszystkie klatki naraz. Przyrostowy "
             "mapper przejmuje zadanie, gdy pomija klatki"),
        ],
        default='AUTO')
    colmap_features: EnumProperty(
        name="Cechy", description="Cechy obrazu znajdowane i dopasowywane pomiędzy klatkami przez COLMAP",
        items=[
            ('SIFT', "SIFT", "Klasyczne cechy SIFT: szybkie na każdym komputerze, najlepiej przetestowany wybór"),
            ('ALIKED', "ALIKED", "Uczenie maszynowe cech ALIKED (sieć neuronowa): alternatywa, gdy SIFT gubi "
             "ujęcie. Około 3 razy wolniejsze niż SIFT na procesorze; szybkie na karcie NVIDIA. Jednorazowo pobiera 3 MB"),
        ],
        default='SIFT')
    colmap_dense_features: BoolProperty(
        name="Więcej cech", description="Znajdź około dwa razy więcej punktów SIFT na klatkę i dopasowuj je w oparciu "
        "o geometrię: klatki rozmyte przez szybkie ruchy zachowują więcej punktów, dzięki czemu kamera trzyma się stabilniej (w "
        "przypadku ujęcia z ręki smartfonem największe ześlizgi spadły o około jedną czwartą). Obliczenia trwają około dwa razy dłużej",
        default=False)
    colmap_lightglue: BoolProperty(
        name="LightGlue", description="Dopasowuj cechy ALIKED za pomocą sieci LightGlue zamiast "
        "najbliższych sąsiadów: około 50% więcej dopasowań, ale około 30 razy wolniej (0,4 s na parę klatek na karcie RTX "
        "3060). Tylko na karcie NVIDIA. Jednorazowo pobiera 46 MB",
        default=False)
    colmap_keep_files: BoolProperty(
        name="Zachowaj pliki", description="Zachowaj zapisane klatki i projekt COLMAP po pomyślnym "
        "ukończeniu obliczeń (w przeciwnym razie są usuwane)",
        default=False)
    colmap_smooth_path: BoolProperty(
        default=True,
        name="Wygładź ruch",
        description="Usuwa drgania i skoki kamery. Wyłącz, jeśli kamera przestaje dokładnie pasować do obrazu")

    # -- quality ----------------------------------------------------------
    preset: EnumProperty(
        name="Jakość",
        description="Punkt wyjścia dla ustawień śledzenia",
        items=[
            ('FAST', "Szybka", "Mniej cech i prosty model ruchu: szybki podgląd obliczeń"),
            ('BALANCED', "Zbalansowana", "Dobra dokładność dla większości ujęć z ręki, wózków i dronów"),
            ('PRECISE', "Dokładna", "Dużo cech, kompensacja oświetlenia i więcej przejść udoskonalania"),
            ('HANDHELD', "Z ręki", "Nagrania z ręki smartfonem z rozmyciem ruchu i szumem: śledzenie "
             "wyłącznie pozycji z większym wzorcem. Mniejsza dokładność niż w trybie Zbalansowana na czystych lub mocno zniekształconych nagraniach"),
        ],
        default='BALANCED', update=_apply_preset)
    target_features: IntProperty(
        name="Cechy", description="Liczba punktów utrzymywanych na każdej klatce. Więcej punktów daje gęstszą "
        "chmurę punktów i stabilniejsze obliczenia, ale trwa dłużej",
        default=300, min=20, max=5000, soft_max=1500)
    detect_threshold: FloatProperty(
        name="Próg wykrywania", description="Siła narożnika wymagana dla cechy. Jest obniżana "
        "automatycznie, gdy materiał filmowy nie dostarcza wystarczającej liczby cech",
        default=0.3, min=0.0002, max=10.0, precision=4)
    motion_model: EnumProperty(
        name="Model ruchu", description="Na jakie odkształcenia pozwala śledzony wzorzec pomiędzy klatkami",
        items=[
            ('Loc', "Pozycja", "Tylko przesunięcie: najszybszy, śledzenie szybciej się gubi"),
            ('LocRot', "Pozycja + Obrót", "Przesunięcie i obrót"),
            ('LocScale', "Pozycja + Skala", "Przesunięcie i skala"),
            ('LocRotScale', "Pozycja + Obrót + Skala", "Przesunięcie, obrót i skala"),
            ('Affine', "Afiniczny", "Obsługuje obrót, skalę i pochylenie: długie, precyzyjne ścieżki"),
            ('Perspective', "Perspektywiczny", "Pełna deformacja perspektywiczna: dla dużych płaskich wzorców"),
        ],
        default='Affine')
    pattern_match: EnumProperty(
        name="Dopasowanie", description="Wzorzec referencyjny, z którym następuje porównanie",
        items=[
            ('KEYFRAME', "Klatka kluczowa", "Porównaj z klatką, na której wykryto cechę: brak dryfu"),
            ('PREV_FRAME', "Poprzednia klatka", "Porównaj z poprzednią klatką: dłuższe ścieżki, które mogą dryfować"),
        ],
        default='KEYFRAME')
    pattern_size: IntProperty(
        name="Rozmiar wzorca", description="Rozmiar śledzonego wzorca w pikselach (dla materiału o szerokości 1920 px)",
        default=21, min=7, max=201)
    search_size: IntProperty(
        name="Zasięg", description="Rozmiar obszaru wyszukiwania wzorca na kolejnej klatce "
        "(dla materiału o szerokości 1920 px). Zwiększ go przy szybkim ruchu kamery",
        default=91, min=21, max=801)
    scale_with_resolution: BoolProperty(
        name="Skaluj z obrazem", description="Skaluj rozmiar wzorca i wyszukiwania wraz z szerokością materiału filmowego",
        default=True)
    correlation_min: FloatProperty(
        name="Korelacja", description="Minimalne podobieństwo wymagane do kontynuowania śledzenia. Wyższa wartość oznacza większy rygor",
        default=0.75, min=0.3, max=0.99)
    use_normalization: BoolProperty(
        name="Wyrównaj jasność", description="Kompensuj zmiany jasności podczas śledzenia (wolniej)",
        default=False)
    track_backwards: BoolProperty(
        name="Śledź wstecz", description="Śledź także wstecz w czasie cechy znalezione w dalszej części ujęcia, "
        "co daje dłuższe ścieżki i dokładniejsze obliczenia",
        default=True)
    redetect_ratio: FloatProperty(
        name="Szukaj poniżej", description="Nowe cechy są wykrywane, gdy liczba aktywnych ścieżek "
        "spadnie poniżej tego ułamka liczby cech",
        default=0.75, min=0.2, max=0.98, subtype='FACTOR')
    redetect_interval: IntProperty(
        name="Co ile klatek", description="Minimalna liczba klatek pomiędzy dwoma wykrywaniami cech",
        default=4, min=1, max=100)
    min_track_length: IntProperty(
        name="Min. ścieżka", description="Ścieżki krótsze niż ta liczba klatek są odrzucane",
        default=10, min=3, max=500)
    use_epipolar_filter: BoolProperty(
        name="Odrzuć ruchome", description="Przed obliczeniami usuń ścieżki, które nie poruszają się jak "
        "scena statyczna (ludzie, samochody, odbicia)",
        default=True)
    epipolar_threshold: FloatProperty(
        name="Próg błędu", description="Dopuszczalne odchylenie od ruchu kamery w pikselach "
        "(dla materiału o szerokości 1920 px)",
        default=3.0, min=0.5, max=50.0)
    clear_existing: BoolProperty(
        name="Zastąp ścieżki", description="Usuń ścieżki znajdujące się już na klipie przed rozpoczęciem śledzenia",
        default=True)
    use_scene_range: BoolProperty(
        name="Zakres sceny", description="Śledź tylko zakres klatek sceny zamiast całego klipu",
        default=False)
    match_scene: BoolProperty(
        name="Dopasuj scenę", description="Ustaw rozdzielczość, liczbę klatek na sekundę i zakres klatek sceny na podstawie materiału filmowego",
        default=True)

    # -- solve ------------------------------------------------------------
    tripod: BoolProperty(
        name="Ze statywu", description="Kamera tylko się obraca i nie porusza. W takim przypadku nie można "
        "zrekonstruować głębi, punkty trafiają na sferę wokół kamery",
        default=False)
    auto_tripod: BoolProperty(
        name="Wykryj statyw", description="Automatycznie przełącz na solver statywu, gdy okaże się, że "
        "kamera obraca się bez przemieszczania",
        default=True)
    focal_mode: EnumProperty(
        name="Obiektyw",
        description="Co wiadomo o obiektywie",
        items=[
            ('FIXED', "Dokładna", "Podane powyżej ogniskowa i szerokość matrycy są dokładne i nie są zmieniane"),
            ('REFINE', "Przybliżona", "Rozpocznij od powyższej ogniskowej i pozwól solverowi ją udoskonalić"),
            ('SEARCH', "Auto", "Wykryj obiektyw z materiału filmowego: pole widzenia jest przeszukiwane od szerokokątnego "
             "smartfona do teleobiektywu, więc rozmiar matrycy nie musi być znany (wolniej)"),
        ],
        default='SEARCH')
    refine_distortion: BoolProperty(
        name="Ulepsz dystorsję", description="Szacuj radialną dystorsję obiektywu (K1, K2). Jest zachowywana tylko "
        "wtedy, gdy wyraźnie poprawia wynik obliczeń",
        default=True)
    refine_principal: BoolProperty(
        name="Udoskonal środek", description="Szacuj optyczny środek obiektywu. Przydatne tylko dla przyciętych "
        "lub stabilizowanych materiałów",
        default=False)
    target_error: FloatProperty(
        name="Docelowy błąd", description="Docelowy błąd obliczeń w pikselach. Najgorsze ścieżki są usuwane, "
        "a kamera jest obliczana ponownie, aż do osiągnięcia tego błędu",
        default=0.3, min=0.05, max=10.0, precision=2)
    max_refine_iterations: IntProperty(
        name="Poprawki", description="Maksymalna liczba przebiegów czyszczenia i ponownych obliczeń",
        default=6, min=0, max=30)
    min_keep_ratio: FloatProperty(
        name="Zachowaj min.", description="Ułamek obliczonych ścieżek, których udoskonalanie nigdy nie może usunąć",
        default=0.4, min=0.1, max=1.0, subtype='FACTOR')

    # -- scene ------------------------------------------------------------
    auto_orient: BoolProperty(
        name="Orientuj scenę", description="Ustaw obliczoną scenę pionowo (Z w górę) po zakończeniu obliczeń",
        default=True)
    detect_floor: BoolProperty(
        name="Wykryj podłogę", description="Szukaj płaszczyzny podłoża w chmurze punktów i umieść ją na Z = 0",
        default=True)
    use_camera_height: BoolProperty(
        name="Ustaw wysokość", description="Skaluj scenę tak, aby kamera znajdowała się na tej wysokości nad podłogą",
        default=True)
    camera_height: FloatProperty(
        name="Wysokość kamery", description="Typowa wysokość kamery nad podłogą",
        default=1.6, min=0.01, soft_max=200.0, subtype='DISTANCE', unit='LENGTH')

    # -- point cloud --------------------------------------------------------
    cloud_max_error: FloatProperty(
        name="Błąd punktu", description="Punkty z większym błędem reprojekcji (w pikselach) są pomijane "
        "w chmurze punktów. 0 zachowuje wszystkie",
        default=2.0, min=0.0, max=100.0)
    use_footage_colors: BoolProperty(
        name="Kolory z filmu", description="Nadaj każdemu punktowi kolor z materiału filmowego w miejscu jego ścieżki",
        default=True)
    densify_keyframes: IntProperty(
        name="Klatki kluczowe", description="Liczba klatek rozmieszczonych w ujęciu, wokół których wykrywane "
        "i śledzone są dodatkowe punkty",
        default=8, min=1, max=200)
    densify_features: IntProperty(
        name="Punkty / klatkę", description="Liczba dodatkowych cech wykrywanych na każdej klatce kluczowej. "
        "Tylko te, które triangulują precyzyjnie, trafiają do chmury punktów",
        default=1000, min=50, max=30000, soft_max=6000)
    densify_range: IntProperty(
        name="Zakres śledzenia", description="Liczba klatek, w których dodatkowe punkty są śledzone w każdym kierunku. "
        "0 wybiera zakres automatycznie na podstawie ruchu kamery",
        default=0, min=0, max=500)
    densify_parallax: FloatProperty(
        name="Paralaksa", description="Kąt widzenia (w stopniach), do którego dąży automatyczny zakres śledzenia. "
        "Większy kąt daje dokładniejszą głębię, ale trwa dłużej",
        default=8.0, min=0.5, max=45.0)
    densify_min_angle: FloatProperty(
        name="Min. kąt", description="Punkty widziane pod mniejszym kątem (w stopniach) są odrzucane: "
        "ich głębia jest zbyt niepewna",
        default=3.0, min=0.05, max=30.0)
    densify_max_error: FloatProperty(
        name="Maks. błąd", description="Punkty z większym błędem reprojekcji (w pikselach) są odrzucane",
        default=1.0, min=0.05, max=20.0)
    show_overlay: BoolProperty(
        name="Pokaż chmurę", description="Rysuj chmurę punktów w widokach 3D",
        default=True, update=_redraw)
    point_size: FloatProperty(
        name="Rozmiar punktu", description="Rozmiar punktów w pikselach",
        default=5.0, min=1.0, max=40.0, update=_redraw)
    color_mode: EnumProperty(
        name="Kolor", description="Sposób kolorowania punktów",
        items=[
            ('FOOTAGE', "Film", "Kolor pobrany z materiału filmowego"),
            ('ERROR', "Błąd", "Zielony dla precyzyjnych punktów, czerwony dla punktów z dużym błędem reprojekcji"),
            ('HEIGHT', "Wysokość", "Przejście kolorów wzdłuż osi Z świata"),
            ('UNIFORM', "Jednolity kolor", "Jeden kolor dla wszystkich punktów"),
        ],
        default='FOOTAGE', update=_invalidate)
    uniform_color: FloatVectorProperty(
        name="Kolor punktów", subtype='COLOR', size=3, min=0.0, max=1.0,
        default=(1.0, 0.55, 0.1), update=_invalidate)
    in_front: BoolProperty(
        name="Na wierzchu", description="Rysuj punkty na wierzchu całej geometrii",
        default=False, update=_redraw)

    # -- depth mesh ----------------------------------------------------------
    depth_auto: BoolProperty(
        name="Buduj od razu", description="Zbuduj siatkę głębi zaraz po Śledź i dopasuj "
        "(gdy model głębi jest zainstalowany)",
        default=True)
    depth_model: EnumProperty(
        name="Model", description="Model AI szacujący głębię klatek kluczowych",
        items=[
            ('LARGE', "Duży", "Depth Anything 3 Large: najbardziej szczegółowa i spójna głębia "
             "(pobieranie 656 MB, najlepiej z kartą graficzną)"),
            ('SMALL', "Mały", "Depth Anything 2 Small: szybszy na procesorze, mniej szczegółów (pobieranie 95 MB)"),
        ],
        default='LARGE')
    depth_frames: IntProperty(
        name="Klatki kluczowe", description="Klatki ujęcia, rozmieszczone wzdłuż jego długości i ścieżki kamery, "
        "których głębia jest łączona w siatkę. Więcej klatek obejmuje większą część sceny",
        default=30, min=2, max=300, soft_max=120)
    depth_detail: EnumProperty(
        name="Szczegóły", description="Rozmiar komórek, w których łączona jest głębia. Drobniejsze komórki dają bardziej "
        "szczegółową siatkę z większą liczbą ścian i trwają dłużej",
        items=[
            ('LOW', "Niskie", "Zgrubne i szybkie (do 8 milionów komórek)"),
            ('MEDIUM', "Średnie", "Do 20 milionów komórek"),
            ('HIGH', "Wysokie", "Dokładne (do 40 milionów komórek, ok. 0,5 GB pamięci)"),
            ('ULTRA', "Ultra", "Najdokładniejsze (do 80 milionów komórek, ok. 1 GB pamięci)"),
        ],
        default='HIGH')
    depth_range: FloatProperty(
        name="Zasięg", description="Jak daleko sięga siatka, jako wielokrotność odległości najdalszych obliczonych "
        "punktów. Większe wartości zachowują więcej tła",
        default=2.5, min=1.0, max=20.0)
    depth_use_gpu: BoolProperty(
        name="Karta graficzna", description="Uruchom model głębi na karcie graficznej (DirectML w systemie Windows, "
        "CUDA w systemie Linux z kartą NVIDIA i środowiskiem GPU). Wył.: procesor, znacznie wolniej",
        default=True)
    depth_show: BoolProperty(
        name="Pokaż siatkę", description="Pokaż siatkę głębi w widokach i renderach",
        get=_get_depth_show, set=_set_depth_show)
    depth_shadow_catcher: BoolProperty(
        name="Łapacz cieni", description="Siatka głębi nie jest renderowana sama w sobie, wychwytuje jedynie cienie "
        "dodawanych obiektów, aby nałożyć je na materiał filmowy (Cycles; włącz Film > Przezroczysty). "
        "Włączone dla nowej siatki głębi",
        get=_get_depth_catcher, set=_set_depth_catcher)
    depth_keep_files: BoolProperty(
        name="Zachowaj pliki", description="Zachowaj klatki kluczowe i zadanie głębi w folderze roboczym",
        default=False)

    # -- walls ---------------------------------------------------------------
    walls_sensitivity: FloatProperty(
        name="Czułość",
        description="Jak chętnie wykrywane są ściany z siatki głębi. Większa wartość znajduje "
        "więcej ścian (także słabiej widoczne), mniejsza tylko najwyraźniejsze",
        default=0.5, min=0.0, max=1.0, subtype='FACTOR', precision=2)

    walls_tidy: BoolProperty(
        name="Wyrównaj pokój", default=True,
        description="Ustawia ściany prosto, łączy ich kawałki i rogi, prowadzi je od podłogi w górę. "
        "Wyłącz, jeśli pokój ma nietypowy kształt i ściany odsuwają się od obrazu")

    # -- objects owned by the add-on ---------------------------------------
    collection: PointerProperty(type=bpy.types.Collection)
    root_object: PointerProperty(type=bpy.types.Object)
    camera_object: PointerProperty(type=bpy.types.Object)
    cloud_object: PointerProperty(type=bpy.types.Object)
    path_object: PointerProperty(type=bpy.types.Object)
    depth_object: PointerProperty(type=bpy.types.Object)
    depth_message: StringProperty(default="")
    cloud_has_color: BoolProperty(default=False)

    # -- last result --------------------------------------------------------
    result_valid: BoolProperty(default=False)
    result_error: FloatProperty(default=0.0)
    result_filled: IntProperty(default=0)
    result_tracks: IntProperty(default=0)
    result_points: IntProperty(default=0)
    result_message: StringProperty(default="")
    result_focal_eq: FloatProperty(default=0.0)
    result_lens: StringProperty(default="")
    result_distortion: StringProperty(default="")
    result_device: StringProperty(default="")
    result_engine: StringProperty(default="")
    # The clip the current solve (camera, cloud) belongs to: Build Depth Mesh uses
    # its footage even when the Movie Clip Editor shows another clip.
    solved_clip: PointerProperty(type=bpy.types.MovieClip)


class AutoTrackPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    colmap_path: StringProperty(
        name="COLMAP", subtype='FILE_PATH',
        description="Folder COLMAP, plik COLMAP.bat lub program colmap (https://colmap.github.io)")
    workspace_dir: StringProperty(
        name="Folder roboczy", subtype='DIR_PATH',
        description="Gdzie zapisywane są klatki, projekt COLMAP i zadania głębi podczas obliczeń. "
        "Puste: domyślny folder tymczasowy systemu w systemie Windows, ~/.cache/autotrack w systemie Linux, "
        "~/Library/Caches/autotrack w systemie macOS")
    depth_dir: StringProperty(
        name="Folder głębi", subtype='DIR_PATH',
        description="Gdzie zainstalowane są ONNX Runtime i modele głębi "
        "(własny folder danych dodatku, gdy puste)")

    def draw(self, _context):
        from . import colmap_engine
        from . import depth
        from .utils import RunState
        layout = self.layout
        layout.prop(self, "colmap_path")
        layout.prop(self, "workspace_dir")
        found = colmap_engine.find_colmap()
        if found:
            layout.label(text="Znaleziono COLMAP: " + found, icon='CHECKMARK')
        else:
            layout.label(text="Nie znaleziono COLMAP-a: używane jest wbudowane śledzenie", icon='INFO')

        box = layout.box()
        box.label(text="Siatka głębi", icon='MESH_GRID')
        box.prop(self, "depth_dir")
        col = box.column(align=True)
        col.label(text="Folder: " + depth.depth_folder())
        nvidia = depth.nvidia_linux()
        if depth.runtime_ready():
            if depth.gpu_runtime_ready():
                col.label(text="ONNX Runtime zainstalowany (NVIDIA CUDA)", icon='CHECKMARK')
            elif nvidia:
                col.label(text="ONNX Runtime zainstalowany (tylko procesor, karta NVIDIA nie jest używana)",
                          icon='CHECKMARK')
            else:
                col.label(text="ONNX Runtime zainstalowany", icon='CHECKMARK')
        else:
            col.label(text="ONNX Runtime nie jest zainstalowany (ok. %d MB%s)" % (
                depth.runtime_size_mb(), ", z bibliotekami NVIDIA CUDA" if nvidia else ""), icon='ERROR')
        for key, info in depth.MODELS.items():
            if depth.model_ready(key):
                col.label(text="%s: pobrany" % info["label"], icon='CHECKMARK')
            else:
                col.label(text="%s: niepobrany (%d MB)" % (info["label"], info["size_mb"]), icon='DOT')
        if RunState.running:
            box.progress(factor=max(0.0, min(1.0, RunState.progress)), text=RunState.message)
            return
        row = box.row(align=True)
        op = row.operator("autotrack.depth_setup", text="Zainstaluj środowisko", icon='IMPORT')
        op.model = 'NONE'
        for key in depth.MODELS:
            op = row.operator("autotrack.depth_setup", text="Pobierz: %s" % key.title(), icon='IMPORT')
            op.model = key
        if nvidia and depth.runtime_ready() and not depth.gpu_runtime_ready():
            op = box.operator("autotrack.depth_setup", text="Zainstaluj obsługę karty NVIDIA (ok. %d MB)"
                              % depth.GPU_RUNTIME_MB, icon='IMPORT')
            op.model = 'GPU'
        box.label(text="Modele: Depth Anything 3 Mono Large i Depth Anything 2 Small, licencja Apache 2.0", icon='INFO')


def register():
    bpy.utils.register_class(AutoTrackSettings)
    bpy.utils.register_class(AutoTrackPreferences)
    bpy.types.Scene.autotrack_pc = PointerProperty(type=AutoTrackSettings)


def unregister():
    del bpy.types.Scene.autotrack_pc
    bpy.utils.unregister_class(AutoTrackPreferences)
    bpy.utils.unregister_class(AutoTrackSettings)
