# Pełny poradnik dodatku AutoTrack Point Cloud

> Dodatek jest po angielsku. Po polsku zobaczysz go wtedy, gdy ustawisz polski w samym Blenderze: **Edit > Preferences > Interface > Language**, z włączonymi opcjami tłumaczenia.

Ten poradnik wyjaśnia krok po kroku, jak korzystać z dodatku do śledzenia kamery i wykrywania ścian w Blenderze. Został przygotowany z myślą o osobach, które widzą go po raz pierwszy.

---

## 1. Co to robi i czego potrzebujesz

AutoTrack Point Cloud to darmowy dodatek do Blendera, który pozwala jednym przyciskiem zamienić zwykły film nagrany telefonem lub kamerą w trójwymiarową scenę. W trakcie pracy dodatek śledzi ruch kamery, tworzy chmurę punktów, buduje szczegółową siatkę głębi za pomocą sztucznej inteligencji oraz automatycznie wykrywa podłogę, sufit i ściany.

### Wymagania:
* **Blender:** Wersja 5.2 lub nowsza.
* **System operacyjny:** Dodatek sprawdzono tylko na Linuksie z Blenderem 5.3. Na Windowsie i macOS nikt go jeszcze nie testował.
* **COLMAP:** Zalecany darmowy program, który dokładniej liczy ruch kamery. Bez niego dodatek użyje trackera Blendera.
* **Miejsce na dysku:** Kilka GB wolnego miejsca na tymczasowe klatki filmu i model głębi. Przy długich filmach więcej.
* **Karta graficzna:** Przyspiesza liczenie, ale nie jest konieczna. Bez niej wszystko trwa dłużej.

---

## 2. Jak pobrać dodatek

1. Wejdź na oficjalną stronę wydania dodatku na GitHubie: [https://github.com/piotrploszaj90-art/autotrack-pointcloud/releases/latest](https://github.com/piotrploszaj90-art/autotrack-pointcloud/releases/latest).
2. Pobierz plik ZIP z paczką dodatku (nazwa wygląda tak: `autotrack_pointcloud-1.7.2.zip`, numer może być nowszy).
3. **Ważne:** Nie rozpakowuj pobranego pliku ZIP. Blender musi zainstalować go w nienaruszonym formacie.
4. *Uwaga:* Nie pobieraj linku „Source code (zip)”, ponieważ zawiera on surowy kod źródłowy przeznaczony dla programistów, a nie gotowy instalator dodatku.

---

## 3. Instalacja w Blenderze, aktualizacja i odinstalowanie

### Instalacja krok po kroku:
1. Uruchom Blendera.
2. Otwórz okno preferencji: wybierz z menu **Edit > Preferences**.
3. Przejdź do zakładki **Add-ons** i kliknij przycisk **Install from Disk...** Jeśli go nie widać, otwórz małe menu ze strzałką w prawym górnym rogu okna.
4. Wskaż pobrany plik ZIP z dodatkiem i zatwierdź.
5. Na liście dodatków wyszukaj **AutoTrack** i sprawdź, czy pole obok niego jest zaznaczone.

### Aktualizacja do nowej wersji:
1. Pobierz nowy plik ZIP z nowej wersji z GitHuba.
2. W Preferencjach Blendera zainstaluj nowy plik ZIP tak samo jak za pierwszym razem. Zastąpi on starszą wersję.
3. Uruchom ponownie Blendera, aby upewnić się, że wszystkie skrypty załadowały się poprawnie.

### Odinstalowanie:
1. Wejdź w **Edit > Preferences > Add-ons**.
2. Znajdź dodatek **AutoTrack**, rozwiń jego szczegóły i wybierz odinstalowanie (**Uninstall**).

---

## 4. COLMAP: Skąd wziąć i jak skonfigurować

COLMAP to osobny, darmowy program. Dodatek uruchamia go sam w tle, nie musisz umieć go obsługiwać.

* **Skąd wziąć:** Pobierz oficjalną wersję ze strony [https://colmap.github.io/install.html](https://colmap.github.io/install.html) i zainstaluj ją w swoim systemie.
* **Gdzie wskazać w ustawieniach dodatku:** W preferencjach dodatku w Blenderze (**Edit > Preferences > Add-ons > AutoTrack Point Cloud**) znajdź pole **COLMAP**. Wskaż w nim folder COLMAP, plik `COLMAP.bat` (Windows) albo program `colmap` (Linux).
* **Folder roboczy:** w tym samym miejscu możesz wybrać dysk, na którym dodatek zapisuje klatki podczas liczenia. Przydaje się, gdy na głównym dysku jest mało miejsca.
* **Co się dzieje bez niego:** Jeśli nie wskażesz programu COLMAP, dodatek automatycznie przełączy się na wbudowany w Blendera tracker, jednak wyniki mogą być mniej dokładne w trudnych warunkach oświetleniowych.

---

## 5. Model głębi (sztuczna inteligencja)

Do wykrywania ścian i budowania trójwymiarowej siatki niezbędny jest model głębi oparty na sztucznej inteligencji.

1. **Zgoda na internet:** Blender musi mieć włączoną opcję dostępu do sieci. Wejdź w **Edit > Preferences > System** i upewnij się, że zaznaczona jest opcja **Allow Online Access** (Zezwalaj na dostęp online).
2. **Instalacja modelu:** W panelu bocznym dodatku w edytorze klipów wideo znajdziesz przycisk **Zainstaluj model głębi**. Rozmiar pobierania jest w nazwie przycisku. Wystarczy kliknąć raz.

---

## 6. Jak nagrać dobry film

Od jakości nagrania zależy precyzja śledzenia kamery i wykrywania ścian. Oto zestawienie zasad:

| Cechy nagrania | Tak (zalecane) | Nie (unikaj) |
| :--- | :--- | :--- |
| **Ruch kamery** | Iść powolnym krokiem w bok (uzyskanie paralaksy) | Obracać się w miejscu bez przemieszczania |
| **Światło** | Jasne, stabilne oświetlenie pomieszczenia | Ciemne kąty, silne odblaski, migotanie światła |
| **Stabilność** | Stabilny marsz bez nagłych szarpnięć | Szybkie, gwałtowne machanie telefonem |
| **Otoczenie** | Widoczna podłoga i ściany, na których coś jest: meble, obrazy, drzwi | Same gładkie, białe ściany bez żadnych szczegółów |
| **Długość** | Na początek 15-20 sekund | Kilka minut: liczenie trwa bardzo długo |
| **Światło i kadr** | Włącz światło; przez kilka sekund pokaż podłogę tam, gdzie styka się ze ścianami; jeśli chcesz mieć sufit, powoli skieruj na niego telefon. Dodatek tworzy tylko to, co widać na filmie. | Ciemny pokój, całkowicie puste lub pozbawione cech powierzchnie |
| **Zoom** | Jeden obiektyw przez cały film | Przybliżanie w trakcie nagrywania |

---

## 7. Pierwsze użycie krok po kroku

1. Zmień jedno z okien Blendera na edytor klipów wideo (**Movie Clip Editor**) i kliknij **Open**, aby wskazać film.
2. Naciśnij klawisz **N**, aby wysunąć panel boczny, i przejdź do zakładki **AutoTrack**.
3. Kliknij główny, najważniejszy przycisk: **Zrób wszystko: kamera i ściany**.
4. **Co widać w trakcie:** Na ekranie zobaczysz pasek postępu oraz informacje o aktualnym etapie obliczeń (np. śledzenie kamery, pobieranie punktów, budowanie siatki głębi). Krótki film liczy się kilka minut, a długi nawet pół godziny.
5. **Przerwanie pracy:** W każdej chwili możesz nacisnąć klawisz **Esc**, aby bezpiecznie przerwać obliczenia.

---

## 8. Co powstało w scenie i co dalej

W scenie znajdziesz kamerę, która porusza się tak jak Twój telefon, oraz:
* **Floor**, **Ceiling**, **Wall_1**, **Wall_2** itd. w kolekcji **Walls**. Ściana z przejściem może składać się z kilku obiektów. Powstaje tylko to, co dodatek rozpoznał na filmie.
* **Wardrobe_or_Door**: wąska płaszczyzna stojąca przed ścianą.
* **AutoTrack Points**: chmura punktów, pomocna przy ustawianiu obiektów.
* **AutoTrack Depth Mesh**: siatka głębi, z której dodatek odczytuje ściany. Jest nierówna i to normalne, dlatego po wykryciu ścian jest ukrywana. Pokażesz ją opcją **Pokaż siatkę** w sekcji **Ściany**.
* **AutoTrack Root**: pusty obiekt nadrzędny, którym można powiększyć lub pomniejszyć całą scenę.

### Jak sprawdzić, czy się udało:
1. Zobacz wynik w panelu: **Błąd dopasowania** poniżej 0,5 piksela jest dobry.
2. W oknie 3D otwórz **Zaawansowane > Wstawianie, render i eksport** i kliknij **Dodaj stożki testowe**.
3. Włącz widok z kamery (klawisz **0** na klawiaturze numerycznej) i odtwórz film (**spacja**). Stożki powinny stać w miejscu, a nie pływać po obrazie.

### Jak dodać własny przedmiot, żeby stał na podłodze:
1. W oknie 3D zaznacz obiekt **Floor**, wybierz **Shift+S > Cursor to Selected**. Kursor przeskoczy na podłogę.
2. Dodaj obiekt (**Shift+A**). Pojawi się w tym miejscu.
3. Przesuń go klawiszem **G**, a potem **Shift+Z**, żeby ruszał się tylko po podłodze i nie zmieniał wysokości. Jeśli środek obiektu nie jest na jego spodzie, podnieś go (**G**, potem **Z**).

### Jak połączyć go z filmem:
W sekcji **Zaawansowane > Wstawianie, render i eksport** kliknij **Render na tle wideo**. Dodatek przygotuje scenę tak, żeby Twój przedmiot był widoczny na nagraniu. Przycisk włącza też silnik **Cycles**, w którym ściany i podłoga łapią tylko cienie przedmiotu i nie zasłaniają filmu. Nie przełączaj go na EEVEE. Potem wyrenderuj film jak zwykle (**Render > Render Animation**).

---

## 9. Ustawienia warte znajomości

W panelu bocznym dodatku znajdziesz kilka przydatnych opcji konfiguracyjnych:

| Nazwa ustawienia | Do czego służy |
| :--- | :--- |
| **Silnik** | Wybór programu śledzącego materiał i obliczającego kamerę. |
| **Więcej cech** | Wyszukuje około dwa razy więcej punktów i dopasowuje je geometrycznie (stabilniejszy ruch z ręki, dłuższy czas obliczeń). |
| **LightGlue** | Dokładniejsze dopasowywanie cech za pomocą AI (znacznie wolniejsze, tylko dla kart NVIDIA). |
| **Wygładź ruch** | Usuwa drgania i skoki kamery. |
| **Wysokość kamery** | Określa typową wysokość kamery nad podłogą podczas skalowania sceny. |
| **Wyrównaj pokój** | Ustawia ściany prosto i łączy je w rogach. Wyłącz, gdy pokój ma nietypowy kształt. |
| **Czułość** | Suwak regulujący, jak chętnie wykrywane są ściany z siatki głębi (większa wartość znajduje więcej ścian). |

---

## 10. Ponowne wykrycie ścian i Czułość

Jeśli automatycznie wykryte ściany nie pokrywają się idealnie z Twoimi oczekiwaniami:
1. Otwórz sekcję **Ściany** w panelu dodatku.
2. Użyj suwaka **Czułość** — zwiększ go, jeśli chcesz wykryć więcej mniejszych lub słabiej widocznych ścian, lub zmniejsz, aby zachować tylko najważniejsze płaszczyzny.
3. Kliknij ponownie przycisk **Wykryj ściany**. Nowy wynik zastąpi poprzednie obiekty ścian w scenie (chyba że zmienisz im wcześniej nazwy w Outlinerze).

---

## 11. Eksport

Gdy Twoja scena jest gotowa, możesz wyeksportować dane do innych programów graficznych lub silników gier:
1. W sekcji **Zaawansowane > Wstawianie, render i eksport** kliknij przycisk **Eksport do innych programów**.
2. W oknie dialogowym wybierz folder docelowy.
3. Kamera zostanie zapisana w formatach takich jak FBX, Alembic lub USD, chmura punktów jako plik PLY, a siatka głębi jako PLY lub OBJ. Wykryta podłoga, sufit i ściany trafiają do osobnego pliku FBX.
4. Gdy wczytujesz kamerę z pliku FBX z powrotem do Blendera, ustaw w oknie importu **Animation Offset** (albo **Offset**) na **0**. Domyślne 1 opóźnia ruch kamery o jedną klatkę.

**Dwa filmy w jednym pliku:** jedna scena Blendera trzyma jeden wynik. Dla drugiego filmu najpierw utwórz nową scenę (przycisk nowej sceny w prawym górnym rogu okna, potem **New**). Inaczej nowy wynik zastąpi poprzedni.

---

## 12. Najczęstsze problemy

Oto 6 najczęściej spotykanych problemów i ich szybkie rozwiązania:

1. **Najpierw otwórz film**  
   *Rozwiązanie:* W edytorze klipów wideo w Blenderze nie wybrano klipu wideo. Załaduj materiał filmowy przed uruchomieniem dodatku.
2. **Model głębi nie jest zainstalowany**  
   *Rozwiązanie:* Kliknij przycisk **Zainstaluj model głębi** w panelu dodatku.
3. **Najpierw zbuduj siatkę głębi**  
   *Rozwiązanie:* Ściany powstają z siatki głębi, a jej jeszcze nie ma. Kliknij **Zrób wszystko: kamera i ściany** albo **Zbuduj siatkę głębi**.
4. **Dostęp online jest wyłączony**  
   *Rozwiązanie:* Włącz opcję **Allow Online Access** w menu **Edit > Preferences > System**.
5. **Błąd dopasowania kamery / za mało punktów**  
   *Rozwiązanie:* Nagraj film ponownie, idąc płynnie w bok i dbając o dobre oświetlenie oraz widoczną podłogę.
6. **Siatka głębi jest w trybie edycji**  
   *Rozwiązanie:* Przełącz obiekt z trybu edycji do trybu obiektu w Blenderze (klawiszem `Tab`), a następnie powtórz operację.

Pełną, szczegółową listę komunikatów, ostrzeżeń oraz zaawansowanych porad znajdziesz w pliku [problemy.md](problemy.md).
