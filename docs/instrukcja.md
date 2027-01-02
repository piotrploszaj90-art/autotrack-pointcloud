# Instrukcja obsługi dodatku AutoTrack Point Cloud

> Dodatek jest po angielsku. Po polsku zobaczysz go wtedy, gdy ustawisz polski w samym Blenderze: **Edit > Preferences > Interface > Language**, z włączonymi opcjami tłumaczenia.

## 1. Instalacja pliku ZIP w Blenderze 5.3

1. Otwórz Blendera 5.3.
2. Wejdź w **Edit > Preferences > Add-ons** i kliknij **Install from Disk...**
3. Wybierz spakowany plik ZIP z dodatkiem i włącz go na liście.

## 2. Przygotowanie (jeden raz)

1. W ustawieniach dodatku w Preferences wskaż ścieżkę do programu **COLMAP** (pole `COLMAP`). Jeśli go nie ustawisz, dodatek użyje prostszego śledzenia wbudowanego w Blendera.
2. W panelu bocznym **AutoTrack** zainstaluj model głębi przyciskiem **Zainstaluj model głębi**. To dodatkowy plik, dzięki któremu dodatek ocenia odległości. Wymaga to zgody na dostęp do internetu (**Preferences > System > Allow Online Access**). Bez modelu głębi nie powstaną ściany.

## 3. Nagrywanie i uruchamianie

### Jak nagrywać, żeby wyszło:
- iść bokiem, nie tylko obracać telefon;
- dobre światło;
- bez szarpania;
- widoczna podłoga.

1. Nagraj film (15-20 sekund, jasne światło, powolny marsz, widoczna podłoga i dwie ściany).
2. Otwórz film w edytorze klipów wideo w Blenderze (to inne okno niż edytor do montażu) i naciśnij **N**, żeby pokazać boczny panel.
3. W zakładce **AutoTrack** kliknij przycisk **Zrób wszystko: kamera i ściany**.
4. Poczekaj (krótki film liczy się kilka minut, a długi nawet pół godziny, zwłaszcza gdy karta graficzna jest zajęta). Klawisz `Esc` przerywa pracę.

Na końcu dodatek może jeszcze przez kilka minut odrzucać najsłabsze punkty, żeby zmniejszyć błąd. Liczy to w tle, więc pasek postępu dalej się porusza. Klatki, które miały mało punktów, są oszczędzane: dodatek nie odbiera im wszystkich punktów.

Gdy liczenie kamery jedną metodą trwa za długo, dodatek sam przechodzi na drugą metodę — nie trzeba nic przerywać ani klikać.

## 4. Wykrywanie ścian, przełącznik Wyrównaj pokój i jeden kolor

1. Siatkę głębi możesz zbudować także osobno w menu **Zaawansowane > Siatka głębi** przyciskiem **Zbuduj siatkę głębi**.
2. W sekcji **Ściany** kliknij **Wykryj ściany**. Przełącznik **Wyrównaj pokój** pozwala włączyć lub wyłączyć proste ustawianie ścian i łączenie ich w rogach.
3. Suwak **Czułość** pozwala dobrać liczbę wykrywanych elementów (większa wartość znajduje więcej ścian).
4. Ściany, podłoga i sufit mają wspólny jasny materiał **AutoTrack Walls**, który można łatwo zmienić w jednym miejscu.
5. Sufit zostanie znaleziony także wtedy, gdy na filmie nie widać podłogi.

## 5. Ukrywanie siatki głębi, obiekty i zasada podmiany

1. Po wykryciu ścian kolorowa siatka głębi znika z widoku, aby nie zasłaniać sceny. Możesz ją w każdej chwili przywrócić opcją **Pokaż siatkę** w sekcji **Ściany**.
2. W kolekcji **Walls** powstają obiekty: **Floor**, **Ceiling**, **Wall_1**, **Wall_2** itd.
3. Jeśli dodatek rozpozna wąską płaszczyznę stojącą przed ścianą (np. front szafy albo drzwi), dostanie ona nazwę **Wardrobe_or_Door**.
4. Ponowne wykrywanie podmienia te obiekty na nowe, chyba że zmienisz im nazwy.

## 6. Najczęstsze komunikaty i co zrobić

- *„Model głębi nie jest zainstalowany”* — Kliknij **Zainstaluj model głębi**. Bez niego nie powstaną ściany.
- *„Najpierw zbuduj siatkę głębi”* — Użyj przycisku **Zrób wszystko: kamera i ściany** albo **Zaawansowane > Siatka głębi**.
- *„Nie znaleziono podłogi, sufitu ani ścian w siatce głębi”* — Zmień czułość lub sprawdź widoczność ścian w kadrze.
- *„Kamera prawie się nie przesunęła: ściany i głębia mogą być błędne”* — Nagraj film jeszcze raz, przechodząc kilka kroków w bok. Samo obracanie się w miejscu nie wystarczy.

Pełną listę komunikatów i kroków naprawy znajdziesz w poradniku `docs/problemy.md`, obok tej instrukcji.

## 7. Eksport do innych programów

W sekcji **Zaawansowane > Wstawianie, render i eksport** kliknij przycisk **Eksport do innych programów**. Otworzy się okno wyboru folderu z polskimi opcjami: kamerę zapiszesz jako FBX, Alembic lub USD, chmurę punktów jako PLY, a siatkę głębi jako PLY albo OBJ. Gdy wczytujesz kamerę z pliku FBX z powrotem do Blendera, ustaw w oknie importu **Animation Offset** (albo **Offset**) na **0**, bo domyślne 1 opóźnia ruch kamery o jedną klatkę. Przyciski, opisy ustawień, komunikaty i samo okno eksportu są po polsku; po angielsku zostają tylko nazwy własne programów i formatów (np. COLMAP, FBX).
