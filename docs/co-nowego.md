# Co nowego w wersji 1.8.0 (jeszcze niewydana)

1. **Spokojniejsza kamera** — krótkie szarpnięcia i zygzaki znikają z toru kamery, prawdziwy szybki ruch zostaje, a nagłe skoki skali sceny są poprawiane.
2. **Uchylone drzwi** — drzwi otwarte na 30-45 stopni nie powodują już zniknięcia całej ściany.
3. **Okna** — okno jest wycinane ze ściany, zamiast usuwać całą ścianę.
4. **Wąskie kawałki ściany** — kawałki szerokie na ok. 40-60 cm między drzwiami a oknem albo między dwoma oknami zwykle już zostają.
5. **Pokoje w kształcie litery L** — ściany są zwrócone do pokoju, z którego je nagrano, a ściana przy wewnętrznym rogu nie jest już nazywana szafą.
6. **Więcej znalezionych ścian** — ściany z małą liczbą punktów są znajdowane, gdy są szerokie, równo pokryte i zgodne z układem pokoju. Wąskie przejścia zostają otwarte, a podłoga nie znika.
7. **Łatwiejszy panel** — jeden następny krok z jednym dużym przyciskiem i wynik oceniony prostymi słowami. Gdy może być lepiej, jest jedna rada. Liczby są w sekcji „Szczegóły”.
8. **Pełny dysk** — wolne miejsce jest sprawdzane przed pobraniem modelu, a przerwany eksport zostawia tylko całe pliki.
9. **Proste ciemne pokoje** — gdy siatka głębi jest zbyt wygięta, by pokazać, gdzie jest góra, scena jest ustawiana prosto według tego, jak trzymano kamerę.
10. **Jaśniejsze komunikaty** — komunikaty o błędach mówią, co zrobić dalej, a przy polskim Blenderze wszystkie są po polsku.
11. **Ściany w eksporcie** — wykryta podłoga, sufit i ściany zapisują się też do pliku `<nazwa>_walls.fbx`, każda jako osobny obiekt.
12. **Podłoga, nie blat** — stół lub łóżko z większą liczbą punktów niż podłoga pod nim nie jest już brane za podłogę, więc skala i wysokość sceny wychodzą poprawnie.
13. **Eksport do folderu bez prawa zapisu** — przed eksportem pojawia się jeden komunikat z prośbą o wybranie innego folderu, zamiast błędu „dysk może być pełny” przy każdym pliku.
14. **Instalacja modelu głębi** — gdy w folderze nie można zapisać albo dysk jest pełny, program mówi to wprost, zamiast radzić sprawdzenie internetu.
15. **Przerwanie liczenia** — po naciśnięciu Esc w złym momencie dogęszczanie punktów nie odmawia już z powodu rzekomego filmu ze statywu.
16. **Polskie komunikaty** — ostatnie angielskie wstawki w komunikatach po liczeniu są już po polsku.
17. **Zatrzymywanie** — po anulowaniu albo przekroczeniu czasu dodatek zamyka także programy, które uruchomił COLMAP lub model głębi, więc nic nie zostaje w tle.
18. **Zniknięte obrazy** — gdy film jest zrobiony z pojedynczych obrazów, a te zostały usunięte lub przeniesione, przed liczeniem pojawia się komunikat o brakującym pliku.
19. **Właściwa przyczyna błędu** — gdy nie uda się odtworzyć kamery, komunikat nie pokazuje już problemu z wcześniejszego kroku, który program sam rozwiązał.
20. **Kilka scen w jednym pliku** — stożki próbne, punkty i płaszczyzna z jednej sceny nie znikają już po użyciu tego samego narzędzia w innej scenie, a wynik ze zmienioną przez Ciebie nazwą zostaje.
21. **Jasne komunikaty pobierania** — gdy nie uda się pobrać modelu głębi albo jego środowiska, komunikat odróżnia brak pliku, zajęty serwer i brak internetu oraz mówi, co zrobić.
22. **Zakres sceny poza filmem** — gdy włączony jest „Zakres sceny”, a zakres klatek sceny omija film, komunikat podaje oba zakresy i mówi, co zmienić, zamiast tylko prosić o więcej klatek.
23. **Eksport samej kamery** — eksport sceny, w której jest tylko obliczona kamera, nie kończy się już błędem programu po zapisaniu plików.
24. **Jasny komunikat o folderze roboczym**: gdy Folder roboczy z ustawień jest plikiem, nie da się go utworzyć albo nie pozwala na zapis, komunikat podaje ten folder i mówi, gdzie go zmienić.
25. **Nieudana poprawka skali nie zabiera już siatki**: gdy przy poprawianiu skoku skali kamery trzeba odrzucić wszystkie punkty łączące obie części ujęcia, kamera zostaje bez zmian, a siatka i ściany dalej powstają.
26. **„Render na tle wideo” mówi, że brakuje filmu**: gdy plik filmu został przeniesiony albo skasowany, przycisk przerywa pracę, podaje w komunikacie brakujący plik i nie zmienia sceny. Wcześniej zgłaszał, że wszystko się udało.
27. **Bez drugiego kompletu ścian w dołączonej lub skopiowanej scenie**: gdy scena ze ścianami zostanie dołączona do pliku, w którym już są ściany, albo skopiowana w całości (Full Copy), „Wykryj ściany” odświeża jej ściany, zamiast dokładać drugi komplet. Ściany, które użytkownik sam skopiował albo nazwał po swojemu, dalej zostają nietknięte.
28. **Wbudowane śledzenie: kamera tylko w części filmu nie jest już oceniana jako dobra.** Gdy wbudowane śledzenie znajdzie
    kamerę tylko w części klatek, panel pisze, w ilu, a ocena uwzględnia brakujące klatki.
29. „Add Test Cones” podmienia tylko własne stożki. Wcześniej kasował też Twoje obiekty z kolekcji
    „AutoTrack Test Cones”, a gdy było tam światło, przycisk kończył się błędem.
30. Powtórzone klatki są znajdowane także w filmach zapisanych ponownie, gdzie kompresja lekko je zmienia
    (na przykład 25 klatek na sekundę zapisane jako 30). Wcześniej program brał je za nowe ujęcia.
31. **Nazwy plików eksportu** — zostają litery z każdego alfabetu, a dwa filmy o długich, podobnych nazwach dostają osobne pliki. Wcześniej drugi eksport do tego samego folderu kasował pierwszy bez ostrzeżenia.
32. **Pokój w kształcie U** — wewnętrzne ściany są ścianami. Wcześniej dodatek brał je za szafę lub drzwi, bo kilka metrów za nimi stała inna ściana.
33. **Przejścia aż do sufitu** — pod sufitem nie powstaje już fałszywa belka.
34. **Drugi film w tej samej scenie** — po wybraniu innego filmu panel nie pokazuje już „Gotowe” i oceny kamery z pierwszego, tylko duży przycisk dla nowego filmu. Po powrocie do pierwszego filmu jego wynik znów jest widoczny.
35. **Render na tle filmu w kilku scenach** — ustawienie go w jednej scenie nie podmienia już filmu w drugiej.
36. **Własna kompozycja i kolor stożków** — dodatek zostawia w pliku kompozycję użytkownika i nie zmienia koloru, który użytkownik nadał stożkom próbnym.
37. **Stare ściany po nowej kamerze** — ściany i siatka głębi z poprzedniej kamery nie są już pokazywane jako gotowe; panel proponuje zbudować je od nowa.
38. **Przerwanie pracy** — Esc albo błąd, zanim powstanie nowa kamera, przywraca poprzednią rozdzielczość, liczbę klatek na sekundę i zakres klatek sceny.
39. **Eksport bez starych ścian** — ściany i siatka głębi zrobione dla poprzedniej kamery nie są zapisywane obok nowej, a dodatek o tym mówi.
40. **Brakujący plik w serii zdjęć** — gdy w środku serii brakuje pliku, dodatek podaje jego nazwę w ostrzeżeniu. Blender kończy film na takiej luce i dotąd nic o tym nie mówiło.
41. **Render na filmie w każdym rozmiarze** — film wypełnia teraz cały render także przy 50% lub 200% rozmiaru i przy innych proporcjach. Wcześniej był ucięty i nie pasował do modelu. Po zmianie proporcji renderu kliknij przycisk jeszcze raz.
42. Rozmiar podglądu (proxy) wybrany w edytorze klipów nie wpływa już na silnik Blendera: liczy on zawsze na pełnych klatkach, a potem wraca Twoje ustawienie. Wcześniej pomniejszony podgląd zmieniał wynik, a bez gotowych plików proxy liczenie kończyło się komunikatem o zbyt małej liczbie punktów.

# Co nowego w wersji 1.7.2

1. **Liczenie bez COLMAP-a znowu działa** — na silniku wbudowanym w Blendera wersje 1.7.0 i 1.7.1 kończyły się błędem zaraz po obliczeniu kamery, więc nie powstawała ani kamera, ani punkty. Jeśli nie używasz COLMAP-a, zaktualizuj dodatek.

# Co nowego w wersji 1.7.1

1. **Usuwanie fałszywych ścian** — fałszywe ściany stojące przed kamerą są usuwane.
2. **Otwory na drzwi i przejścia** — w ścianach są otwory tam, gdzie kamera widzi przez drzwi lub przejście (ściana składa się wtedy z kilku części).
3. **Wykrywanie pochylonych ścian** — ściany pochylone na nagraniu do 15 stopni są znajdowane.
4. **Stabilna siatka głębi** — siatka głębi nie wygina się już mocno na ciemnych filmach.

# Co nowego w wersji 1.7.0

1. **Dodatek po angielsku** — angielski jest teraz językiem głównym. Po polsku dodatek działa, gdy sam Blender jest ustawiony na polski.
2. **Angielskie nazwy obiektów** — nowe ściany nazywają się **Floor**, **Ceiling**, **Wall_1** i **Wardrobe_or_Door**, w kolekcji **Walls**. Starsze sceny zachowują swoje nazwy i dalej działają.

# Co nowego w wersji 1.6.1

1. **Ściany ruszają się razem ze sceną** — np. po kliknięciu „Ustaw orientację sceny”.
2. **Ochrona materiału i ustawień** — ponowne wykrywanie zachowuje Twój materiał i ustawienia ściany, o ile ściana jest w podobnym miejscu.
3. **Automatyczne Cycles** — przycisk „Render na tle wideo” sam włącza Cycles, więc ściany nie zasłaniają filmu.
4. **Dopasowana podłoga** — podłoga nie wystaje już daleko poza pokój.
5. **Przełącznik w sekcji Ściany** — przełącznik „Pokaż siatkę” jest teraz dostępny także w sekcji **Ściany**.

# Co nowego w wersji 1.6.0

1. **Równy pokój** — ściany są ustawiane dokładnie prosto, kawałki tej samej ściany są łączone, sąsiednie ściany schodzą się w rogach i stoją na podłodze. Przełącznik **Wyrównaj pokój** w sekcji **Ściany** pozwala to wyłączyć.
2. **Jeden kolor** — ściany, podłoga i sufit mają wspólny jasny materiał **AutoTrack Sciany**. Zmienisz go raz, a zmieni się wszędzie.
3. **Bez pofalowanej siatki** — po wykryciu ścian kolorowa siatka głębi znika z widoku. Wróci po włączeniu opcji **Pokaż siatkę** (Zaawansowane > Siatka głębi).
4. **Ściany nie zasłaniają filmu** — w renderze Cycles na tle wideo łapią tylko cienie dodanych przedmiotów.

Uwaga: wysokość ścian bez widocznego sufitu jest przybliżona, a ściana sięga od podłogi w górę także tam, gdzie film pokazał tylko jej część.

# Co nowego w wersji 1.5.0 względem 1.4.0

1. **Przycisk „Zrób wszystko: kamera i ściany”** — jedno kliknięcie uruchamia śledzenie kamery, budowanie siatki głębi oraz wykrywanie ścian.
2. **Automatyczne wykrywanie ścian** — dodatek potrafi rozpoznać w siatce głębi podłogę, sufit i ściany pokoju, a także prostować scenę do podłogi, szukać podłogi i pochylonych ścian.
3. **Obiekty ścian w Blenderze** — wykryte powierzchnie trafiają do dedykowanej kolekcji `Sciany` jako gotowe obiekty siatkowe (`Podloga`, `Sufit`, `Sciana_1` itd.).
4. **Ochrona przed nadpisaniem** — ponowne wykrywanie ścian podmienia stare obiekty, chyba że zmienisz im nazwy.
5. **Cały interfejs po polsku** — przyciski, opisy ustawień, komunikaty i okno eksportu wraz z jego opcjami są teraz po polsku.
6. **Suwak czułości ścian** — pozwala łatwo kontrolować, jak dokładnie i jak wiele ścian ma zostać wykrytych.
7. **Ostrzeżenie o małym ruchu kamery** — dodatek ostrzega, gdy kamera poruszyła się zbyt słabo, by poprawnie wyznaczyć pozycje punktów.
8. **Bezpieczeństwo na karcie graficznej i głębia na procesorze** — dodatek automatycznie wykrywa sytuacje, gdy karta graficzna zawiedzie po cichu lub zwróci za mało punktów, a także gdy jest zajęta, i w razie potrzeby bezpiecznie przełącza obliczenia na procesor.
9. **Wygładzanie ruchu i pomijanie klatek** — dodatek oferuje przełącznik „Wygładź ruch”, pomijanie powtórzonych klatek oraz odrzucanie słabych punktów, żeby zmniejszyć błąd (cel poniżej 0,35 piksela; gdy cel nie jest możliwy do osiągnięcia, dodatek pisze, że dalsze odrzucanie osłabiłoby wynik). Samo odrzucanie najsłabszych punktów liczy się w tle i może potrwać do kilku minut, a panel cały czas pokazuje postęp. Klatki, które miały mało punktów, są przy tym oszczędzane: dodatek nie odbiera im wszystkich punktów.
10. **Poprawka obiektywu** — krótkie filmy ze znanych telefonów dają mniej spłaszczoną scenę.
11. **Sufit także bez widocznej podłogi** — sufit jest znajdowany również wtedy, gdy na filmie nie widać podłogi; jego wysokość jest wtedy liczona od dolnej krawędzi chmury punktów.
12. **Szafa lub drzwi z osobną nazwą** — wąska pionowa płaszczyzna stojąca przed większą ścianą i równoległa do niej dostaje nazwę **Szafa_lub_drzwi**, żeby nie mylić jej ze ścianą.
13. **Automatyczna zmiana metody liczenia kamery** — gdy liczenie kamery pierwszą metodą trwa zbyt długo, dodatek przerywa je po ustalonym limicie czasu i sam przechodzi na drugą metodę; nie trzeba nic klikać.
14. **Poradnik rozwiązywania problemów** — osobny plik `docs/problemy.md` po polsku objaśnia kolejne komunikaty i podpowiada, co zrobić.
15. **Szybsze liczenie** — klatki filmu zapisuje kilka procesów naraz, a wyniki między krokami są czytane wprost, bez zamiany na tekst.
16. **Gładsza kamera na ciemnych filmach** — kilka klatek bez punktów nie blokuje już zmniejszania błędu ani wygładzania całej kamery.
17. **Przybliżona skala bez podłogi** — gdy na filmie nie widać podłogi, scena dostaje rozsądną wielkość zamiast przypadkowej.
18. **Szybkie anulowanie** — klawisz Esc przerywa liczenie od razu, a potem można zacząć jeszcze raz.
19. **Porządek na dysku** — dodatek sam usuwa swoje porzucone pliki tymczasowe starsze niż 2 dni; plików, które kazałeś zachować, nie rusza.

## Co jeszcze nie działa dobrze
- Na trudnych filmach błąd może zostać powyżej 0,35 piksela.
- W najciemniejszych fragmentach filmu część klatek może zostać bez kamery albo kamera może tam lekko drżeć.
- Bardzo krótkie albo ciemne filmy, na których kamera prawie się nie przesuwa, nie dają dobrej sceny.
- W klatkach, w których sam obraz szarpnął (np. przez stabilizację telefonu), kamera też szarpnie, bo musi pasować do filmu.
- Część pionowych płaszczyzn może być szafą albo drzwiami, a nie ścianą.
