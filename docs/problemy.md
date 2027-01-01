# Coś nie działa, co zrobić

> Dodatek jest po angielsku. Po polsku zobaczysz go wtedy, gdy ustawisz polski w samym Blenderze: **Edit > Preferences > Interface > Language**, z włączonymi opcjami tłumaczenia.

1. **Najpierw otwórz film**  
   Znaczy to, że w edytorze klipów wideo w Blenderze nie wybrano żadnego filmu. Załaduj materiał filmowy przed uruchomieniem dodatku.

2. **Model głębi nie jest zainstalowany**  
   Znaczy to, że w systemie brakuje pobranego modelu sztucznej inteligencji szacującego głębię. Kliknij przycisk **Zainstaluj model głębi** w panelu dodatku.

3. **Najpierw zbuduj siatkę głębi**  
   Znaczy to, że próbujesz wykryć ściany, zanim powstała siatka głębi. Użyj przycisku **Zrób wszystko** lub wejdź w sekcję **Zaawansowane > Siatka głębi** i kliknij **Zbuduj siatkę głębi**.

4. **Najpierw dopasuj kamerę (Śledź i dopasuj)**  
   Znaczy to, że ścieżka kamery nie została jeszcze obliczona. Uruchom proces śledzenia i dopasowywania kamery przed budowaniem głębi.

5. **Klip nie ma czytelnych klatek**  
   Znaczy to, że wybrany materiał wideo nie pozwala na odczytanie klatek przez silnik przetwarzania. Sprawdź, czy ścieżka do pliku wideo jest poprawna i czy plik nie jest uszkodzony.

6. **Nie znaleziono wystarczającej liczby punktów do śledzenia w materiale**  
   Znaczy to, że na filmie jest zbyt mało wyraźnych szczegółów lub oświetlenie jest za słabe. Nagraj film w jaśniejszym otoczeniu z większą liczbą widocznych faktur i punktów odniesienia.

7. **Błąd dopasowania kamery**  
   Znaczy to, że algorytm nie mógł poprawnie wyznaczyć ruchu kamery z punktów. Spróbuj nagrać film, idąc płynnie w bok (nie tylko obracając telefon w miejscu), aby uzyskać odpowiednią paralaksę.

8. **Pozostało tylko X użytecznych ścieżek, potrzeba co najmniej Y**  
   Znaczy to, że podczas oczyszczania danych odrzucono zbyt wiele punktów z dużym błędem. Nagraj stabilniejszy film w lepszym świetle.

9. **Dostęp online jest wyłączony: włącz go w Preferencje > System > Sieć**  
   Znaczy to, że Blender blokuje pobieranie modelu głębi z internetu. Wejdź w **Edit > Preferences > System** i zaznacz opcję **Allow Online Access** (Zezwalaj na dostęp online).

10. **Siatka głębi wyszła pusta**  
    Znaczy to, że proces szacowania głębi nie zwrócił żadnych danych geometrycznych. Spróbuj zbudować siatkę głębi jeszcze raz, a gdy to nie pomoże, użyj jaśniejszego i dłuższego filmu.

11. **Siatka głębi jest w trybie edycji: najpierw przełącz ją w tryb obiektu**  
    Znaczy to, że obiekt siatki głębi jest aktualnie edytowany na poziomie siatki. Wróć do trybu obiektowego w Blenderze (klawiszem `Tab`), a następnie powtórz operację.

12. **Nie znaleziono podłogi, sufitu ani ścian w siatce głębi**  
    Znaczy to, że algorytm nie zdołał wydzielić płaszczyzn pokoju z gotowej siatki głębi. Zwiększ czułość (suwak **Czułość** w sekcji **Ściany**), aby znaleźć więcej ścian.

## To nie błąd, tylko informacja

1. **Błąd ... px: dalsze odrzucanie punktów osłabiłoby wynik**  
   Oznacza to, że algorytm przestał odrzucać niedokładne punkty, ponieważ dalsze ich usuwanie pogorszyłoby jakość dopasowania kamery. Warto obejrzeć te miejsca w filmie, ponieważ mogą zawierać szybkie ruchy lub zamglenia.

2. **Słabsze klatki: ...**  
   Oznacza to, że niektóre klatki miały mniej stabilne punkty lub gorsze dopasowanie w procesie śledzenia. Warto obejrzeć te miejsca w filmie, aby sprawdzić, czy nie wystąpiło tam szarpnięcie kamery lub odbicie światła.

3. **uzupełniono rozmyte klatki: ...**  
   Oznacza to, że szybki ruch kamery rozmył niektóre klatki, ale system pomyślnie połączył je z sąsiednimi obrazami. Warto obejrzeć te miejsca w filmie, aby upewnić się, że przejście wygląda naturalnie.

4. **uzupełniono niepewne klatki: ...**  
   Oznacza to, że w kilku klatkach było mało punktów, a policzona kamera skakała obok toru sąsiednich klatek i dopasowania obrazu nie pokazały, że to ona ma rację. Program pominął te kamery i poprowadził ruch między sąsiadami. Warto obejrzeć te miejsca w filmie, bo obraz i punkty mogą się tam trochę rozjeżdżać. Błąd dopasowania nie obejmuje uzupełnionych klatek; błąd razem z nimi jest w dzienniku.

5. **Nie znaleziono podłogi: zorientowano wg kamery, skala przybliżona**  
   Program ustawił scenę pionowo według kamery, ale nie znalazł podłogi, więc nie zna jej prawdziwej skali. Przyjął umowną odległość kamery od punktów (3 metry), dlatego ściany i przedmioty mogą mieć nieprawdziwe rozmiary. Możesz to poprawić na jeden z dwóch sposobów: nagrać film, na którym widać podłogę — wtedy skala ustawi się automatycznie z typowej wysokości kamery — albo zmienić skalę ręcznie. Zaznacz w Outlinerze lub w widoku 3D pusty obiekt **AutoTrack Root** (to obiekt nadrzędny całej śledzonej sceny) i klawiszem **S** zmień jego skalę, dopasowując rozmiar do znanego przedmiotu. Skala tego obiektu powiększa lub pomniejsza kamerę, chmurę punktów i siatkę głębi razem, a ściany skalują się razem ze sceną.
