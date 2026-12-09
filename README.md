# Oznaczanie treningów kolarskich

Narzędzie do Etapu 1 pracy: ręczne oznaczanie odcinków treningu (rozgrzewka, jazda spokojna, tempo, wysiłek intensywny, regeneracja).
Zasady oznaczania opisuje osobny dokument „Instrukcja oznaczania treningów”.
Oznaczenia posłużą jako zbiór referencyjny do uczenia i oceny metod wykrywania interwałów i klasyfikacji wysiłku.

## Instalacja (raz)

Wymagany Python 3.10 lub nowszy.

```bash
cd oznaczanie
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

## Uruchomienie

```bash
streamlit run app.py
```

Aplikacja otworzy się w przeglądarce (zwykle pod adresem http://localhost:8501).

Pliki możesz wgrać przyciskiem w aplikacji albo skopiować do folderu `dane/`.
Żeby najpierw wypróbować narzędzie, skopiuj `przyklad/przyklad_interwaly.fit` do `dane/`.
To syntetyczny trening (5 × 4 min), a nie prawdziwe dane, więc przed oznaczaniem własnych plików usuń go z `dane/` i jego oznaczenia z `oznaczenia/`.

Inne foldery można podać w poleceniu:

```bash
streamlit run app.py -- --dane D:/treningi --oznaczenia D:/treningi/oznaczenia
```

## Skąd wziąć pliki FIT

- **Garmin Connect** (przeglądarka): aktywność → ikona koła zębatego → *Eksportuj oryginał* (plik ZIP z plikiem .fit w środku).
- **Strava**: aktywność → menu „…” → *Eksportuj oryginał*. Plik `.fit.gz` wgrywasz bez rozpakowywania, tak samo jak `.zip` z Garmin Connect. Możesz też pobrać całe archiwum: Ustawienia → Moje konto → *Pobierz lub usuń konto* → *Poproś o archiwum*.
- **Wahoo / Hammerhead / Zwift**: pliki .fit są w aplikacji producenta albo w folderze aktywności.

Obsługiwane są też pliki CSV z kolumnami mocy i czasu, np. eksport z GoldenCheetah (`secs, power, hr, cad, kph, km`).

## Jak oznaczać

1. Wybierz trening z listy po lewej (○ nowy, ◐ w toku, ● gotowe) i wpisz FTP.
2. Przeciągnij po wykresie, żeby zaznaczyć fragment. Kółko myszy przybliża, podwójne kliknięcie oddala.
   Krawędź zaznaczenia bliżej niż 5 s od istniejącej granicy lub okrążenia z licznika przykleja się do niej.
   Jeśli plik ma okrążenia (np. trening strukturalny z MyWhoosh, Zwifta lub TrainerRoad zapisuje każdy krok jako okrążenie),
   możesz zamiast tego wybrać jedno lub kilka okrążeń z listy pod wykresem.
3. Popraw granice w polach *Początek* i *Koniec*, jeśli trzeba, wybierz klasę i kliknij **Dodaj odcinek**.
   Następny odcinek zaczyna się automatycznie tam, gdzie skończył się poprzedni.
4. Gdy cały trening jest oznaczony, włącz **Oznaczanie zakończone**.

Każda zmiana zapisuje się od razu w `oznaczenia/<nazwa_treningu>.json`.

**Ważne dla rzetelności wyników:** oznaczaj na podstawie wykresu i swojej wiedzy o treningu, a nie wyników któregoś z testowanych algorytmów.
Jeśli oznaczenia powstałyby z podpowiedzi metody progowej, ta metoda wypadłaby w porównaniu sztucznie dobrze.
Z tego powodu narzędzie celowo nie ma automatycznych podpowiedzi.

## Klasy

Lista klas i domyślne FTP (200 W) są w pliku `klasy.json`. Ustal ich definicje przed rozpoczęciem oznaczania i nie zmieniaj ich w trakcie.
Fragmenty, co do których nie masz pewności, oznacz polem **Niepewne**. Później można je pominąć albo przeanalizować osobno.

## Eksport

Przycisk **Przygotuj eksport** w panelu bocznym tworzy w folderze `eksport/` dwa pliki:

| Plik | Zawartość | Do czego |
|---|---|---|
| `odcinki.csv` | jeden wiersz na odcinek: trening, początek, koniec, klasa, `interwal` (tempo lub wysiłek intensywny), czas, moc śr./maks., NP, % FTP, tętno, kadencja | statystyki zbioru, ocena wykrywania interwałów |
| `dane_1hz_z_klasami.csv` | dane sekunda po sekundzie z kolumną `klasa` (puste = nieoznaczone), domyślnie tylko treningi „gotowe” | uczenie modeli w Etapie 3 |

## Struktura

```
app.py            uruchamia aplikację (menu stron)
wykresy.py        wspólne elementy wykresów (profil z gradientem mocy)
profil.py         wstępny profil terenowy: podjazdy, krzywe mocy wg terenu, moc wg nachylenia i tętna
model_fizyczny.py model moc → prędkość → czas (grawitacja, toczenie, opór powietrza)
licznik.py        plan jako plik treningu FIT dla licznika (kroki po dystansie z przedziałem mocy)
trasa.py          trasa z GPX, plan mocy na zadany czas (stała moc i plan zmienny), dopasowanie przejazdu do trasy
strony/           strony aplikacji: Plan trasy, Porównanie z planem (test „w przód”), Analiza treningu, Plan treningowy
                  (oznaczanie.py: dawne narzędzie do oznaczania, poza menu)
analiza.py        analizy treningów: NP, IF, TSS, strefy, wysiłki, CTL/ATL/TSB, FTP w czasie, mocne strony
narzedzia/        skrypty: walidacja na podjazdach (walidacja_modelu.py) i całych jazdach (walidacja_jazd.py), zbieranie wyników testów (zbierz_testy.py)
data_io.py        wczytywanie FIT/CSV, siatka 1 Hz, obsługa pauz
labels.py         odcinki, zapis JSON, statystyki, eksport
klasy.json        lista klas
przyklad/         syntetyczny trening do wypróbowania + skrypt, który go tworzy
tests/            testy (python -m pytest tests)
```

## Szczegóły przygotowania danych

- Czas liczony jest w sekundach od pierwszej próbki w pliku, razem z pauzami.
- Próbki z tej samej sekundy są uśredniane. Dziury do 5 s są interpolowane, dłuższe (postój, auto-pauza) zostają jako braki z flagą `gap`.
- Wygładzanie w panelu bocznym zmienia tylko wykres. Statystyki i eksport używają surowych danych 1 Hz.
- Odcinek obejmuje przedział [początek, koniec), czyli bez sekundy końcowej, więc sąsiednie odcinki się nie nakładają.

## Profil terenowy

```bash
python profil.py ścieżka/do/folderu_z_jazdami --wyjscie wyniki_profil
```

Liczy z jazd z miernikiem mocy: nachylenie (z wysokości i dystansu), podjazdy (≥ 3%, ≥ 400 m, ≥ 20 m przewyższenia),
krzywą mocy osobno dla podjazdów i płaskiego, moc i kadencję wg nachylenia oraz moc przy tym samym tętnie.
Wyniki trafiają do `profil.json` i plików CSV w folderze wyjściowym. Używaj tylko jazd na zewnątrz – wysokość z trenażera jest wirtualna.

## Model fizyczny i jego walidacja

```bash
python narzedzia/walidacja_modelu.py folder_z_jazdami_na_zewnątrz wyniki_model 60 259   # waga [kg], FTP [W]
```

Dla podjazdów dłuższych niż 3 min przewiduje czas z średniej mocy i profilu nachylenia, porównuje z czasem faktycznym
i dopasowuje jeden współczynnik mocy metodą „zostaw jedną jazdę”. Wyniki: `model.json`, `podjazdy_model.csv`.

## Planer mocy na trasie

Po `streamlit run app.py` w menu po lewej jest strona **Plan trasy**. Wgrywasz GPX (musi mieć wysokość), wpisujesz wagę,
FTP, czas docelowy i ewentualnie współczynnik kalibracji miernika. Strona pokazuje profil trasy pokolorowany mocą,
porównanie planu zmiennego ze stałą mocą i tabelę fragmentów do pobrania.

Plan zmienny minimalizuje NP przy zadanym czasie: mocniej tam, gdzie wat daje najwięcej czasu (podjazdy), lżej na zjazdach.
Model nie uwzględnia wiatru ani narastającego zmęczenia.

Walidacja na całych jazdach (ślad GPS jazdy jako trasa, faktyczna moc na każdym odcinku):

```bash
python narzedzia/walidacja_jazd.py folder_z_jazdami_na_zewnątrz 60 0.88
```

## Pliki CSV

Wszystkie pliki CSV są zapisywane dla polskiego Excela: separator `;`, przecinek dziesiętny, kodowanie UTF-8 z BOM.
W Pythonie wczytasz je funkcją `data_io.read_csv_pl`.

## Test planera „w przód”

1. Przed jazdą: strona **Plan trasy** → wgraj GPX, ustaw parametry i czas docelowy → *Zapisz ustawienia planu* (plik `plan_*.json`).
   Nie zmieniaj planu po jeździe.
2. Jedź według planu (najlepiej solo), zapisz przejazd licznikiem.
3. Po jeździe: strona **Porównanie z planem** → wgraj ten sam GPX, plik ustawień i plik przejazdu.
   Strona pokazuje błąd modelu (czas przewidziany z faktycznej mocy wobec czasu rzeczywistego) i odstępstwo od planu.
4. Pobierz *wynik testu (JSON)* do jednego folderu. Po serii testów:

```bash
python narzedzia/zbierz_testy.py folder_z_wynikami --wyjscie testy_w_przod.csv
```

Szczegóły w dokumencie „Protokół testu planera”.

## Plan na liczniku

Przycisk **Trening na licznik (FIT)** w planerze zapisuje plan jako trening: każdy fragment to krok kończący się po
przejechaniu jego dystansu, z przedziałem mocy ±5% (co najmniej ±8 W). Wszystkie kroki razem dają długość trasy.

- **Garmin Edge:** podłącz licznik kablem, skopiuj plik do folderu `Garmin/NewFiles`, odłącz. Na starcie uruchom trasę,
  a potem trening (Trening → Moje treningi). Licznik pokazuje moc docelową i dystans do końca kroku.
- **Wahoo:** treningi trafiają na licznik przez połączone serwisy (np. TrainingPeaks, Intervals.icu). Ręcznie wgrany plik FIT
  może stracić cele mocy, a obsługa kroków po dystansie wymaga sprawdzenia na konkretnym liczniku.
- Trening startuj dokładnie na początku trasy, inaczej kroki przesuną się względem drogi.

## Trasy przykładowe

Planer ma dwie wbudowane trasy (folder `przyklady/`), więc da się go pokazać bez wgrywania plików:
Przełęcz Prababka (45 km, 260 m) i alpejski Etap 20 z metą na Alpe d'Huez (172 km, 5450 m).
Plan zrobiony na trasie przykładowej strona „Porównanie z planem” rozpozna sama, bez wgrywania GPX.

## Aplikacja w internecie (Streamlit Community Cloud)

1. Załóż repozytorium na github.com (najlepiej prywatne) i wrzuć do niego zawartość tego folderu.
   Plik `.gitignore` pilnuje, żeby nie trafiły tam `.venv`, dane treningowe ani oznaczenia.
   Przy wrzucaniu przez przeglądarkę `.gitignore` nie działa: nie przeciągaj folderu `.venv` ani plików z `dane/` i `oznaczenia/`.
2. Na share.streamlit.io: zaloguj się przez GitHub → *Create app* → wybierz repozytorium, gałąź `main`, plik `app.py`.
   W *Advanced settings* wybierz Python 3.12.
3. Po kilku minutach aplikacja działa pod adresem `…streamlit.app`.

Pliki wgrane w aplikacji w chmurze nie są zapisywane na stałe: zapisuj plany i wyniki przyciskami pobierania.

## Analiza treningu

Strona **Analiza treningu** przyjmuje pojedyncze pliki (FIT, .fit.gz, .zip z Garmina, CSV) albo całe archiwum konta
Strava (ZIP z folderem `activities/`): zapisuje z niego wszystkie jazdy rowerowe razem z nazwami. Pliki trafiają do `dane/`.
Ustawienia: FTP, waga i tętno maksymalne (0 = najwyższe zarejestrowane).

- **Pojedynczy trening:** czas, dystans, przewyższenie, NP, IF, TSS, praca w kJ, dryf tętna; wykres mocy, tętna i wysokości;
  czas w strefach mocy (Coggan) i tętna; wykryte wysiłki (≥ 90% FTP przez ≥ 30 s) i sprinty; podjazdy z VAM i W/kg;
  krzywa mocy jazdy na tle najlepszej z 90 dni.
- **Tendencje:** forma, zmęczenie i świeżość (CTL 42 dni, ATL 7 dni, TSB), tygodniowy czas w strefach i TSS,
  FTP szacowane w miesiącach (0,95 × najlepsze 20 min), wydajność tlenowa (NP / tętno), podsumowanie miesięcy, eksport listy jazd.
- **Profil kolarza:** krzywa mocy w W i W/kg (na zewnątrz i trenażer osobno), mocne strony względem FTP,
  profil terenowy z jazd na zewnątrz (moc pod górę i na płaskim, moc i kadencja a nachylenie, moc przy tym samym tętnie).

Wyniki dla każdego pliku są zapisywane w pamięci podręcznej Streamlit, więc duże archiwum liczy się tylko za pierwszym razem
(dla 180 jazd ok. 2–3 minuty). Trenażer jest rozpoznawany z pliku FIT (jazda wirtualna / w pomieszczeniu) albo z typu jazdy w archiwum Stravy.

### Przykładowe treningi

Przycisk **„Wczytaj przykładowe treningi”** w panelu „Analizy treningu” kopiuje do `dane/` dwie jazdy z folderu `przyklady/treningi`:
- `moj_trening_trenazer.csv`: mój trening na trenażerze, 58 min, FTP ok. 200 W,
- `kolega_trening_trenazer.csv`: interwały kolegi na trenażerze, 50 min, FTP 259 W. Dane są zanonimizowane: CSV bez współrzędnych GPS, godzina startu zastąpiona 18:00, bez nazwy z Stravy.

Obie jazdy mają tylko kolumny czas, moc, kadencja, tętno, prędkość, dystans i wysokość. Strona ma jedno pole FTP, więc przy mojej jeździe warto ustawić 200 W, a przy jeździe kolegi 259 W.

## Plan treningowy

Strona **Plan treningowy** łączy planer trasy z analizą treningu. Podajesz trasę, czas docelowy i datę startu, a strona:

1. **Liczy wymagania z modelu trasy** (`plan_treningowy.RouteSolver`). Bisekcją szuka FTP, przy którym optymalny rozkład mocy daje zadany czas. Obowiązują dwa ograniczenia: NP ≤ IF możliwe do utrzymania przez tyle godzin × FTP (`sustainable_if`, np. 6 h → 0,72) oraz moc na odcinku ≤ FTP. W odwrotnym kierunku liczy przewidywany czas dla danego FTP.
2. **Wydaje werdykt.** Porównuje wymagane FTP z realnym przyrostem w dostępnym czasie, w scenariuszach ostrożnym, typowym i optymistycznym. Przyrost zależy od CTL i liczby tygodni (`ftp_gain_scenarios`). Jeśli cel jest nierealny, plan układa się pod realny czas.
3. **Układa plan regułowy.** Fazy: baza → budowa → przygotowanie specjalne → tydzień odpoczynku. Co 4. tydzień jest lżejszy, objętość rośnie o ok. 7% tygodniowo do limitu godzin. Plan zaczyna się testem FTP, drugi test jest na początku budowy. Kluczowe treningi wypadają we wtorki i czwartki, długa jazda w soboty. Na trasie górskiej faza specjalna zawiera długie podjazdy w mocy startowej.
4. **Prognozuje formę** (CTL/ATL/TSB) do dnia startu. Jeśli w „Analizie treningu” są wgrane jazdy, stan wyjściowy bierze się z nich, a strona porównuje wykonany TSS z planem.
5. **Eksportuje treningi** do FIT (kroki czasowe, moc w % FTP), pojedynczo albo cały plan w ZIP z CSV.

### Dopasowanie po każdym treningu

Gdy w „Analizie treningu” są wgrane jazdy z okresu planu, plan przelicza się przy każdym otwarciu strony (`plan_treningowy.adapt_plan`):

- **Dopasowanie jazd do planu:** najpierw jazda z tego samego dnia, potem z dnia obok, jeśli tamtego dnia nic nie było zaplanowane.
- **Ocena treningu:** dla treningu interwałowego najlepsza moc z czasu najważniejszego odcinka (krzywa mocy jazdy) wobec celu. ≥105% → łatwo, ≥97% → zaliczony, ≥92% → z trudem, poniżej → niezaliczony. Jazda krótsza niż 60% planu → częściowo. Wytrzymałość oceniana po czasie.
- **FTP:** po teście 0,95 × najlepsze 20 min. Po mocnej jazdzie spoza testu FTP rośnie, gdy 0,95 × 20 min albo 0,90 × 10 min przekracza obecne FTP o ponad 2%. Wtedy przeliczają się też prognozy czasu i werdykt.
- **Poziom trudności** (jak „progression levels” w TrainerRoad, ale regułowo): łatwo +1,5%, zaliczony +0,5%, z trudem −1%, niezaliczony −3% mocy odcinków głównych kolejnych treningów, w zakresie 92–105%. Po nowym FTP wraca do 100%.
- **Pominięty trening jakościowy** z bieżącego tygodnia przechodzi na najbliższy dzień wytrzymałościowy.
- **Realizacja < 75%** zaplanowanego TSS z 14 dni → limit tygodniowych godzin = 1,2 × faktycznie przejechane. Limit znika, gdy realizacja wraca.
- **Zmęczenie:** TSB < −25 → dwa najbliższe treningi jakościowe zamieniane na lekką jazdę.
- **Forma (CTL/ATL)** liczona z faktycznych jazd, prognoza od dziś z przeliczonego planu.

Wszystkie zmiany są wypisane na stronie z datą i powodem. „Zaawansowane → Licz plan na dzień” pozwala odtworzyć stan planu na wybrany dzień (np. do opisu w pracy).

Ograniczenia: reguły i progi są oparte na typowej praktyce treningowej, a nie wyuczone z danych (TrainerRoad używa modelu ML trenowanego na milionach treningów). Przyrosty FTP w werdykcie to szacunki z literatury, a nie predykcja dla konkretnej osoby.
