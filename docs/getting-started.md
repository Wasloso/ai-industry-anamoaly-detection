# Uruchomienie wstępnej wersji projektu

Wykonuj polecenia w repozytorium `ai-industry-anamoaly-detection`, nie w repozytorium notatek.

## 1. Środowisko i konfiguracje

Potrzebne są Git i [uv](https://docs.astral.sh/uv/). Wersja Pythona 3.12 jest wskazana w `.python-version`. Na Linux i Windows pierwsza instalacja pobiera także duże pakiety CUDA; karta NVIDIA nie jest wymagana do sprawdzenia modeli na CPU.

```bash
git clone https://github.com/Wasloso/ai-industry-anamoaly-detection.git
cd ai-industry-anamoaly-detection
uv sync --locked
uv run --locked defect check-env
uv run --locked defect model check --config configs/mvtec-bottle-patchcore.yaml
uv run --locked defect model check --config configs/mvtec-bottle-padim.yaml
```

Oczekiwane klasy to `Patchcore` i `Padim`. Polecenia wczytują YAML i tworzą modele Anomalib z losowymi wagami, bez dopasowania i pobierania wag ImageNet. `fitted: false` jest prawidłowym wynikiem. Ten etap nie wymaga MVTec AD i nie generuje wyników detekcji.

W konfiguracjach ustawiono wspólny ResNet-18, warstwy `layer2`/`layer3` i rozmiar wejścia 256 × 256. PatchCore ma własne parametry coresetu i sąsiadów, a PaDiM liczbę modelowanych cech. `src/defect_detection/models/anomalib_models.py` ustawia wspólne skalowanie i normalizację; nie należy normalizować obrazów drugi raz w loaderze.

```bash
uv run --locked pytest -q
uv run --locked ruff check .
```

## 2. Opcjonalne sprawdzenie danych

Pobierz archiwum `Bottle` z [oficjalnej strony MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads). Oczekiwany układ:

```text
data/mvtec_ad/bottle/
  train/good/*.png
  test/good/*.png
  test/<typ_wady>/*.png
  ground_truth/<typ_wady>/*_mask.png
```

```bash
uv run --locked defect data validate --config configs/mvtec-bottle.yaml
uv run --locked defect data preview --config configs/mvtec-bottle.yaml
```

Pierwsze polecenie zapisuje manifest i wypisuje podziały danych, drugie tworzy `artifacts/preview.png`. To podgląd danych referencyjnych. Dane, cache, modele i wyniki nie są dostarczane przez Git. Ścieżki w YAML są względne wobec pliku konfiguracji.

Zmiana danych lub ustawień podziału wymaga nowego pliku `manifest`. Te same podziały obowiązują dla obu metod.

## 3. Dopasowanie i zapis surowych wyników

```bash
uv run --locked defect model fit --config configs/mvtec-bottle-patchcore.yaml --artifact artifacts/patchcore-bottle
uv run --locked defect model fit --config configs/mvtec-bottle-padim.yaml --artifact artifacts/padim-bottle
uv run --locked defect model score --artifact artifacts/patchcore-bottle --input data/mvtec_ad/bottle/test/good/000.png --output artifacts/patchcore-example
```

Dopasowanie pobiera wagi ekstraktora przy pierwszym uruchomieniu i używa wyłącznie części `train`. Użyj `--device cpu`, aby wymusić CPU. Katalog artefaktu zawiera zapisany stan modelu, metadane i manifest. Przy kolejnym uruchomieniu wystarczy wskazać zapisany artefakt i jedno zdjęcie lub katalog zdjęć. Można podać także zdjęcia innego produktu, a `source_category` w `results.json` zawsze wskazuje kategorię dopasowania. `score` zapisuje surowy wynik obrazu i mapę `.npy` w oryginalnym rozmiarze.

### Dobór hiperparametrów przed dopasowaniem

```bash
uv run --locked defect data validate --config configs/mvtec-bottle.yaml
uv run --locked defect model search --config configs/mvtec-bottle-patchcore.yaml \
  --grid configs/search-patchcore.yaml --output artifacts/search-bottle-patchcore
uv run --locked defect model search --config configs/mvtec-bottle-padim.yaml \
  --grid configs/search-padim.yaml --output artifacts/search-bottle-padim
uv run --locked defect model fit --config artifacts/search-bottle-patchcore/best.yaml \
  --artifact artifacts/patchcore-bottle-tuned
uv run --locked defect model fit --config artifacts/search-bottle-padim/best.yaml \
  --artifact artifacts/padim-bottle-tuned
```

Siatka YAML zawiera listy wartości. Dla PatchCore można zmieniać udział
coresetu i liczbę sąsiadów, a dla PaDiM liczbę cech. Polecenie sprawdza
wszystkie kombinacje dla jednej kategorii i metody. Ustawienia spoza
siatki pochodzą z podanej konfiguracji. Możesz dodać wartości z konfiguracji
bazowej, aby uwzględnić je w porównaniu. Na CPU większe siatki wymagają
więcej czasu, ponieważ dla każdej kombinacji model jest dopasowywany od nowa.

Każdy wariant jest dopasowany na `train` i ocenia te same normalne obrazy z
`validation` oraz ich kopie z lokalnie zmienionym kontrastem. Przestrzeń
zmiany daje syntetyczną maskę. O wyborze decyduje AUROC obrazu, przy remisie
AP pikselowa, a przy kolejnym remisie kolejność siatki. `trials.csv` i
`results.json` zapisują wyniki wszystkich prób i wybrany wariant. Zachowaj
`best.yaml` razem z zapisanym obok `data.yaml`.

Wyniki na syntetycznej walidacji służą do strojenia. Po użyciu `best.yaml`
skalibruj nowy artefakt na `calibration`, a jakość dla rzeczywistych wad
zmierz osobno poleceniem `defect benchmark`.

## 4. Kalibracja i wizualizacje

```bash
uv run --locked defect model calibrate --artifact artifacts/patchcore-bottle --config configs/mvtec-bottle.yaml
uv run --locked defect model calibrate --artifact artifacts/padim-bottle --config configs/mvtec-bottle.yaml
uv run --locked defect model predict --artifact artifacts/patchcore-bottle --input data/mvtec_ad/bottle/test/broken_large/000.png --output artifacts/patchcore-bottle-example
uv run --locked defect model predict --artifact artifacts/padim-bottle --input data/mvtec_ad/bottle/test/broken_large/000.png --output artifacts/padim-bottle-example
```

Kalibracja używa poprawnych obrazów z wydzielonej części `calibration`. Zapisuje progi w `calibration.json` obok modelu. Domyślne poziomy 5% i 0,5% wyznaczają odpowiednio kwantyle wyników obrazów i pikseli na danych kalibracyjnych. Do kolejnego wariantu eksperymentu użyj osobnego katalogu artefaktu, aby zachować poprzednie progi.

`predict` dodaje do surowych wyników decyzję na poziomie obrazu i obrazy PNG z maską, mapą kolorów oraz nakładką. Polecenie działa również na zdjęciach spoza MVTec AD. W badaniu transferu użyj tej samej kalibracji z kategorii źródłowej.

Dla kapsułek umieść archiwum kategorii `Capsule` w tym samym układzie pod `data/mvtec_ad/capsule/`. Użyj `configs/mvtec-capsule-patchcore.yaml` oraz `configs/mvtec-capsule-padim.yaml` do dopasowania i `configs/mvtec-capsule.yaml` do kalibracji. Dla każdej pary kategorii i metody wybierz osobny katalog artefaktu. Przy zwykłej analizie użyj artefaktu odpowiadającego kategorii zdjęć.

## 5. Benchmark wielu kategorii

```bash
uv run --locked defect benchmark --root data/mvtec_ad \
  --artifact artifacts/patchcore-bottle --artifact artifacts/padim-bottle \
  --artifact artifacts/patchcore-capsule --artifact artifacts/padim-capsule \
  --device cpu --output artifacts/benchmark
```

Podaj po jednym skalibrowanym artefakcie PatchCore i PaDiM dla każdej kategorii.
Polecenie odczytuje kategorię z artefaktów i sprawdza zgodność zapisanych podziałów
z lokalnym zbiorem. Dla kolejnego produktu przygotuj jego plik danych, wskaż go
w obu konfiguracjach metod, dopasuj i skalibruj modele, a następnie dodaj ich
ścieżki przez `--artifact`. Katalog wejściowy ma taki sam układ MVTec AD dla każdej
kategorii.

- `categories.csv` zawiera metryki dla każdej pary kategorii i metody, w tym precyzję, czułość i F1 obrazu.
- `aggregate.csv` zawiera średnie z równą wagą kategorii oraz sumy decyzji i wskaźniki mikro, w tym F1.
- `predictions.csv` zawiera wyniki poszczególnych zdjęć.
- `results.json` zawiera metryki, protokół i dane o artefaktach oraz kalibracji.
- `examples/` zawiera oryginał, maskę referencyjną, mapę i nakładkę dla pierwszego
  obrazu poprawnego, wadliwego i pierwszego błędu decyzji, jeśli wystąpił.

Metryki pikselowe liczymy w rozdzielczości wejścia modelu, z maskami
przeskalowanymi metodą najbliższego sąsiada. AU-PRO jest znormalizowane na
zakresie FPR od 0 do 0,30. Ranking liczymy osobno w każdej kategorii.
Średnia makro daje każdej kategorii jedną wagę. Wskaźniki mikro powstają
z sum decyzji podejmowanych przy zapisanych progach.

### Łączenie wyników do tabel i wykresów

```bash
uv run --locked defect benchmark-aggregate \
  --input artifacts/benchmark-baseline-20261119/results.json \
  --input artifacts/benchmark-expansion-20261119/results.json \
  --output artifacts/benchmark-five-categories
```

`results.json` jest wersjonowanym wynikiem dostępnym w Pythonie przez
`BenchmarkResult.load(path)` z modułu `defect_detection.benchmark_result`.
Starsze wyniki są odczytywane, a brakujące F1 jest obliczane z ich zapisanych
liczników TP, FP i FN. Polecenie łączy rozłączne kategorie z tym samym
zapisanym protokołem i przelicza agregaty z wierszy kategorii. Wykresy mogą
korzystać z `categories.csv` lub `aggregate.csv`. Pole `source_results`
w połączonym JSON wskazuje wyniki źródłowe z predykcjami i nakładkami.

### Pomiar pamięci i czasu predykcji

```bash
uv run --locked defect profile --root data/mvtec_ad \
  --artifact artifacts/patchcore-bottle --artifact artifacts/padim-bottle \
  --artifact artifacts/patchcore-capsule --artifact artifacts/padim-capsule \
  --device cpu --output artifacts/benchmark-resources
```

Podaj te same artefakty co w benchmarku jakości. Każda para kategorii i
metody działa w świeżym procesie. Pomiar obejmuje trzy predykcje rozgrzewkowe,
a następnie cały podział testowy z partią jednego obrazu.

- `prediction_ms` obejmuje przetwarzanie gotowego tensora, model i zwrot wyniku.
- `image_to_prediction_ms` obejmuje również odczyt i skalowanie zdjęcia. Oba
  pomiary pomijają rysowanie i zapis wizualizacji.
- `rss_peak_mib` to maksymalna pamięć procesu w RAM wraz z bibliotekami i
  modelem. `checkpoint_mib` podaje rozmiar pliku. Na CUDA dodatkowe pola
  zapisują szczytową pamięć zajętą przez tensory i zarezerwowaną przez
  alokator PyTorch po rozgrzewce.

`resources.csv` zawiera p50, p95 i szczytową pamięć. `timings.csv` zawiera
pomiary dla poszczególnych zdjęć, a `results.json` zapisuje sprzęt, protokół
i dane o artefaktach. Porównuj pomiary z tego samego urządzenia.

### Sekwencyjny benchmark całego zbioru

W Linux lub WSL, po przygotowaniu obrazów i konfiguracji danych wszystkich
kategorii, uruchom:

```bash
uv run --locked python scripts/benchmark_campaign.py \
  --output artifacts/benchmark-all --device cpu --min-free-gib 6
```

Skrypt dopasowuje i kalibruje obie metody, mierzy jakość i zasoby oraz zapisuje
zestawienia obrazów dla jednej kategorii naraz. Każde polecenie kończy proces
przed następnym krokiem. Po weryfikacji eksportu skrypt usuwa własne modele
i pliki tymczasowe danej kategorii. Na WSL sprawdza także wolne miejsce na
`/mnt/c` i zatrzymuje pracę przed przekroczeniem rezerwy.

Stan pracy zapisuje `status.json`. Ponowne uruchomienie tej samej komendy
wznawia pracę w tym samym katalogu. `summary/` zawiera wyniki opublikowanych
kategorii, decyzje dla obrazów, czasy i wyniki zużycia pamięci.
`categories/<kategoria>/report-images/` zawiera wspólny przykład poprawny,
przykład dobrze wykrytej wady i przykład błędu detekcji, jeśli się pojawił.
Plik `examples.json` zachowuje nazwy zdjęć i decyzje użyte do rysunków.

## 6. Wcześniejszy eksperyment

Starszy własny PatchCore pozostaje dostępny oddzielnie:

```bash
uv run --locked defect native train --config experiments/configs/mvtec-bottle-native.yaml --run-id native-example-001
uv run --locked defect native calibrate --artifact artifacts/native-example-001 --config configs/mvtec-bottle.yaml
uv run --locked defect native predict --artifact artifacts/native-example-001 --input data/mvtec_ad/bottle/test/broken_large/000.png --output artifacts/native-example-prediction-001
```

Ten eksperyment wymaga danych i przy pierwszym dopasowaniu może pobrać wagi ResNet. Wybieraj nowe nazwy modeli i katalogów wynikowych. Polecenia `defect model` używają formatu 3. Starsze eksperymenty mają osobne formaty 1 i 2.

## 7. Kolejne etapy

Benchmark można rozszerzyć o kolejne kategorie przez dodanie par artefaktów.
Aplikacja Streamlit wykorzysta tę samą ścieżkę analizy i doda wybór kategorii,
widok porównania oraz eksport.

Zakres i kolejność opisuje [roadmapa](implementation-roadmap.md). Projekt nie obejmuje strumieniowania, symulacji zdarzeń ani osobnego serwera API.
