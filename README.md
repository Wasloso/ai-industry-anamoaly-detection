# Wykrywanie defektów produktów na obrazach

Projekt na przedmiot **Algorytmy sztucznej inteligencji w Przemyśle 4.0**.

Porównujemy PatchCore i PaDiM z biblioteki Anomalib. Każdą metodę dopasowujemy
i kalibrujemy osobno dla każdej kategorii produktu. W aplikacji Streamlit
użytkownik wybierze kategorię oraz obrazy, uruchomi analizę i pobierze wyniki
oraz wizualizacje.

## Obecny etap

- Zależności Anomalib, PyTorch i Streamlit oraz lockfile.
- Konfiguracje obu modeli i wspólnego przygotowania obrazów.
- Sprawdzenie konstrukcji modeli bez uczenia i pobierania wag.
- Loader MVTec AD, trwały podział danych i podgląd obrazów/masek.
- Dopasowanie, zapis i ponowny odczyt obu modeli oraz scoring zdjęć z zapisem surowych map.
- Polecenie `defect model search` dobiera parametry na walidacji i eksportuje `best.yaml`.
- Kalibracja progów, decyzje dla nowych zdjęć oraz zapis masek, map kolorów i nakładek.
- Polecenie `defect benchmark` ocenia pary modeli na podziałach testowych i eksportuje
  wyniki dla kategorii, średnie makro i decyzje dla poszczególnych obrazów.
- Polecenie `defect benchmark-aggregate` scala wyniki kategorii do wspólnych
  tabel, w tym precyzję, czułość i F1.
- Polecenie `defect profile` mierzy czas predykcji i szczytową pamięć osobno dla każdego modelu.

Kolejne kroki obejmują rozszerzenie benchmarku o nowe kategorie, eksperymenty
transferu i aplikację z eksportem.
Wcześniejszy własny PatchCore pozostał jako eksperyment.

## Uruchomienie

Potrzebne są Python 3.12 i [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run --locked defect check-env
uv run --locked defect model check --config configs/mvtec-bottle-patchcore.yaml
uv run --locked defect model check --config configs/mvtec-bottle-padim.yaml
uv run --locked pytest -q
uv run --locked ruff check .
```

Sprawdzenie modeli nie wymaga danych i używa losowych wag. Wypisuje
`pretrained_weights: false` i `fitted: false`; nie jest oceną jakości.
PyTorch jest przypięty do wersji CUDA 12.6 na Linux i Windows i działa również
na CPU. Pierwsza instalacja może pobrać kilka GB zależności.

## Konfiguracje

| Plik | Zastosowanie |
| --- | --- |
| `configs/mvtec-bottle.yaml` | Ścieżki danych, rozmiar 256 × 256, podziały i seed |
| `configs/mvtec-bottle-patchcore.yaml` | ResNet-18, warstwy 2/3, coreset 1%, 9 sąsiadów |
| `configs/mvtec-bottle-padim.yaml` | ResNet-18, warstwy 2/3, 100 cech do modelowania rozkładu |

Dla kapsułek używamy analogicznych plików `configs/mvtec-capsule*.yaml`.
Każda kategoria ma własny manifest, modele i progi.

Oba modele korzystają ze skalowania bez wycinania środka i normalizacji ImageNet.
`defect model fit` używa wstępnie wytrenowanego ekstraktora. `defect model score`
wczytuje zapisany stan i generuje surowe wyniki. `defect model calibrate`
wyznacza progi na wydzielonych poprawnych obrazach, a `defect model predict`
używa tych progów i generuje wizualizacje.

## Dane i dalsza praca

Instrukcja pobrania MVTec AD i sprawdzenia loadera znajduje się w
[getting started](docs/getting-started.md). Dane, wytrenowane modele, cache
i wyniki pozostają poza Git. Ścieżki w YAML są liczone względem pliku konfiguracji.

Kolejność prac i zakres prostej aplikacji opisuje [roadmapa](docs/implementation-roadmap.md).
Wcześniejsze próby są opisane w [experiments](experiments/README.md).
