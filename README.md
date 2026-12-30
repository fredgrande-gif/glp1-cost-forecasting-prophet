# Zeitreihenanalyse & Kostenprognose im GLP-1-RA-Markt (2023–2026)

Datenanalyse- und Machine-Learning-Projekt zur Untersuchung und Prognose der monatlichen sowie jährlichen Arzneimittelausgaben gesetzlicher Krankenkassen für **GLP-1-Rezeptoragonisten** (`Mounjaro`, `Ozempic`, `Trulicity`, `Victoza`) mit **Meta Prophet**.

---

## Forschungsfrage

> *Wie entwickeln sich die monatlichen und jährlichen Gesamtkosten für GLP-1-Rezeptoragonisten im Jahr 2026 auf Basis der historischen Verordnungsdaten (2023–2025), und lässt sich die Prognosegüte durch eine systematische Zeitreihen-Kreuzvalidierung sowie Modellstabilisierung gegenüber einem einfachen Benchmark signifikant verbessern?*

---

## Projektstruktur

```text
Optimierung ML/
├── README.md                                  # Projektübersicht & Setup-Anleitung
├── Bericht_Zeitreihenanalyse_CRISP-DM.docx    # Kompaktbericht nach CRISP-DM
├── Gutachten DBU.pdf                          # Ursprüngliches Bewertungsgutachten
└── Notebooks etc./
    ├── utils.py                               # Gekapselte Hilfsfunktionen (Daten, Checks, Metriken)
    ├── EDA.ipynb                              # Explorative Datenanalyse, Datenqualität & Ausreißer
    ├── Time Series Analysis.ipynb             # Prophet-Modellierung, Rolling-Origin-CV & Forecast 2026
    ├── Time_Series_Cross_Validation_Beispiel.ipynb  # Separates Lern-Notebook zur Zeitreihen-CV
    ├── requirements_clean.txt                 # Plattformunabhängige Projekt-Abhängigkeiten (macOS/Linux)
    ├── requirements.txt                       # Ursprünglicher pip-freeze-Export (Linux)
    └── Dataset_GLP-1-RA.xlsx                  # Datengrundlage (lokal im Ordner ablegen)
```

---

## Setup & Reproduzierbarkeit (macOS & Linux)

Getestet mit **Python 3.10–3.12** (aktuell `.venv` mit Python 3.12.10 auf macOS).

```bash
# 1. Virtuelle Umgebung im Projektordner erstellen & aktivieren
python3 -m venv .venv
source .venv/bin/activate

# 2. Bereinigte, plattformunabhängige Pakete installieren
pip install --upgrade pip
pip install -r "Notebooks etc./requirements_clean.txt"

# 3. Jupyter starten (oder .venv als Kernel in VS Code auswählen)
jupyter lab
```

> **Hinweis zu den Daten:** Die Rohdaten (`Dataset_GLP-1-RA.xlsx`) sowie das `Gutachten DBU.pdf` sind aus Datenschutz- bzw. Vertraulichkeitsgründen über `.gitignore` vom Repository ausgeschlossen. Zum lokalen Ausführen der Notebooks muss `Dataset_GLP-1-RA.xlsx` im Ordner `Notebooks etc.` abgelegt werden.

---

## Methodik & Zentrale Ergebnisse

* **Datenqualität & Ausreißer (`EDA.ipynb`):** 28.896 Zeilen (36 Monate, 0 fehlende Werte, 0 Werte `<= 0`). 8.482 exakte Zeilen-Duplikate (29,4 %) entstehen durch anonymisierte Kassen mit identischem Betrag bei gleicher PZN/Monat und werden bewusst beibehalten. Der Juli-2025-Peak (20,40 Mio. EUR) wurde als wiederkehrendes saisonales Muster (vgl. Juli 2024: +18,9 % ggü. 5-Monats-Median) bestätigt.
* **Modelloptimierung (`Time Series Analysis.ipynb`):** Strenger Train/Test-Split nach dem **„Tresor-Prinzip“** (`train`: 2023–2024, `test`: 2025 unberührt), **Rolling-Origin-Cross-Validation (Expanding Window)** ausschließlich auf `train` über 24 Hyperparameter-Kombinationen sowie drei Stabilitäts-Stellschrauben (`yearly_seasonality=3`, `n_changepoints=5`, `seed=42`).
* **Evaluierung auf dem unberührten Testjahr 2025:**
  * **Prophet (CV-optimiert):** `RMSE = 2,15`, `MAE = 2,00`, **`MAPE = 12,27 %`**
  * **Seasonal Naive (Benchmark):** `RMSE = 6,35`, `MAE = 6,12`, **`MAPE = 37,70 %`**
* **Kostenprognose 2026 (finales Modell auf allen 36 Monaten):**
  * **Erwartete Gesamtkosten 2026:** **227,69 Mio. EUR** (`+32,22 Mio. EUR` bzw. `+16,5 %` gegenüber 195,47 Mio. EUR in 2025)
  * **Konservative Bandbreite (80 %-Intervall):** **207,67 bis 249,21 Mio. EUR**
