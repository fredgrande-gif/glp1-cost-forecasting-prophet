"""Wiederverwendbare Hilfsfunktionen für die GLP-1-RA Datenanalyse und Zeitreihenprognose.

Dieses Modul kapselt wiederkehrende Arbeitsschritte (Datenaufbereitung,
Qualitätsprüfungen, Prophet-Formatierung und Prognose-Evaluierung), damit
beide Notebooks (EDA & Time Series Analysis) konsistent und ohne Code-Duplikation
arbeiten.
"""

import math
from typing import Dict, Tuple

import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)


def load_and_prepare_data(
    filepath: str = "Dataset_GLP-1-RA.xlsx",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Lädt den GLP-1-RA-Datensatz und bereitet ihn für EDA und Zeitreihenanalyse auf.

    Schritte:
    - Einlesen der Excel-Datei
    - Normierung der PZN auf 8-stellige Strings (Wiederherstellung führender Nullen)
    - Bewusster Erhalt fachlich valider Zeilen-Duplikate (anonymisierte Kassen)
    - Erzeugung der Monats-Periodenspalte `Monat_Jahr`
    - Pivotierung auf Monatsebene je Präparat (in Mio. EUR) sowie Gesamtmarktsumme

    Args:
        filepath: Pfad zur Excel-Datei mit den Verordnungsdaten.

    Returns:
        Tuple bestehend aus:
        - df: Bereinigter Rohdatensatz inkl. `Monat_Jahr`
        - df_pivot: Monatliche Kosten je Präparat in Mio. EUR
        - df_total: Monatliche Gesamtkosten über alle Präparate in Mio. EUR
    """
    df = pd.read_excel(filepath)

    # Führende Nullen bei 7-stellig eingelesenen PZNs wiederherstellen
    df["PZN"] = df["PZN"].astype(str).str.zfill(8)

    # Zeitspalte auf Monatsebene erzeugen
    df["Monat_Jahr"] = pd.to_datetime(
        dict(
            year=df["_ABGABE_DATUM_jahr"],
            month=df["_ABGABE_DATUM_monat"],
            day=1,
        )
    ).dt.to_period("M")

    # Pivotieren & in Mio. EUR skalieren
    df_pivot = (
        df.pivot_table(
            index="Monat_Jahr",
            columns="Handelsname",
            values="Einzelbrutto",
            aggfunc="sum",
        )
        / 1_000_000
    )

    df_total = df_pivot.sum(axis=1)
    return df, df_pivot, df_total


def run_data_quality_checks(df: pd.DataFrame, df_pivot: pd.DataFrame) -> Dict[str, object]:
    """Führt systematische Plausibilitäts- und Vollständigkeitsprüfungen durch.

    Args:
        df: Rohdatensatz nach `load_and_prepare_data`.
        df_pivot: Pivotierte Monatskosten je Präparat.

    Returns:
        Dictionary mit zentralen Prüfergebnissen (u. a. fehlende Werte,
        Werte <= 0, Duplikatanzahl, zeitliche Vollständigkeit).
    """
    n_missing = int(df.isna().sum().sum())
    n_non_positive = int((df["Einzelbrutto"] <= 0).sum())
    assert n_non_positive == 0, f"Achtung: {n_non_positive} Werte <= 0 bei Einzelbrutto gefunden!"

    n_duplicates = int(df.duplicated().sum())
    completeness = pd.DataFrame(
        {
            "Erster Monat": df_pivot.apply(lambda s: s.first_valid_index()),
            "Letzter Monat": df_pivot.apply(lambda s: s.last_valid_index()),
            "Vorhandene Monate": df_pivot.notna().sum(),
            "Fehlende Monate": df_pivot.isna().sum(),
        }
    )

    return {
        "n_rows": len(df),
        "n_missing": n_missing,
        "n_non_positive": n_non_positive,
        "min_einzelbrutto": float(df["Einzelbrutto"].min()),
        "max_einzelbrutto": float(df["Einzelbrutto"].max()),
        "n_duplicates": n_duplicates,
        "dup_share_pct": n_duplicates / len(df) * 100,
        "years": sorted(df["_ABGABE_DATUM_jahr"].unique().tolist()),
        "months": sorted(df["_ABGABE_DATUM_monat"].unique().tolist()),
        "n_months_total": len(df_pivot),
        "completeness": completeness,
    }


def prepare_prophet_dataframe(df_total: pd.Series) -> pd.DataFrame:
    """Formatiert eine monatliche Gesamtkosten-Zeitreihe für Meta Prophet.

    Setzt die Spaltennamen auf `ds` (Monatsende, auf 00:00:00 normiert) und `y`,
    sortiert chronologisch und stellt eine lückenlose Monatsend-Frequenz (`ME`) sicher.

    Args:
        df_total: Monatliche Gesamtkosten mit `PeriodIndex` (`M`).

    Returns:
        DataFrame mit den Spalten `ds` und `y`.
    """
    df_prophet = df_total.reset_index()
    df_prophet.columns = ["ds", "y"]
    df_prophet["ds"] = df_prophet["ds"].dt.to_timestamp(how="end").dt.normalize()

    df_prophet = (
        df_prophet.sort_values("ds")
        .set_index("ds")
        .asfreq("ME")
        .reset_index()
    )
    return df_prophet


def evaluate_forecast(y_true, y_pred) -> Dict[str, float]:
    """Berechnet RMSE, MAE und MAPE (%) für eine Zeitreihenprognose.

    Args:
        y_true: Tatsächliche Beobachtungswerte.
        y_pred: Prognostizierte Werte.

    Returns:
        Dictionary mit den Metriken `RMSE`, `MAE` und `MAPE (%)`.
    """
    return {
        "RMSE": math.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE (%)": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
    }
