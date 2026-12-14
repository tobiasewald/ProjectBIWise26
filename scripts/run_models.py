#!/usr/bin/env python3
"""Laesst die Modelle ueber die Datensaetze laufen.

Random Forest und XGBoost (--modelle rf xgb) sowie die Fundamentmodelle
TabPFN, TabFM, TabDPT und TabICL (--modelle tabpfn tabfm tabdpt tabicl). Pro Datensatz wird mit der Metrik
bewertet, die Kaggle fuer diesen Wettbewerb vorgibt (Spalte 'Metrik' der
Uebersichtstabelle). Bewertet wird per Kreuzvalidierung auf train.csv, weil
die Testlabels bei Kaggle nicht oeffentlich sind.

Wie viele Zeilen benutzt werden, sagt --deckel. Der Name der Variante folgt
daraus und steht in jeder Ergebniszeile:

    --deckel 10000   Variante n10000. Voreinstellung, Hauptauswertung.
    --deckel 20000   Variante n20000. Fuer Messungen am Skalierungsverhalten.
    --deckel 0       Variante voll, alle Zeilen. Nur fuer Wald und Boosting
                     sinnvoll und zeigt, was die Deckelung kostet.

Der Name wird aus der Zahl gebildet, nicht getrennt angegeben. Damit kann in
der Ergebnisdatei keine Zeile stehen, deren Variante etwas anderes behauptet
als die Zeilenzahl, mit der sie gerechnet wurde - und die Auswertung, die
nach Variante filtert, kann zwei Deckelungen nicht versehentlich mischen.

Die Deckelung ist keine technische Grenze, sondern eine methodische
Entscheidung: Alle Modelle sollen dieselbe Datenmenge sehen. Die
Fundamentmodelle lesen ihre Trainingsdaten als Kontext statt daraus zu
lernen; ohne Deckelung wuerde man messen, wie viel Kontext ein Modell
verkraftet, und nicht, wie gut es damit umgeht.

Die Vorverarbeitung ist fuer alle Modelle gleich (Median fuer Zahlen,
Ordinalkodierung fuer Text) und wird je Fold nur auf den Trainingsdaten
angepasst. Sonst vergleicht man Vorverarbeitungen statt Modelle.

Fuer Forschungsfrage 2 gibt es rf_tuned und xgb_tuned. Sie rechnen auf
denselben Folds wie rf und xgb, suchen aber in jedem Fold erst die
Hyperparameter - und zwar nur auf dessen Trainingsteil, nie auf dem
Testteil. Die gewaehlten Parameter landen neben der Ergebnisdatei in
tuning_params.csv. Was genau gesucht wird und warum, steht in
docs/ff2_tuning.md.

Jede fertige Kombination wird sofort angehaengt und beim naechsten Lauf
uebersprungen - eine abgebrochene Colab-Sitzung kostet also nur den
laufenden Datensatz.

    python scripts/run_models.py --only s5e3
    python scripts/run_models.py
    python scripts/run_models.py --modelle tabpfn --laden
    python scripts/run_models.py --deckel 0 --modelle rf
    python scripts/run_models.py --deckel 20000 --modelle tabfm --only s5e1
    python scripts/run_models.py --deckel 50000 --modelle tabicl --only s4e7
    python scripts/run_models.py --modelle rf_tuned xgb_tuned --only s4e8 s5e6
"""

import argparse
import csv
import gc
import json
import os
import platform
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import (
    KFold, RandomizedSearchCV, StratifiedKFold, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from xgboost import XGBClassifier, XGBRegressor

import metrics as mk

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OVERVIEW = ROOT / "metadata" / "playground_overview.csv"
FEATURES = ROOT / "metadata" / "dataset_features.csv"
OUT_FILE = ROOT / "results" / "model_results.csv"

SEED = 42
FOLDS = 5
SUBSAMPLE = 10_000

# Tuning (Forschungsfrage 2). Die Suche laeuft in jedem der FOLDS aeusseren
# Folds getrennt und sieht dabei nur dessen Trainingsteil - siehe
# docs/ff2_tuning.md. Beide Zahlen stehen in modell_version, Zeilen mit
# verschiedenem Budget duerfen nicht gemischt werden.
TUNING_VERSUCHE = 50
TUNING_INNEN = 3

COLUMNS = [
    "slug", "modell", "variante", "aufgabe", "metrik", "metrik_code",
    "richtung", "n_zeilen_genutzt", "n_features", "folds",
    "wert_mittel", "wert_std", "werte_folds",
    "sekunden_fit", "sekunden_gesamt", "status", "hinweis",
    "modell_version", "umgebung", "zeitpunkt",
]

KLASSIFIKATION = {"binaer", "multiklasse"}
MODELLE = ["rf", "xgb", "tabpfn", "tabfm", "tabdpt", "tabicl",
           "rf_tuned", "xgb_tuned"]
GETUNT = {"rf_tuned": "rf", "xgb_tuned": "xgb"}

# TabPFN-Gewichtsstand. Gerechnet wird in jedem Fall lokal; der Unterschied
# liegt nur darin, ob die Gewichte frei heruntergeladen werden duerfen.
#
#   V2     Prior Labs License (Apache 2.0 mit Namensnennung), laedt ohne Konto.
#   V3_5   aktueller Stand. Prior Labs verlangt einmal, dass die Lizenz
#          tabpfn-3-5-license-v1.0 im Konto bestaetigt wird; geprueft wird das
#          ueber die Umgebungsvariable TABPFN_TOKEN (API-Key aus
#          https://ux.priorlabs.ai/account). Die Gewichtsdatei selbst liegt
#          offen auf Hugging Face, ein Konto dort ist nicht noetig.
#
# V3_5 ist der Standard, weil die Checkpoint-Datei ein Datum im Namen traegt
# (tabpfn-v3.5-20260909.safetensors) und der gemessene Stand damit zitierbar
# ist. Umstellbar ueber --tabpfn-version.
TABPFN_VERSION = "V3_5"

# TabPFN weigert sich oberhalb seiner Vortrainingsgrenze zu rechnen:
# _validate_num_samples_and_features wirft TabPFNValidationError, sobald mehr
# Zeilen oder Spalten anliegen als im Pretraining vorkamen (bei v2 sind das
# 10.000 Zeilen, bei v2.5 50.000; ab v3 steht die Zahl im Checkpoint). Das ist
# eine Weigerung des Pakets, keine Grenze der Karte - mit
# ignore_pretraining_limits=True rechnet es weiter.
#
# Nur fuer die Lastmessung (Abschnitt 2 von messungen.ipynb) gedacht. Ergebniszeilen
# aus so einem Lauf stehen ausserhalb der Modellspezifikation und duerfen
# nicht neben den anderen in der Rangtabelle landen; damit das sichtbar
# bleibt, steht der Schalter in modell_version.
TABPFN_GRENZEN_AUS = False

# TabFM laedt seine Gewichte von Hugging Face. Das darf nicht pro Fold neu
# passieren, deshalb einmal pro Aufgabenart hier merken.
_TABFM_GEWICHTE = {}

# Wie viele der 32 Ensemble-Mitglieder gleichzeitig durch das Modell gehen.
# Laut TabFM-Doku:
#
#   batch_size: Number of ensemble members to forward through the model at
#               once. None or 0 means all at once.
#
# Voreingestellt ist 1, also eines nach dem anderen. Auf einer GPU heisst das
# 32 winzige Aufrufe statt eines grossen, und die Karte wartet die meiste Zeit
# auf den naechsten Start. Das ist kein Hyperparameter, sondern dieselbe Art
# Stellschraube wie n_jobs=-1 beim Wald: Gerechnet wird dasselbe, nur anders
# gebuendelt. Die Vorhersagen aendern sich davon nicht.
#
# Hoeher ist schneller, braucht aber mehr Grafikspeicher. Bei
# "CUDA out of memory" mit --tabfm-batch kleiner stellen; die Fehlerzeilen
# gelten nicht als fertig, der naechste Lauf holt die Datensaetze nach.
TABFM_BATCH = 8

# Der Wert, mit dem gerade gerechnet wird. Bei "out of memory" halbiert die
# Hauptschleife ihn fuer diesen einen Datensatz und versucht es nochmal, statt
# ihn aufzugeben - ein Datensatz mit 10.000 Zeilen braucht mehr Speicher je
# Mitglied als einer mit 2.000, und beide stehen in derselben Liste. Welcher
# Wert es am Ende war, steht in modell_version in der Ergebniszeile.
_TABFM_BATCH_JETZT = TABFM_BATCH

# Wie gross die Haeppchen sind, in die TabFM seine Zwischenergebnisse zerlegt.
#
# TabFM schiebt einen ganzen Fold als EINE Folge durch das Modell: 8.000
# Kontextzeilen und 2.000 Testzeilen zusammen. Dabei entstehen Zwischen-
# ergebnisse, die mit Zeilen x Merkmalen wachsen. Das Modell zerlegt die
# deshalb von sich aus - mit festen Groessen, die oben in model.py stehen:
#
#   # Always-on activation-chunk sizes. [...] Chunking is exact (identical
#   # outputs) and a no-op when an input is smaller than the chunk size, and
#   # it costs <1% runtime otherwise, so it is always on.
#   # Sizes are chosen for memory safety on a 40 GB GPU [...]
#   _ROW_CHUNK_SIZE = 4096
#   _FFN_CHUNK_SIZE = 8192
#
# "on a 40 GB GPU" ist der Haken: Auf einer T4 mit 14,56 GiB sind diese
# Groessen zu gross, und genau daran sind am 14.11. 33 Datensaetze
# gescheitert. Die Autoren haben das vorgesehen - im Konstruktor steht "The
# per-block knobs stay settable" - und sie sagen selbst, dass das Zerlegen
# exakt ist und unter 1 % Laufzeit kostet.
#
# Deshalb ist das hier die erste Wahl gegen Speichermangel und --tabfm-batch
# erst die zweite: Kleinere Haeppchen kosten (fast) keine Zeit, ein kleineres
# Buendel schon, weil es die 32 Ensemble-Mitglieder vereinzelt.
#
# 0 heisst: nach der Groesse der Karte waehlen, siehe tabfm_chunk_waehlen.
TABFM_CHUNK = 0

# In welcher Praezision TabFM rechnet.
#
# Laut load()-Doku ist die Pruefsumme in float32 gespeichert, das Modell aber
# "designed to run in bfloat16", und dtype ist "provided for float32
# debugging / quality comparison". Also:
#
#   bfloat16  die vorgesehene Voreinstellung. Tensorkerne dafuer gibt es erst
#             ab Rechenfaehigkeit 8.0; eine T4 (7.5) rechnet es ohne.
#   float32   die Praezision der gespeicherten Pruefsumme, von den Autoren
#             ausdruecklich zum Vergleich angeboten. Genauer als bfloat16,
#             braucht doppelt so viel Speicher, laeuft auf der T4 aber ohne
#             Nachbildung.
#   float16   erwaehnen die Autoren nicht. Nur dafuer hat eine T4 Tensorkerne,
#             aber der Wertebereich ist viel kleiner als bei bfloat16, also
#             kann es ueberlaufen. Nur mit Gegenprobe benutzen.
#
# Anders als die Haeppchengroesse ist das NICHT ergebnisneutral. Die gewaehlte
# Praezision steht deshalb in modell_version in jeder Ergebniszeile.
TABFM_DTYPE = "bfloat16"

# Womit gerade gerechnet wird; wird in modell() gesetzt, sobald die Karte
# bekannt ist, und steht danach in modell_version.
_TABFM_CHUNK_JETZT = 0

# TabDPT laedt seine Gewichte von Hugging Face, wie TabFM, und auch hier darf
# das nicht pro Fold neu passieren: TabDPT liest die Pruefsumme in *jedem*
# Konstruktor neu ein, und bei S4E3 waeren das 35 Aufrufe (7 Zielspalten x 5
# Folds). Gemerkt wird daher der fertige Schaetzer je Aufgabenart. Ihn erneut
# zu fitten ist gefahrlos - fit() ueberschreibt Imputer, Skalierer,
# Kontextzeilen und Klassenzahl vollstaendig.
_TABDPT_SCHAETZER = {}

# Wie viele Durchgaenge TabDPT mittelt. 8 ist die Voreinstellung der
# Bibliothek. Anders als TabFMs batch_size ist das KEINE reine Buendelung,
# sondern die Anzahl der Mitglieder - der Wert aendert also das Ergebnis und
# steht deshalb in modell_version.
TABDPT_ENSEMBLE = 8

# Wie viele Trainingszeilen TabDPT hoechstens in den Kontext nimmt.
# 0 heisst None, und das ist die Voreinstellung der Bibliothek: alle. Aus der
# Doku von predict():
#
#   context_size: Maximum number of train points in the context. Uses all
#                 points if `None`, which can lead to GPU OOMs. Otherwise
#                 reduces context size based on `context_reduction` setting.
#
# Das veroeffentlichte TabDPT-Paper rechnet mit 2048. Wir bleiben bei der
# Voreinstellung, weil die Studie ungetunte Modelle vergleicht - und weil ein
# kleinerer Kontext das Ergebnis aendert, nicht nur die Zeit. Steht deshalb
# ebenfalls in modell_version.
TABDPT_KONTEXT = 0

# Wie viele Testzeilen je Durchgang. 0 heisst None, also die Voreinstellung
# der Bibliothek (laut Quelltext 4096 auf der CPU, 128k auf der GPU). Das ist
# die ergebnisneutrale Stellschraube - dieselbe Rechnung, nur in mehr
# Haeppchen - und damit das, was die Hauptschleife bei Speichermangel
# verkleinert, bevor sie etwas anderes anfasst.
TABDPT_HAEPPCHEN = 0
_TABDPT_HAEPPCHEN_JETZT = TABDPT_HAEPPCHEN

# torch.compile. Voreinstellung der Bibliothek ist True. Das README von
# TabDPT warnt: "If you experience errors caused by torch compile (e.g.,
# InductorError), try updating package versions and system drivers." Falls es
# in einer Colab-Laufzeit klemmt, schaltet --tabdpt-ohne-compile es ab.
TABDPT_COMPILE = True

# TabDPT hat use_flash=True voreingestellt. Das ist keine Kleinigkeit: Der
# Dekorator flash_context in tabdpt/utils.py schraenkt die Attention auf
# FlashAttention ein und schaltet autocast ein -
#
#     bf_support = torch.cuda.get_device_capability()[0] >= 8
#     dtype = torch.bfloat16 if bf_support else torch.float16
#     with (torch.autocast(device_type="cuda", dtype=dtype),
#           sdpa_kernel(SDPBackend.FLASH_ATTENTION)):
#
# - und FlashAttention gibt es erst ab Rechenfaehigkeit 8.0. Auf einer T4
# (7.5) waehlt TabDPT also float16, laesst aber nur einen Kern zu, den es
# dort nicht gibt: "RuntimeError: No available kernel. Aborting execution."
# Die Praezision haengt damit an der Karte, weshalb karte_pruefen() einen
# Lauf unter 8.0 abbricht, statt still etwas anderes zu messen.
TABDPT_FLASH = True

# ---------------------------------------------------------------- TabICL ----
# TabICL braucht keine Huelle: TabICLClassifier und TabICLRegressor sind
# richtige sklearn-Schaetzer (ClassifierMixin, validate_data, LabelEncoder,
# classes_, predict_proba) und passen unmittelbar in eine Pipeline. Auch
# random_state ist mit 42 schon voreingestellt - wir setzen SEED trotzdem
# ausdruecklich, damit der Wert nicht von einer Paketversion abhaengt.
#
# Anders als TabDPT erzwingt TabICL keinen Attention-Kern. In
# tabicl/_model/attention.py:
#
#     if HAS_FLASH_ATTN3 and _use_flash_attn3 and q.is_cuda and ...:
#         ...
#     else:
#         out = F.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p)
#
# Kein sdpa_kernel(...), PyTorch waehlt also selbst. Deshalb laeuft TabICL
# auch auf einer T4, wo TabDPT mit "No available kernel" abbricht.

# Mitglieder des Ensembles, Voreinstellung der Bibliothek. Aendert das
# Ergebnis, steht in modell_version.
TABICL_ENSEMBLE = 8

# Mitglieder je Durchgang. Voreinstellung der Bibliothek ist 8. Wie bei TabFM
# eine reine Buendelung: dieselbe Rechnung, nur in mehr Durchgaengen, also
# ergebnisneutral - und damit das, was bei Speichermangel verkleinert wird.
TABICL_BATCH = 8
_TABICL_BATCH_JETZT = TABICL_BATCH

# Die Gewichtsdatei, die TabICL benutzt. 0/"" heisst: Voreinstellung der
# Bibliothek, das ist "tabicl-classifier-v2-20260212.ckpt" bzw.
# "tabicl-regressor-v2-20260212.ckpt" - also TabICLv2, der Stand aus deren
# Paper. Der Name traegt ein Datum und ist damit zitierbar; modell() merkt
# ihn, damit er in modell_version landet.
_TABICL_CKPT_JETZT = "?"


def tabfm_chunk_waehlen(gib):
    """Haeppchengroesse fuer eine Karte mit gib Gigabyte Speicher.

    Die Voreinstellung 4096 ist laut Quelltext fuer 40 GB gewaehlt. Verkleinert
    im gleichen Verhaeltnis, auf Zweierpotenzen abgerundet. Die Zahl aendert
    das Ergebnis nicht - nur, ob es auf die Karte passt.
    """
    if gib >= 32:
        return 4096
    if gib >= 20:
        return 2048
    return 1024


def tabfm_chunks_setzen(model, zeilen):
    """Setzt die Haeppchengroessen auf dem geladenen Modell.

    Die Konstanten in model.py gelten nur beim Bauen; danach sind es
    gewoehnliche Attribute der Bausteine. Der TabFM-Konstruktor sagt dazu:
    "The per-block knobs stay settable (e.g. to None) for benchmarking."

    ffn bekommt das Doppelte, so wie im Quelltext 4096 zu 8192 steht.
    col_chunk_size bleibt, wie es ist: 16 ist schon klein.

    Gibt zurueck, wie viele Bausteine umgestellt wurden - null waere ein
    stiller Fehlschlag und soll auffallen.
    """
    getroffen = 0
    for teil in model.modules():
        if hasattr(teil, "row_chunk_size"):
            teil.row_chunk_size = zeilen
            getroffen += 1
        if hasattr(teil, "ffn_chunk_size"):
            teil.ffn_chunk_size = zeilen * 2
            getroffen += 1
    return getroffen


def _mit_startwert(bauart, **kwargs):
    """Setzt random_state, wenn das Modell den Parameter kennt.

    Die Fundamentmodelle ziehen Stichproben aus den Kontextzeilen. Ohne
    Startwert waere ein zweiter Lauf nicht derselbe.
    """
    try:
        return bauart(random_state=SEED, **kwargs)
    except TypeError:
        return bauart(**kwargs)


def _paketversion(paket):
    """Installierte Version eines Pakets, ohne sich auf __version__ zu verlassen."""
    try:
        from importlib.metadata import version
        return version(paket)
    except Exception:
        try:
            return getattr(__import__(paket), "__version__", "?")
        except Exception:
            return "?"


class TabDPTHuelle(BaseEstimator):
    """Macht aus TabDPT einen Schaetzer, der in eine sklearn-Pipeline passt.

    Vier Dinge weichen bei TabDPT von allem anderen in diesem Projekt ab.
    Keine dieser Anpassungen ist Tuning - sie stellen nur her, was die
    anderen vier Modelle von sich aus koennen.

    1. Die Schalter sitzen auf predict(), nicht im Konstruktor:

           model.predict(X, n_ensembles=8, context_size=None,
                         batch_size=None, seed=42)

       Eine Pipeline ruft predict(X) aber selbst auf und gibt nichts weiter.
       Die Werte werden deshalb hier gemerkt und beim Aufruf eingesetzt.

    2. seed ist None voreingestellt, das Ensemble also nicht reproduzierbar.
       Hier wird SEED gesetzt - dasselbe, was random_state=SEED bei rf, xgb
       und TabPFN tut.

    3. Wahrscheinlichkeiten mit Ensemble heissen bei TabDPT
       ensemble_predict_proba(). predict_proba() kennt gar kein
       n_ensembles und waere ein einzelner Durchgang, also ein anderes
       Modell als das, das predict() benutzt. Diese Huelle ruft fuer beides
       denselben Weg auf.

    4. fit() besteht per assert auf numpy-Arrays ("X must be a numpy
       array"), y kommt bei uns aber als pandas-Series aus dem Fold.
       Ausserdem gibt predict() bei der Klassifikation Klassen*indizes*
       zurueck, und ein classes_, das die Metriken brauchen, gibt es nicht.
    """

    def __init__(self, schaetzer, aufgabe, n_ensembles=8,
                 context_size=None, batch_size=None, seed=SEED):
        self.schaetzer = schaetzer
        self.aufgabe = aufgabe
        self.n_ensembles = n_ensembles
        self.context_size = context_size
        self.batch_size = batch_size
        self.seed = seed

    def _schalter(self):
        """Was bei jedem Aufruf mitgegeben wird. 0 und None heissen 'Voreinstellung'."""
        aus = {"n_ensembles": self.n_ensembles, "seed": self.seed}
        if self.context_size:
            aus["context_size"] = self.context_size
        if self.batch_size:
            aus["batch_size"] = self.batch_size
        return aus

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        # Woran sklearn erkennt, dass fit() gelaufen ist: irgendein Attribut
        # mit Unterstrich am Ende. Bei der Klassifikation entsteht weiter
        # unten classes_, bei der Regression entstand bisher keines - und
        # dann warnte die Pipeline bei jedem Fold "is not fitted yet",
        # obwohl sie es war. Ab scikit-learn 1.8 waere daraus ein Fehler
        # geworden. n_features_in_ ist dafuer der vorgesehene Name.
        self.n_features_in_ = X.shape[1]
        if self.aufgabe == "regression":
            self.schaetzer.fit(X, y.astype(float))
            return self

        # Die Klassen werden je Fold auf 0..k-1 zusammengeschoben. rechne()
        # kodiert y schon vorher, aber wenn eine seltene Klasse in einem Fold
        # fehlt, entstehen Luecken (etwa 0, 1, 3). TabDPT schneidet die
        # Ausgabe dann auf die ersten num_classes Spalten ab, und Spalte 2
        # waere nicht mehr Klasse 3. return_inverse schliesst die Luecke, und
        # classes_ haelt die Rueckuebersetzung.
        self.classes_, dicht = np.unique(y, return_inverse=True)
        self.schaetzer.fit(X, dicht.astype(int))
        return self

    def predict(self, X):
        aus = self.schaetzer.predict(np.asarray(X, dtype=float), **self._schalter())
        if self.aufgabe == "regression":
            return np.asarray(aus)
        return self.classes_[np.asarray(aus, dtype=int)]

    def predict_proba(self, X):
        return self.schaetzer.ensemble_predict_proba(
            np.asarray(X, dtype=float), **self._schalter())


def modell_version(name):
    """Welcher Gewichtsstand gemessen wurde.

    Bei den Fundamentmodellen entscheidet das ueber das Ergebnis, bei rf und
    xgb steht die Bibliotheksversion schon in umgebung().
    """
    if name in GETUNT:
        # Budget und innere Folds entscheiden mit ueber das Ergebnis: Eine
        # Suche mit 200 Versuchen findet mehr als eine mit 50. Zeilen mit
        # verschiedenen Zahlen duerfen deshalb nicht gemischt werden.
        return "{} getunt zufallssuche {}versuche {}innen".format(
            GETUNT[name], TUNING_VERSUCHE, TUNING_INNEN)
    if name == "tabpfn":
        import tabpfn
        return "tabpfn {} {}{}".format(
            getattr(tabpfn, "__version__", "?"), TABPFN_VERSION,
            " grenzenaus" if TABPFN_GRENZEN_AUS else "")
    if name == "tabfm":
        # Buendel und Haeppchen aendern das Ergebnis nicht, wohl aber die
        # Zeit. Die Praezision aendert es doch - deshalb steht sie hier, und
        # Zeilen mit verschiedener Praezision duerfen nicht gemischt werden.
        return "tabfm v1.0.0 {} batch{} chunk{}".format(
            TABFM_DTYPE, _TABFM_BATCH_JETZT, _TABFM_CHUNK_JETZT or "auto")
    if name == "tabdpt":
        # Die Paketversion ist hier auch die Modellversion: "We currently
        # update the minor version number when a new model version is
        # released, while the patch version number is used for library
        # changes that don't involve changes to the underlying model."
        #
        # ens und kontext aendern das Ergebnis, haeppchen nicht. Zeilen mit
        # verschiedenem ens oder kontext duerfen nicht gemischt werden.
        # flash steht mit drin, weil es ueber autocast die Rechenpraezision
        # bestimmt: mit flash bfloat16, ohne flash float32.
        return "tabdpt {} ens{} kontext{} haeppchen{} flash{}".format(
            _paketversion("tabdpt"), TABDPT_ENSEMBLE,
            TABDPT_KONTEXT or "alle", _TABDPT_HAEPPCHEN_JETZT or "auto",
            "ja" if TABDPT_FLASH else "nein")

    if name == "tabicl":
        # Die Gewichtsdatei steht mit drin, weil sie das Modell ausmacht -
        # dieselbe Paketversion kann verschiedene Checkpoints laden. ens
        # aendert das Ergebnis, batch nicht.
        return "tabicl {} ens{} batch{} {}".format(
            _paketversion("tabicl"), TABICL_ENSEMBLE,
            _TABICL_BATCH_JETZT, _TABICL_CKPT_JETZT)
    return ""


def umgebung():
    """Wo und womit gerechnet wurde.

    Steht in jeder Ergebniszeile, damit nicht unbemerkt Messungen von
    verschiedenen Rechnern in einer Tabelle landen. Die Metrikwerte sind bei
    festem Startwert gleich, die Zeiten nicht - und die Voreinstellungen von
    scikit-learn und XGBoost koennen sich zwischen Versionen aendern.
    """
    try:
        import google.colab  # noqa: F401
        ort = "colab"
    except ImportError:
        ort = platform.system().lower()
    return "{} py{} skl{} xgb{}".format(
        ort, platform.python_version(), sklearn.__version__, xgboost.__version__
    )


def suchraum(name):
    """Der Bereich, in dem gesucht wird - fuer rf und xgb getrennt.

    Bewusst weit gefasst: Die Voreinstellungen von sklearn und XGBoost sollen
    mitten darin liegen und nicht am Rand, sonst waere der gemessene Gewinn
    schon durch die Wahl des Bereichs vorgezeichnet.
    """
    from scipy.stats import loguniform, randint, uniform

    if name == "rf":
        return {
            "n_estimators": randint(100, 1001),
            # None heisst: voll ausbauen, die Voreinstellung von sklearn.
            "max_depth": [None] + list(range(5, 51, 5)),
            "min_samples_split": randint(2, 21),
            "min_samples_leaf": randint(1, 21),
            # sqrt ist die Voreinstellung bei Klassifikation, 1.0 bei
            # Regression - beide stehen mit drin.
            "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7, 0.9, 1.0],
        }
    return {
        "n_estimators": randint(100, 1501),
        "learning_rate": loguniform(0.01, 0.3),
        "max_depth": randint(3, 13),
        "min_child_weight": randint(1, 21),
        "subsample": uniform(0.5, 0.5),
        "colsample_bytree": uniform(0.5, 0.5),
        "reg_lambda": loguniform(1e-3, 10),
        "reg_alpha": loguniform(1e-3, 10),
        "gamma": uniform(0, 5),
    }


def punktgeber(code):
    """Bewertet einen Versuch der Suche mit genau der Kaggle-Metrik.

    Die Suche maximiert immer, RMSE und RMSLE sind aber kleiner besser.
    Deshalb wird mit RICHTUNG multipliziert.

    Dass hier eine eigene Funktion steht und nicht make_scorer, liegt an
    MAP@3: Die Metrik braucht die Reihenfolge der Klassen, und die kennt nur
    das Modell selbst.
    """
    def punkte(geschaetzt, X, y):
        if mk.BRAUCHT[code] == "proba":
            vorhersage = geschaetzt.predict_proba(X)
            klassen = getattr(geschaetzt, "classes_", None)
        else:
            vorhersage = geschaetzt.predict(X)
            klassen = None
        return mk.RICHTUNG[code] * mk.bewerte(code, y, vorhersage, klassen)
    return punkte


class InnereFolds:
    """Die Aufteilung der inneren Suche, geschichtet wie die aeussere.

    Eine eigene Klasse statt StratifiedKFold, weil die Zahl der Folds von y
    abhaengt: Hat eine Klasse weniger Mitglieder als Folds geplant sind, geht
    die Schichtung nicht auf und sklearn bricht ab. Hier wird die Zahl
    stattdessen so weit gesenkt, wie die seltenste Klasse es zulaesst.
    Lieber zwei innere Folds als ein Abbruch nach der halben Nacht.

    y steht erst in split() zur Verfuegung, nicht schon beim Bauen der Suche
    - deshalb faellt die Entscheidung auch erst dort.
    """

    def __init__(self, aufgabe, teile=None):
        self.aufgabe = aufgabe
        self.teile = TUNING_INNEN if teile is None else teile

    def _aufteiler(self, y):
        if self.aufgabe not in KLASSIFIKATION or y is None:
            return KFold(n_splits=self.teile, shuffle=True, random_state=SEED)
        seltenste = int(pd.Series(np.asarray(y)).value_counts().min())
        teile = max(2, min(self.teile, seltenste))
        return StratifiedKFold(n_splits=teile, shuffle=True, random_state=SEED)

    def split(self, X, y=None, groups=None):
        return self._aufteiler(y).split(X, y)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self._aufteiler(y).get_n_splits(X, y)


def modell(name, aufgabe, code=None):
    """Modell fuer einen Fold. Gesetzt werden nur Startwert und Kernzahl.

    Bei den getunten Namen kommt stattdessen eine Suche zurueck. Sie ist
    selbst ein Modell: fit() sucht und trainiert danach mit dem besten Satz
    neu. Weil fit() in der Fold-Schleife nur den Trainingsteil des aeusseren
    Folds bekommt, sieht die Suche den Testteil nie - die Schachtelung
    entsteht also von allein, ohne eine zweite Schleife.
    """
    if name in GETUNT:
        kern = GETUNT[name]
        return RandomizedSearchCV(
            modell(kern, aufgabe),
            suchraum(kern),
            n_iter=TUNING_VERSUCHE,
            cv=InnereFolds(aufgabe),
            scoring=punktgeber(code),
            random_state=SEED,
            refit=True,
            n_jobs=1,  # rf und xgb nutzen schon alle Kerne
            error_score="raise",
        )
    if name == "rf":
        bauart = RandomForestRegressor if aufgabe == "regression" else RandomForestClassifier
        return bauart(random_state=SEED, n_jobs=-1)
    if name == "xgb":
        bauart = XGBRegressor if aufgabe == "regression" else XGBClassifier
        return bauart(random_state=SEED, n_jobs=-1, verbosity=0)

    # Die beiden Fundamentmodelle werden erst hier importiert, damit ein Lauf
    # mit nur rf und xgb ohne torch und ohne Gewichte funktioniert.
    if name == "tabpfn":
        # Ohne gueltigen TABPFN_TOKEN wuerde tabpfn versuchen, einen Browser
        # zu oeffnen, und auf einen Rueckruf an localhost warten. In einem
        # Stapellauf - und in Colab, wo localhost nicht der eigene Rechner
        # ist - haengt das nur. Mit dieser Variable bricht es stattdessen
        # sofort mit einer Anleitung ab.
        os.environ.setdefault("TABPFN_NO_BROWSER", "1")

        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.constants import ModelVersion

        bauart = TabPFNRegressor if aufgabe == "regression" else TabPFNClassifier
        geschaetzt = bauart.create_default_for_version(ModelVersion[TABPFN_VERSION])
        try:
            geschaetzt.set_params(random_state=SEED)
        except (ValueError, AttributeError):
            pass
        if TABPFN_GRENZEN_AUS:
            # Hier bewusst ohne try: Wer die Grenze abschalten will, will
            # wissen, wo die Karte aufhoert. Griffe der Schalter nicht, kaeme
            # stattdessen die Weigerung des Pakets zurueck - und die saehe in
            # der Leiter wie eine Speichergrenze aus.
            geschaetzt.set_params(ignore_pretraining_limits=True)
        return geschaetzt

    if name == "tabfm":
        from tabfm import TabFMClassifier, TabFMRegressor
        from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1_0_0

        # TabFM waehlt das Rechengeraet nicht selbst. load() hat
        # device=None voreingestellt, und das heisst laut Quelltext CPU -
        # anders als TabPFN, das eine vorhandene CUDA-Karte von sich aus
        # nimmt. Ohne diese Zeilen laeuft das Modell also auf der CPU,
        # obendrein in bfloat16, das dort nur nachgebildet wird. Ein
        # einzelner Datensatz braucht so Minuten statt Sekunden.
        import torch

        global _TABFM_CHUNK_JETZT

        geraet = "cuda" if torch.cuda.is_available() else "cpu"

        # 0 heisst: nach der Karte waehlen. Auf der CPU gibt es keinen Grund
        # zu zerlegen, da bleibt die Voreinstellung des Modells.
        if TABFM_CHUNK:
            _TABFM_CHUNK_JETZT = TABFM_CHUNK
        elif geraet == "cuda":
            gib = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            _TABFM_CHUNK_JETZT = tabfm_chunk_waehlen(gib)
        else:
            _TABFM_CHUNK_JETZT = 0

        art = "regression" if aufgabe == "regression" else "classification"
        if art not in _TABFM_GEWICHTE:
            print("TabFM laedt Gewichte ({}) auf {} in {} ... ".format(
                art, geraet, TABFM_DTYPE), end="", flush=True)
            _TABFM_GEWICHTE[art] = tabfm_v1_0_0.load(
                model_type=art, device=geraet,
                dtype=getattr(torch, TABFM_DTYPE),
            )
            if _TABFM_CHUNK_JETZT:
                getroffen = tabfm_chunks_setzen(
                    _TABFM_GEWICHTE[art], _TABFM_CHUNK_JETZT
                )
                print("Haeppchen {} ({} Bausteine) ... ".format(
                    _TABFM_CHUNK_JETZT, getroffen), end="", flush=True)
                if not getroffen:
                    print()
                    print("ACHTUNG: keine Haeppchengroesse gesetzt - die")
                    print("Attributnamen in model.py haben sich geaendert.")
        bauart = TabFMRegressor if art == "regression" else TabFMClassifier
        return _mit_startwert(
            bauart, model=_TABFM_GEWICHTE[art], batch_size=_TABFM_BATCH_JETZT
        )

    if name == "tabdpt":
        from tabdpt import TabDPTClassifier, TabDPTRegressor

        art = "regression" if aufgabe == "regression" else "classification"
        if art not in _TABDPT_SCHAETZER:
            bauart = TabDPTRegressor if art == "regression" else TabDPTClassifier
            print("TabDPT laedt Gewichte ({}) ... ".format(art),
                  end="", flush=True)
            # device bleibt offen: TabDPT nimmt laut Quelltext von sich aus
            # eine vorhandene CUDA-Karte ("device or (cuda if
            # torch.cuda.is_available() else cpu)"), anders als TabFM.
            # verbose=False nimmt nur den tqdm-Balken aus der Ausgabe.
            _TABDPT_SCHAETZER[art] = bauart(
                compile=TABDPT_COMPILE, use_flash=TABDPT_FLASH, verbose=False
            )
        return TabDPTHuelle(
            _TABDPT_SCHAETZER[art], art,
            n_ensembles=TABDPT_ENSEMBLE,
            context_size=TABDPT_KONTEXT or None,
            batch_size=_TABDPT_HAEPPCHEN_JETZT or None,
            seed=SEED,
        )

    if name == "tabicl":
        from tabicl import TabICLClassifier, TabICLRegressor

        global _TABICL_CKPT_JETZT
        bauart = TabICLRegressor if aufgabe == "regression" else TabICLClassifier
        # Kein Zwischenspeicher wie bei TabDPT: Der Konstruktor von TabICL
        # legt nur Felder ab, die Gewichte liest erst fit(). Ein neuer
        # Schaetzer je Fold kostet also nichts.
        schaetzer = bauart(
            n_estimators=TABICL_ENSEMBLE,
            batch_size=_TABICL_BATCH_JETZT,
            random_state=SEED,
            verbose=False,
        )
        # device bleibt offen: resolve_torch_device(None) nimmt von sich aus
        # eine vorhandene CUDA-Karte, wie bei TabDPT.
        _TABICL_CKPT_JETZT = getattr(schaetzer, "checkpoint_version", "?")
        return schaetzer

    raise ValueError("Unbekanntes Modell " + repr(name))


def read_overview():
    """slug -> Metrikangabe aus der Uebersichtstabelle."""
    aus = {}
    with open(OVERVIEW, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            slug = (row.get("slugs") or "").strip()
            if re.fullmatch(r"[a-z0-9-]+", slug):
                aus[slug] = (row.get("Metrik") or "").strip()
    return aus


def read_features():
    """slug -> Zeile der Merkmalstabelle (Aufgabentyp, Zielspalte)."""
    with open(FEATURES, newline="", encoding="utf-8-sig") as handle:
        return {r["slug"]: r for r in csv.DictReader(handle, delimiter=";")}


def read_done():
    """Erfolgreich gerechnete Kombinationen (slug, modell, variante).

    Nur status=ok zaehlt als fertig. Eine Fehlerzeile ist kein Ergebnis: Wer
    einen Lauf ohne TABPFN_TOKEN startet, bekommt fuer jeden Datensatz eine
    Zeile mit TabPFNLicenseError - wuerden die als fertig gelten, liefe der
    naechste Lauf nach dem Eintragen des Tokens komplett ins Leere und man
    haette am Ende eine Tabelle ohne TabPFN, ohne es zu merken.

    Die Fehlerzeilen bleiben in der Datei stehen; die Auswertung filtert sie.
    """
    if not OUT_FILE.is_file():
        return set()
    with open(OUT_FILE, newline="", encoding="utf-8-sig") as handle:
        return {
            (r["slug"], r["modell"], r["variante"])
            for r in csv.DictReader(handle, delimiter=";")
            if r.get("status") == "ok"
        }


def append_row(row):
    """Haengt eine Ergebniszeile an - sofort, nicht am Ende des Laufs."""
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    neu = not OUT_FILE.is_file()
    with open(OUT_FILE, "a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, delimiter=";", extrasaction="ignore")
        if neu:
            writer.writeheader()
        writer.writerow(row)


TUNING_SPALTEN = ["slug", "modell", "variante", "fold", "parameter",
                  "modell_version", "zeitpunkt"]


def append_tuning(zeilen):
    """Schreibt die gewaehlten Hyperparameter neben die Ergebnisdatei.

    Eine eigene Datei, damit model_results.csv ihre Spalten behaelt - die
    Auswertung und die Skripte der anderen lesen sie.

    Die Parameter stehen als JSON in einer Zelle. Sie sind je Modell
    verschieden und wuerden als eigene Spalten eine Tabelle mit lauter
    Luecken ergeben.
    """
    if not zeilen:
        return
    ziel = OUT_FILE.with_name("tuning_params.csv")
    ziel.parent.mkdir(parents=True, exist_ok=True)
    neu = not ziel.is_file()
    with open(ziel, "a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=TUNING_SPALTEN,
                                delimiter=";", extrasaction="ignore")
        if neu:
            writer.writeheader()
        writer.writerows(zeilen)


def vorverarbeitung(X):
    """Gleiche Vorverarbeitung fuer alle Modelle, je Fold neu angepasst.

    Zahlen werden mit dem Median gefuellt. Textspalten sind vorher auf str
    gegossen, fehlende Werte sind damit die eigene Kategorie 'nan'.
    """
    zahlen = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    text = [c for c in X.columns if c not in zahlen]
    return ColumnTransformer([
        ("zahl", SimpleImputer(strategy="median"), zahlen),
        ("text", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), text),
    ], remainder="drop")


def lade(slug, zielspalten):
    """train.csv als X und y, ohne id-Spalte und ohne Zeilen ohne Ziel."""
    train = pd.read_csv(DATA_DIR / slug / "train.csv")
    train = train.dropna(subset=zielspalten)

    weg = set(zielspalten) | {c for c in train.columns if c.lower() == "id"}
    X = train[[c for c in train.columns if c not in weg]].copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            # Gemischte Typen in einer Objektspalte brechen die Kodierung,
            # deshalb durchgaengig str. NaN wird dabei zu 'nan'.
            X[c] = X[c].astype(str)

    y = train[zielspalten[0]] if len(zielspalten) == 1 else train[zielspalten]
    return X, y


def variante_name(deckel):
    """Name der Variante zu einer Deckelung. 0 heisst 'alle Zeilen'.

    Der Name ist die einzige Stelle, an der die Deckelung in der
    Ergebnisdatei steht - deshalb muss die Zahl darin vorkommen. Sonst
    koennte die Auswertung, die nach Variante filtert, einen Lauf mit 20.000
    Zeilen unter die Hauptauswertung mischen, ohne dass es auffaellt.
    """
    deckel = int(deckel)
    if deckel < 0:
        raise ValueError("Deckel darf nicht negativ sein: " + str(deckel))
    return "voll" if deckel == 0 else "n{}".format(deckel)


def deckel_fuer(variante):
    """Umkehrung von variante_name(). 'voll' -> 0, 'n20000' -> 20000."""
    if variante == "voll":
        return 0
    treffer = re.fullmatch(r"n(\d+)", variante or "")
    if not treffer:
        raise ValueError("Unbekannte Variante: " + repr(variante))
    return int(treffer.group(1))


def verkleinern(X, y, aufgabe, deckel=None):
    """Auf 'deckel' Zeilen ziehen, bei Klassifikation schichtweise.

    Ohne Angabe gilt SUBSAMPLE, die Deckelung der Hauptauswertung. Fester
    Startwert, damit alle Modelle genau dieselben Zeilen sehen.
    """
    if deckel is None:
        deckel = SUBSAMPLE
    if len(X) <= deckel:
        return X, y
    schichten = y if aufgabe in KLASSIFIKATION else None
    X_klein, _, y_klein, _ = train_test_split(
        X, y, train_size=deckel, random_state=SEED, stratify=schichten
    )
    return X_klein, y_klein


def folds_fuer(aufgabe, y):
    """Dieselbe Aufteilung fuer alle Modelle - gepaarter Vergleich."""
    if aufgabe in KLASSIFIKATION:
        return StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(y, y)
    return KFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(y)


def ein_fold_multilabel(name, X_tr, X_te, y_tr, y_te, vorbereiter):
    """Ein Modell pro Zielspalte, Wahrscheinlichkeiten als Matrix zurueck.

    Genau so bewertet Kaggle die Multi-Label-Episoden: ein AUC je Zielspalte,
    danach der Mittelwert.
    """
    spalten, wahr, proba, sekunden = [], [], [], 0.0
    gewaehlt = {}
    for ziel in y_tr.columns:
        if y_tr[ziel].nunique() < 2:
            continue  # ohne beide Klassen im Fold ist kein AUC definiert
        # Jede Zielspalte ist fuer sich ein binaeres Problem, bewertet mit
        # einem gewoehnlichen AUC. Der Code auc_multilabel gilt erst fuer die
        # Matrix aus allen Spalten und taugt hier nicht zum Suchen.
        pipe = Pipeline([("vor", vorbereiter),
                         ("modell", modell(name, "binaer", "auc"))])
        start = time.perf_counter()
        pipe.fit(X_tr, y_tr[ziel])
        sekunden += time.perf_counter() - start
        beste = getattr(pipe.named_steps["modell"], "best_params_", None)
        if beste is not None:
            gewaehlt[ziel] = beste
        proba.append(pipe.predict_proba(X_te)[:, 1])
        wahr.append(y_te[ziel].to_numpy())
        spalten.append(ziel)
    return np.column_stack(wahr), np.column_stack(proba), sekunden, spalten, gewaehlt


def ein_fold(name, aufgabe, code, X_tr, X_te, y_tr, y_te, vorbereiter):
    """Trainiert, sagt vorher, gibt Metrikwert, Zeit und Parameterwahl zurueck.

    Bei den ungetunten Modellen ist die Parameterwahl leer. Bei den getunten
    steckt die Suche in fit(), die Zeit enthaelt also die ganze Suche - genau
    das soll sie, denn der Aufwand gehoert zum Modell.
    """
    if aufgabe == "multi_label":
        wahr, proba, sekunden, _, gewaehlt = ein_fold_multilabel(
            name, X_tr, X_te, y_tr, y_te, vorbereiter
        )
        return mk.bewerte(code, wahr, proba), sekunden, gewaehlt

    pipe = Pipeline([("vor", vorbereiter), ("modell", modell(name, aufgabe, code))])
    start = time.perf_counter()
    pipe.fit(X_tr, y_tr)
    sekunden = time.perf_counter() - start
    gewaehlt = getattr(pipe.named_steps["modell"], "best_params_", None) or {}

    if mk.BRAUCHT[code] == "proba":
        vorhersage = pipe.predict_proba(X_te)
        klassen = pipe.named_steps["modell"].classes_
    else:
        vorhersage = pipe.predict(X_te)
        klassen = None
    return mk.bewerte(code, y_te, vorhersage, klassen), sekunden, gewaehlt


def rechne(slug, name, variante, zeile, metrik_text):
    """Eine Kombination aus Datensatz, Modell und Variante."""
    aufgabe = zeile["aufgabe_vermutet"]
    zielspalten = [z for z in zeile["zielspalte"].split("|") if z]
    code = mk.code_fuer_text(metrik_text)

    basis = {
        "slug": slug, "modell": name, "variante": variante, "aufgabe": aufgabe,
        "metrik": metrik_text, "metrik_code": code, "richtung": mk.RICHTUNG[code],
        "folds": FOLDS, "umgebung": umgebung(),
        # Vorlaeufig. Bei TabFM steht die Haeppchengroesse erst fest, nachdem
        # modell() die Gewichte geladen hat, und das passiert erst in der
        # Fold-Schleife weiter unten. Die endgueltige Version wird darum am
        # Ende noch einmal gesetzt. Die frueheren Rueckgaben oben brauchen
        # diesen Wert: dort wurde nie ein Modell gebaut.
        "modell_version": modell_version(name),
        "zeitpunkt": datetime.now().isoformat(timespec="seconds"),
        "n_zeilen_genutzt": "", "n_features": "", "wert_mittel": "", "wert_std": "",
        "werte_folds": "", "sekunden_fit": "", "sekunden_gesamt": "", "hinweis": "",
    }

    if not mk.passt_zur_aufgabe(code, aufgabe):
        basis["status"] = "metrik_passt_nicht"
        basis["hinweis"] = "{} ist fuer {} nicht definiert".format(code, aufgabe)
        return basis

    gesamt_start = time.perf_counter()
    X, y = lade(slug, zielspalten)
    deckel = deckel_fuer(variante)
    if deckel:
        X, y = verkleinern(X, y, aufgabe, deckel)

    basis["n_zeilen_genutzt"] = len(X)
    basis["n_features"] = X.shape[1]

    hinweise = []
    if code == "rmsle" and (np.asarray(y) < 0).any():
        basis["status"] = "metrik_unmoeglich"
        basis["hinweis"] = "negative Zielwerte, RMSLE nicht definiert"
        return basis
    if code == "mape" and (np.asarray(y) == 0).any():
        hinweise.append("Nullwerte im Ziel, MAPE verzerrt")

    # XGBoost erwartet Klassen als 0..n-1, der Wald nicht. Einmal kodieren
    # und beide Modelle bekommen dasselbe y.
    if aufgabe in KLASSIFIKATION:
        y = pd.Series(LabelEncoder().fit_transform(y), index=X.index)

    werte, sekunden_fit = [], 0.0
    gewaehlte = []
    gpu_spitze_zuruecksetzen(name)
    for nummer, (i_tr, i_te) in enumerate(folds_fuer(aufgabe, y), 1):
        wert, sek, gewaehlt = ein_fold(
            name, aufgabe, code,
            X.iloc[i_tr], X.iloc[i_te], y.iloc[i_tr], y.iloc[i_te],
            vorverarbeitung(X),
        )
        werte.append(wert)
        sekunden_fit += sek
        if gewaehlt:
            gewaehlte.append({
                "slug": slug, "modell": name, "variante": variante,
                "fold": nummer,
                "parameter": json.dumps(gewaehlt, sort_keys=True, default=str),
                "modell_version": modell_version(name),
                "zeitpunkt": datetime.now().isoformat(timespec="seconds"),
            })
    append_tuning(gewaehlte)

    spitze = gpu_spitze_lesen(name)
    if spitze:
        karte = gpu_karte(name)
        hinweise.append("Grafikspeicher Spitze {:.2f} GiB{}".format(
            spitze, " auf " + karte if karte else ""))

    basis.update({
        "wert_mittel": round(float(np.mean(werte)), 6),
        "wert_std": round(float(np.std(werte, ddof=1)), 6),
        "werte_folds": "|".join("{:.6f}".format(w) for w in werte),
        "sekunden_fit": round(sekunden_fit, 2),
        "sekunden_gesamt": round(time.perf_counter() - gesamt_start, 2),
        "modell_version": modell_version(name),
        "status": "ok",
        "hinweis": "; ".join(hinweise),
    })
    return basis


def _freigabe_hinweis(slug, status):
    """Bei fehlender Regelzustimmung den Link zum Bestaetigen nachstellen.

    Ohne diesen Hinweis endet der Lauf mit einer Zahl - http_404 -
    und die sagt nicht, was zu tun ist. Geschrieben wird dabei nichts:
    ein fehlgeschlagener Download ueberspringt den Datensatz ohne
    Ergebniszeile, auch ohne Fehlerzeile.
    """
    if status == "abgewiesen":
        return ("\n  Kaggle hat die Anfrage ohne Begruendung abgewiesen.\n"
                "  Kein Rechteproblem. Pruefen mit:\n"
                "  python scripts/kaggle_diagnose.py --nur-kontrolle")
    if status not in ("regeln_fehlen", "keine_freigabe"):
        return ""
    return ("\n  Kaggle gibt die Daten dieses Wettbewerbs fuer dieses Konto\n"
            "  nicht frei. Regeln bestaetigen, dann erneut starten:\n"
            "  https://www.kaggle.com/competitions/{}/rules".format(slug))


def hole_daten(slug):
    """Laedt den Datensatz von Kaggle, wenn er lokal fehlt.

    Fuer Colab: Dort ist die Platte bei jeder Sitzung leer, und von Kaggle in
    ein Google-Rechenzentrum zu laden ist schneller, als 3,7 GB durch eine
    private Leitung zu schieben. Importiert wird erst hier, damit der Lauf auf
    vorhandenen Daten ohne requests und ohne Token funktioniert.
    """
    import download_competitions as dl

    dl.DATA_DIR = DATA_DIR
    status, sekunden, megabytes = dl.download(slug, dl.read_token())
    if status not in ("ok", "uebersprungen"):
        raise RuntimeError("Download von {} fehlgeschlagen: {}{}".format(
            slug, status, _freigabe_hinweis(slug, status)))
    return sekunden, megabytes


def _version_ruhig(name):
    """modell_version, aber ohne eigene Ausnahme.

    Wird in der Fehlerzeile gebraucht: auch ein Fehlschlag soll festhalten,
    mit welchem Gewichtsstand und welcher Buendelgroesse er passiert ist. Wenn
    schon der Import des Modells der Fehler war, bleibt das Feld eben leer -
    daran soll die Fehlerzeile nicht noch einmal scheitern.
    """
    try:
        return modell_version(name)
    except Exception:
        return ""


PAKET_FUER = {
    "rf": "sklearn", "xgb": "xgboost", "tabpfn": "tabpfn",
    "tabfm": "tabfm", "tabdpt": "tabdpt", "tabicl": "tabicl",
    "rf_tuned": "sklearn", "xgb_tuned": "xgboost",
}


def pakete_pruefen(modelle):
    """Bricht ab, wenn ein Paket fehlt - vor dem ersten Datensatz.

    Ohne diese Pruefung faengt die Hauptschleife den ImportError je Datensatz
    ab und schreibt eine Fehlerzeile. Bei einem vergessenen
    'pip install tabdpt' waren das 34 Zeilen, und weil --laden davor greift,
    wurde fuer jede davon erst der Datensatz heruntergeladen. Die Zeilen sind
    harmlos (die Auswertung filtert nach status=ok), die halbe Stunde
    Wartezeit ist es nicht.

    Geprueft wird mit find_spec, also ohne das Paket zu laden: torch zu
    importieren kostet Sekunden, und bei --modelle rf xgb soll das gar nicht
    passieren.
    """
    import importlib.util

    fehlt = sorted({
        PAKET_FUER[m] for m in modelle
        if m in PAKET_FUER and importlib.util.find_spec(PAKET_FUER[m]) is None
    })
    if fehlt:
        raise SystemExit(
            "Diese Pakete fehlen: {}\n"
            "Erst installieren, sonst gibt es nur Fehlerzeilen:\n"
            "    pip install {}".format(", ".join(fehlt), " ".join(fehlt)))


def karte_pruefen(modelle):
    """Bricht ab, wenn die Karte TabDPT nicht tragen kann.

    TabDPT schraenkt die Attention voreingestellt auf FlashAttention ein (zu
    sehen bei TABDPT_FLASH), und die gibt es erst ab Rechenfaehigkeit 8.0.
    Auf einer T4 bricht jeder Datensatz mit "No available kernel" ab - 34
    Fehlerzeilen, jede mit einem Download davor. Also vorher nachsehen.

    Der Ausweg --tabdpt-ohne-flash rechnet ohne autocast, also in float32
    statt bfloat16. Das laeuft, misst aber eine andere Praezision; darum
    steht flash in modell_version und solche Zeilen gehoeren nicht zu den
    anderen.
    """
    if "tabdpt" not in modelle or not TABDPT_FLASH:
        return
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    haupt, neben = torch.cuda.get_device_capability(0)
    if haupt >= 8:
        return
    raise SystemExit(
        "TabDPT braucht eine Karte mit Rechenfaehigkeit 8.0 oder mehr.\n"
        "Hier ist es {} mit {}.{}.\n"
        "TabDPT laesst voreingestellt nur FlashAttention zu, und die gibt es\n"
        "auf dieser Karte nicht - jeder Datensatz bricht mit 'No available\n"
        "kernel' ab.\n"
        "  Entweder: Laufzeit mit L4 oder A100 waehlen (empfohlen).\n"
        "  Oder: --tabdpt-ohne-flash anhaengen. Das rechnet dann in float32\n"
        "  statt bfloat16 - eine andere Praezision, die in modell_version\n"
        "  steht und nicht mit den uebrigen Zeilen gemischt werden darf."
        .format(torch.cuda.get_device_name(0), haupt, neben))


def gpu_bericht(modelle):
    """Was fuer eine Karte das ist, einmal am Anfang.

    Steht hier, weil die Laufzeit der Fundamentmodelle voellig davon abhaengt
    und man es hinterher am Protokoll nicht mehr sieht. Wichtig ist die
    Rechenfaehigkeit: TabFM laedt seine Gewichte in bfloat16, und
    bfloat16-Tensorkerne gibt es erst ab Rechenfaehigkeit 8.0 (Ampere, also
    A100, L4, G4). Eine T4 ist 7.5 und hat Tensorkerne nur fuer float16; auf
    ihr rechnet PyTorch bfloat16, aber ohne diese Kerne. Es laeuft also, nur
    sehr viel langsamer, und keine Warnung sagt das.
    """
    if not any(m in modelle for m in ("tabpfn", "tabfm", "tabdpt", "tabicl")):
        return
    try:
        import torch
    except ImportError:
        print("torch ist nicht installiert.")
        return
    if not torch.cuda.is_available():
        print("Keine CUDA-Karte sichtbar - die Fundamentmodelle rechnen auf der CPU.")
        return
    name = torch.cuda.get_device_name(0)
    haupt, neben = torch.cuda.get_device_capability(0)
    gib = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    print("GPU: {} | Rechenfaehigkeit {}.{} | {:.1f} GiB".format(name, haupt, neben, gib))
    # Alles Folgende betrifft nur TabFM: die Praezision, die Haeppchen und
    # die Attention-Kerne. Bei einem TabPFN- oder TabDPT-Lauf stand hier
    # sonst eine Warnung ueber ein Modell, das gar nicht gerechnet wird.
    if "tabfm" not in modelle:
        return
    if haupt < 8 and TABFM_DTYPE == "bfloat16":
        print("  Achtung: Diese Karte hat keine bfloat16-Tensorkerne (erst ab 8.0).")
        print("  TabFM rechnet trotzdem, aber um ein Vielfaches langsamer.")
        print("  --tabfm-dtype float32 ist die Praezision der gespeicherten")
        print("  Pruefsumme und laeuft hier ohne Nachbildung; siehe README.")
    print("  Haeppchengroesse: {}".format(
        TABFM_CHUNK or tabfm_chunk_waehlen(gib)))
    sdpa_bericht()


def sdpa_bericht():
    """Welcher Attention-Kern auf dieser Karte benutzbar ist.

    TabFM ruft F.scaled_dot_product_attention mit einer Maske auf
    (model.py: "o = F.scaled_dot_product_attention(q, k, v,
    attn_mask=attn_mask, scale=1.0)"). PyTorch waehlt daraufhin selbst einen
    Kern, und die Wahl entscheidet ueber Zeit und Speicher:

      flash        schnell und sparsam, vertraegt aber keine Maske
      mem_efficient  sparsam, Speicher waechst linear mit der Folgenlaenge
      math         rechnet die ganze Matrix aus Folge x Folge aus, also
                   quadratisch im Speicher - der langsame Rueckfall

    Welche davon gehen, haengt von Karte und Praezision ab. Statt das zu
    raten, wird es hier gemessen: ein winziger Aufruf je Kern, mit Maske,
    in der Praezision, die auch TabFM benutzt.
    """
    try:
        import torch
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    try:
        q = torch.zeros(1, 2, 64, 32, device="cuda",
                        dtype=getattr(torch, TABFM_DTYPE))
        maske = torch.ones(1, 1, 1, 64, dtype=torch.bool, device="cuda")
    except Exception as exc:
        print("  Attention-Kerne nicht pruefbar: " + str(exc)[:60])
        return
    ergebnis = []
    for kern in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                 SDPBackend.MATH):
        try:
            with sdpa_kernel(kern):
                F.scaled_dot_product_attention(q, q, q, attn_mask=maske)
            ergebnis.append(kern.name.lower().replace("_attention", "") + ": ja")
        except Exception:
            ergebnis.append(kern.name.lower().replace("_attention", "") + ": nein")
    print("  Attention mit Maske in {} -> {}".format(
        TABFM_DTYPE, ", ".join(ergebnis)))
    if all(e.endswith("nein") for e in ergebnis[:2]):
        print("  Nur der math-Rueckfall: Speicher waechst quadratisch mit der")
        print("  Zeilenzahl. Genau daran scheitern die grossen Datensaetze.")


def _ist_speichermangel(exc):
    """Ob die Ausnahme ein vollgelaufener Grafikspeicher ist.

    Ohne torch zu importieren, damit ein Lauf mit nur rf und xgb das hier
    gefahrlos durchlaeuft.
    """
    return (type(exc).__name__ == "OutOfMemoryError"
            or "out of memory" in str(exc).lower())


def _gpu_torch(name):
    """torch, aber nur wenn dieses Modell ueberhaupt eine Karte benutzt.

    sys.modules statt import: Bei einem Lauf mit rf und xgb ist torch nicht
    geladen, und es hier zu importieren wuerde Sekunden kosten, ohne dass es
    etwas zu messen gaebe.
    """
    if name not in ("tabpfn", "tabfm", "tabdpt", "tabicl"):
        return None
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return None
    return torch


def gpu_spitze_zuruecksetzen(name):
    """Zaehler fuer den hoechsten Speicherstand auf null."""
    torch = _gpu_torch(name)
    if torch is not None:
        torch.cuda.reset_peak_memory_stats()


def gpu_karte(name):
    """Name und Groesse der Karte, oder "".

    Ohne diese Angabe ist eine Spitze von 15,38 GiB nicht zu lesen: Auf einer
    T4 (14,56 GiB nutzbar) waere das unmoeglich, auf einer L4 noch die Haelfte
    Luft. Gemessen wurde die Leiter vom 06.12.2026 auf einer anderen Karte als
    die Hauptauswertung, und das stand in keiner Zeile - genau der Fehler, der
    bei TabFM schon einmal in eine Herleitung gerutscht ist.
    """
    torch = _gpu_torch(name)
    if torch is None:
        return ""
    try:
        eigenschaften = torch.cuda.get_device_properties(0)
        return "{} {:.2f} GiB".format(
            eigenschaften.name,
            eigenschaften.total_memory / 1024 ** 3)
    except Exception:
        return ""


def gpu_spitze_lesen(name):
    """Hoechster belegter Grafikspeicher in GiB, oder 0.

    Die Zahl beantwortet die Frage, die eine Leiter ueber mehrere
    Zeilenzahlen stellt: Wie weit ist es noch bis zur Kante? Eine Laufzeit
    allein sagt das nicht - ein Lauf kann schnell sein und trotzdem einen
    Schritt vor dem Speicherfehler stehen.

    Gemessen wird max_memory_allocated, also was PyTorch tatsaechlich belegt
    hat, nicht was es sich vom Treiber geholt und im Vorrat behalten hat.
    """
    torch = _gpu_torch(name)
    if torch is None:
        return 0.0
    try:
        return torch.cuda.max_memory_allocated() / 1024 ** 3
    except Exception:
        return 0.0


def gpu_speicher_freigeben():
    """Belegten Grafikspeicher zurueckgeben.

    Notwendig nach einem Fehlschlag. PyTorch behaelt freigegebene Bloecke in
    einem eigenen Vorrat, statt sie dem Treiber zurueckzugeben. Nach einem
    missglueckten Versuch ueber mehrere Gigabyte ist dieser Vorrat zwar frei,
    aber zerstueckelt - der naechste Datensatz findet dann nicht einmal mehr
    ein halbes Gigabyte am Stueck und scheitert ebenfalls. Ohne diese Zeilen
    reisst ein einziger Fehlschlag alle folgenden Datensaetze mit.
    """
    torch = sys.modules.get("torch")
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def rechne_mit_rueckfall(slug, name, variante, zeile, metrik_text):
    """rechne(), aber mit Rueckfall auf kleinere Buendel bei Speichermangel.

    Der Speicherbedarf von TabFM waechst quadratisch mit der Kontextgroesse:
    Bei 2.000 Zeilen passen acht Ensemble-Mitglieder gleichzeitig auf die
    Karte, bei 10.000 nicht mehr. Beide Datensaetze stehen in derselben
    Liste, also kann eine feste Buendelgroesse nicht fuer alle stimmen. Statt
    den Datensatz aufzugeben, wird der Wert halbiert und es nochmal versucht,
    bis hinunter zu eins.

    Das darf diese Funktion selbst entscheiden, weil sich am Ergebnis nichts
    aendert - nur an der Zeit. Womit es am Ende geklappt hat, steht in
    modell_version in der Ergebniszeile.
    """
    global _TABFM_BATCH_JETZT, _TABDPT_HAEPPCHEN_JETZT, _TABICL_BATCH_JETZT

    _TABFM_BATCH_JETZT = TABFM_BATCH
    _TABDPT_HAEPPCHEN_JETZT = TABDPT_HAEPPCHEN
    _TABICL_BATCH_JETZT = TABICL_BATCH
    while True:
        try:
            return rechne(slug, name, variante, zeile, metrik_text)
        except Exception as exc:
            knapp = _ist_speichermangel(exc)
            # Vor dem naechsten Versuch raeumen, sonst ist der Vorrat
            # zerstueckelt und auch das halbe Buendel findet keinen Platz.
            gpu_speicher_freigeben()
            if knapp and name == "tabfm" and _TABFM_BATCH_JETZT > 1:
                _TABFM_BATCH_JETZT = max(1, _TABFM_BATCH_JETZT // 2)
                print("Speicher knapp, nochmal mit batch{} ... ".format(
                    _TABFM_BATCH_JETZT), end="", flush=True)
                continue
            # Bei TabDPT wird die Zahl der Testzeilen je Durchgang kleiner.
            # Beim ersten Mal von der Voreinstellung (128k auf der GPU) auf
            # einen handlichen Wert, danach halbieren. Das Ergebnis bleibt
            # dasselbe, nur die Zahl der Durchgaenge steigt. Der Kontext wird
            # NICHT angetastet - der wuerde das Ergebnis aendern.
            if knapp and name == "tabdpt" and _TABDPT_HAEPPCHEN_JETZT != 256:
                _TABDPT_HAEPPCHEN_JETZT = (
                    8192 if not _TABDPT_HAEPPCHEN_JETZT
                    else max(256, _TABDPT_HAEPPCHEN_JETZT // 2))
                print("Speicher knapp, nochmal mit haeppchen{} ... ".format(
                    _TABDPT_HAEPPCHEN_JETZT), end="", flush=True)
                continue
            # Bei TabICL dasselbe wie bei TabFM: batch_size buendelt die
            # Ensemble-Mitglieder je Durchgang, aendert also nur die Zeit.
            if knapp and name == "tabicl" and _TABICL_BATCH_JETZT > 1:
                _TABICL_BATCH_JETZT = max(1, _TABICL_BATCH_JETZT // 2)
                print("Speicher knapp, nochmal mit batch{} ... ".format(
                    _TABICL_BATCH_JETZT), end="", flush=True)
                continue
            return {
                "slug": slug, "modell": name, "variante": variante,
                "status": "fehler",
                "hinweis": type(exc).__name__ + ": " + str(exc)[:200],
                "umgebung": umgebung(), "modell_version": _version_ruhig(name),
                "zeitpunkt": datetime.now().isoformat(timespec="seconds"),
            }


def token_pruefen(laden, slugs):
    """Bricht ab, wenn fuer --laden kein Kaggle-Token da ist.

    read_token() beendet das Programm mit sys.exit, und das ist ein
    SystemExit - keine Exception. Das 'except Exception' um hole_daten()
    faengt es deshalb NICHT, und der ganze Lauf stirbt beim ersten fehlenden
    Datensatz, ohne eine Zeile zu schreiben. In Colab ist die Meldung dabei
    nicht zu sehen: subprocess schreibt auf Dateideskriptor 1, und den hat der
    Jupyter-Kern nicht umgebogen.

    Also dieselbe Logik wie bei pakete_pruefen(): lieber vorher laut, als
    mitten im Lauf stumm. Geprueft wird nur, wenn tatsaechlich etwas geladen
    werden muesste - ein Lauf auf schon vorhandenen Daten braucht kein Token.
    """
    if not laden:
        return
    fehlende = [s for s in slugs
                if not (DATA_DIR / s / "train.csv").is_file()]
    if not fehlende:
        return

    import download_competitions as dl

    try:
        dl.read_token()
    except SystemExit as grund:
        raise SystemExit(
            "{}\n\n"
            "{}, die noch nicht in {} liegen; der erste ist {}.\n"
            "Ohne Token bricht der Lauf beim ersten davon ab, ohne eine "
            "Ergebniszeile zu schreiben.".format(
                grund,
                "Betroffen ist 1 Datensatz" if len(fehlende) == 1
                else "Betroffen sind {} Datensaetze".format(len(fehlende)),
                DATA_DIR, fehlende[0]))


def main():
    global DATA_DIR, OUT_FILE, TABPFN_VERSION, TABPFN_GRENZEN_AUS
    global TABFM_BATCH, _TABFM_BATCH_JETZT
    global TABFM_CHUNK, TABFM_DTYPE
    global TABDPT_ENSEMBLE, TABDPT_KONTEXT, TABDPT_HAEPPCHEN
    global _TABDPT_HAEPPCHEN_JETZT, TABDPT_COMPILE, TABDPT_FLASH
    global TABICL_ENSEMBLE, TABICL_BATCH, _TABICL_BATCH_JETZT
    global TUNING_VERSUCHE, TUNING_INNEN

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", nargs="+", help="nur Slugs mit diesem Teilstring")
    parser.add_argument("--modelle", nargs="+", default=["rf", "xgb"], choices=MODELLE)
    parser.add_argument("--deckel", type=int, default=SUBSAMPLE,
                        help="Zeilen je Datensatz, 0 = alle; bestimmt den Namen der Variante")
    parser.add_argument("--tuning-versuche", type=int, default=TUNING_VERSUCHE,
                        help="Ziehungen der Suche je Fold bei rf_tuned und xgb_tuned;"
                             " aendert das Ergebnis, steht in modell_version")
    parser.add_argument("--tuning-innen", type=int, default=TUNING_INNEN,
                        help="innere Folds der Suche; aendert das Ergebnis,"
                             " steht in modell_version")
    parser.add_argument("--neu", action="store_true", help="fertige Kombinationen neu rechnen")
    parser.add_argument("--ausgabe", help="Pfad der Ergebnis-CSV (z. B. ein Ordner auf Drive)")
    parser.add_argument("--daten", help="Ordner mit den Datensaetzen")
    parser.add_argument("--laden", action="store_true",
                        help="fehlende Datensaetze von Kaggle holen (fuer Colab)")
    parser.add_argument("--daten-loeschen", action="store_true",
                        help="Datensatz nach der Rechnung wieder entfernen, spart Platte")
    parser.add_argument("--tabpfn-version", default=TABPFN_VERSION,
                        help="Gewichtsstand von TabPFN, z. B. V2 oder V3_5")
    parser.add_argument("--tabpfn-ohne-grenzen", action="store_true",
                        help="TabPFN auch oberhalb seiner Vortrainingsgrenze rechnen lassen;"
                             " nur fuer die Lastmessung, steht in modell_version")
    parser.add_argument("--tabfm-batch", type=int, default=TABFM_BATCH,
                        help="Ensemble-Mitglieder je Durchgang bei TabFM; kleiner bei zu wenig Grafikspeicher")
    parser.add_argument("--tabfm-chunk", type=int, default=TABFM_CHUNK,
                        help="Zeilen je Haeppchen bei TabFM, 0 = nach Kartengroesse; aendert das Ergebnis nicht")
    parser.add_argument("--tabfm-dtype", default=TABFM_DTYPE,
                        choices=["bfloat16", "float32", "float16"],
                        help="Rechenpraezision von TabFM; aendert das Ergebnis, steht in modell_version")
    parser.add_argument("--tabdpt-ensemble", type=int, default=TABDPT_ENSEMBLE,
                        help="Durchgaenge, die TabDPT mittelt; aendert das Ergebnis, steht in modell_version")
    parser.add_argument("--tabdpt-kontext", type=int, default=TABDPT_KONTEXT,
                        help="Kontextzeilen bei TabDPT, 0 = alle; aendert das Ergebnis, steht in modell_version")
    parser.add_argument("--tabdpt-haeppchen", type=int, default=TABDPT_HAEPPCHEN,
                        help="Testzeilen je Durchgang bei TabDPT, 0 = Voreinstellung; aendert das Ergebnis nicht")
    parser.add_argument("--tabdpt-ohne-compile", action="store_true",
                        help="torch.compile bei TabDPT abschalten, falls es mit InductorError abbricht")
    parser.add_argument("--tabdpt-ohne-flash", action="store_true",
                        help="FlashAttention bei TabDPT abschalten, noetig unter Rechenfaehigkeit 8.0;"
                             " aendert die Praezision auf float32 und steht in modell_version")
    parser.add_argument("--tabicl-ensemble", type=int, default=TABICL_ENSEMBLE,
                        help="Mitglieder des TabICL-Ensembles; aendert das Ergebnis, steht in modell_version")
    parser.add_argument("--tabicl-batch", type=int, default=TABICL_BATCH,
                        help="Mitglieder je Durchgang bei TabICL; kleiner bei zu wenig Grafikspeicher, aendert das Ergebnis nicht")
    args = parser.parse_args()

    # Faellt hier aus, bevor irgendetwas gerechnet wird.
    variante = variante_name(args.deckel)

    TABPFN_VERSION = args.tabpfn_version
    TABPFN_GRENZEN_AUS = args.tabpfn_ohne_grenzen
    TABFM_BATCH = args.tabfm_batch
    _TABFM_BATCH_JETZT = TABFM_BATCH
    TABFM_CHUNK = args.tabfm_chunk
    TABFM_DTYPE = args.tabfm_dtype
    TABDPT_ENSEMBLE = args.tabdpt_ensemble
    TABDPT_KONTEXT = args.tabdpt_kontext
    TABDPT_HAEPPCHEN = args.tabdpt_haeppchen
    _TABDPT_HAEPPCHEN_JETZT = TABDPT_HAEPPCHEN
    TABDPT_COMPILE = not args.tabdpt_ohne_compile
    TABDPT_FLASH = not args.tabdpt_ohne_flash
    TABICL_ENSEMBLE = args.tabicl_ensemble
    TABICL_BATCH = args.tabicl_batch
    _TABICL_BATCH_JETZT = TABICL_BATCH
    TUNING_VERSUCHE = args.tuning_versuche
    TUNING_INNEN = args.tuning_innen
    if args.daten:
        DATA_DIR = Path(args.daten)
    if args.ausgabe:
        OUT_FILE = Path(args.ausgabe)
        # Ordner oder Datei? Ein vorhandener Ordner ist eindeutig. Ein Pfad,
        # den es noch nicht gibt, ist genau dann als Ordner gemeint, wenn er
        # nicht auf .csv endet - sonst entstuende beim ersten Lauf in einen
        # neuen Ergebnisordner eine *Datei* mit dem Ordnernamen, und der
        # naechste Lauf dorthin faende die bisherigen Zeilen nicht wieder.
        if OUT_FILE.is_dir() or OUT_FILE.suffix.lower() != ".csv":
            OUT_FILE = OUT_FILE / "model_results.csv"

    overview = read_overview()
    features = read_features()
    fertig = set() if args.neu else read_done()

    slugs = sorted(features)
    if args.only:
        nadeln = [n.lower() for n in args.only]
        slugs = [s for s in slugs if any(n in s for n in nadeln)]
    if not slugs:
        raise SystemExit("Keine passenden Datensaetze.")

    # Klein nach gross, damit bei einem Abbruch schon Ergebnisse da sind.
    slugs.sort(key=lambda s: int(features[s]["n_zeilen"]))

    pakete_pruefen(args.modelle)
    token_pruefen(args.laden, slugs)
    gpu_bericht(args.modelle)
    karte_pruefen(args.modelle)

    aufgaben = [(s, m) for s in slugs for m in args.modelle]
    for i, (slug, name) in enumerate(aufgaben, 1):
        kopf = "[{}/{}] {} {} {}".format(i, len(aufgaben), slug, name, variante)
        if (slug, name, variante) in fertig:
            print(kopf + " ... fertig, uebersprungen")
            continue
        if not (DATA_DIR / slug / "train.csv").is_file():
            if not args.laden:
                print(kopf + " ... keine train.csv")
                continue
            print(kopf + " ... lade ... ", end="", flush=True)
            try:
                hole_daten(slug)
            except Exception as exc:
                # 90 Zeichen reichten fuer die Regel-URL nicht.
                print("Download fehlgeschlagen: " + str(exc)[:300])
                continue
        else:
            print(kopf + " ... ", end="", flush=True)
        row = rechne_mit_rueckfall(
            slug, name, variante, features[slug], overview[slug]
        )
        append_row(row)

        if row["status"] == "ok":
            # Achtung beim Lesen: sekunden_fit ist nur fit(). Bei Wald und
            # Boosting ist das die ganze Arbeit, bei TabPFN und TabFM fast
            # nichts - die rechnen in predict_proba, und das liegt ausserhalb
            # dieses Zaehlers. Wer Laufzeiten zwischen den Familien
            # vergleicht, muss sekunden_gesamt aus der CSV nehmen.
            print("{} {:.5f} (+-{:.5f}) in {:.1f} s".format(
                row["metrik_code"], row["wert_mittel"], row["wert_std"], row["sekunden_fit"]))
        else:
            print(row["status"] + ": " + str(row.get("hinweis", ""))[:90])

        # Nur loeschen, wenn der Datensatz auch wieder geholt werden kann,
        # sonst entfernt man Daten, die niemand neu beschafft.
        if args.daten_loeschen and args.laden and name == args.modelle[-1]:
            shutil.rmtree(DATA_DIR / slug, ignore_errors=True)

    print("\nErgebnisse -> " + str(OUT_FILE))


if __name__ == "__main__":
    main()
