#!/usr/bin/env python3
"""Testet die beiden Skripte gegen einen lokalen HTTP-Server.

Kaggle wird nicht kontaktiert, ein Token ist nicht noetig.

    python scripts/test_scripts.py
"""

import csv
import http.server
import io
import os
import shutil
import socketserver
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import download_competitions as dl  # noqa: E402
import extract_features as ef  # noqa: E402

TOKEN = "KGAT_" + "t" * 30
WORK = Path(tempfile.mkdtemp(prefix="kpg_test_"))
failures = []


def check(label, ok, detail=""):
    print("  {} {}{}".format("OK    " if ok else "FEHLER", label, "  " + detail if detail else ""))
    if not ok:
        failures.append(label)


def _wirft(aufruf, fehlerart):
    """True, wenn der Aufruf genau diese Fehlerart wirft.

    Eine andere Fehlerart gilt als nicht erfuellt - sonst wuerde ein Tippfehler
    im Test als bestandene Pruefung durchgehen.
    """
    try:
        aufruf()
    except fehlerart:
        return True
    except Exception:
        return False
    return False


def make_zip(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


ARCHIVES = {
    "gut": make_zip({
        "train.csv": "id,alter,stadt,preis\n1,30,BER,100\n2,40,HH,200\n3,50,BER,300\n",
        "test.csv": "id,alter,stadt\n4,60,HH\n",
    }),
    "boese": make_zip({"../../pwned.csv": "boom\n"}),
}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        slug = self.path.rsplit("/", 1)[-1]
        if self.headers.get("Authorization") != "Bearer " + TOKEN:
            body, code = b'{"code":401}', 401
        elif slug in ARCHIVES:
            body, code = ARCHIVES[slug], 200
        elif slug == "ohne-regeln":
            body, code = b'{"code":403,"message":"must accept rules"}', 403
        else:
            body, code = b'{"code":404}', 404
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()

dl.API = "http://127.0.0.1:{}/".format(server.server_address[1])
dl.DATA_DIR = WORK / "data"
headers = {"Authorization": "Bearer " + TOKEN}

print("\n=== Download ===")
status, seconds, megabytes = dl.download("gut", headers)
check("status ok", status == "ok", status)
check("Zeit gemessen", seconds > 0, "{:.4f} s".format(seconds))
check("Groesse gemessen", megabytes > 0)
check("train.csv entpackt", (dl.DATA_DIR / "gut" / "train.csv").is_file())
check("Archiv geloescht", not (dl.DATA_DIR / "gut" / "archive.zip").exists())

print("\n=== Zweiter Lauf ueberspringt ===")
status, _, _ = dl.download("gut", headers)
check("status uebersprungen", status == "uebersprungen", status)

print("\n=== Fehlerfaelle ===")
status, _, _ = dl.download("ohne-regeln", headers)
check("403 -> regeln_fehlen", status == "regeln_fehlen", status)
status, _, _ = dl.download("gibt-es-nicht", headers)
check("404 -> keine_freigabe", status == "keine_freigabe", status)
(dl.DATA_DIR / "gut" / ".done").unlink()  # sonst greift die Wiederaufnahme
status, _, _ = dl.download("gut", {"Authorization": "Bearer falsch"})
check("falsches Token -> http_401", status == "http_401", status)

try:
    dl.download("boese", headers)
    check("Zip-Slip wird abgewiesen", False, "kein Fehler geworfen")
except ValueError as exc:
    check("Zip-Slip wird abgewiesen", "Unsicher" in str(exc), str(exc)[:60])
check("nichts ausserhalb entpackt", not (WORK / "pwned.csv").exists())

print("\n=== Token lesen ===")
saved = {k: os.environ.get(k) for k in ("KAGGLE_API_TOKEN",)}
# Auf echte Tokendateien des Nutzers darf der Test nicht zugreifen.
dl.PROJECT_TOKEN_FILE = WORK / "projekt_token"
dl.TOKEN_FILE = WORK / "home_token"
try:
    os.environ["KAGGLE_API_TOKEN"] = TOKEN
    check("Header aus Umgebung",
          dl.read_token()["Authorization"] == headers["Authorization"])

    os.environ["KAGGLE_API_TOKEN"] = dl.PLACEHOLDER
    try:
        dl.read_token()
        check("Platzhalter wird erkannt", False, "kein Fehler")
    except SystemExit as exc:
        check("Platzhalter wird erkannt", "Platzhalter" in str(exc), str(exc)[:50])

    os.environ["KAGGLE_API_TOKEN"] = "zu-kurz"
    try:
        dl.read_token()
        check("unplausibles Token wird erkannt", False, "kein Fehler")
    except SystemExit as exc:
        check("unplausibles Token wird erkannt", "KGAT_" in str(exc))

    os.environ.pop("KAGGLE_API_TOKEN")
    dl.TOKEN_FILE.write_text(TOKEN + "\n", encoding="utf-8")
    check("Header aus Home-Datei, Umbruch entfernt",
          dl.read_token()["Authorization"] == headers["Authorization"])

    dl.PROJECT_TOKEN_FILE.write_text("KGAT_" + "p" * 30, encoding="utf-8")
    check(
        "Projektordner hat Vorrang vor Home",
        dl.read_token()["Authorization"].endswith("p" * 30),
    )
finally:
    for key, value in saved.items():
        os.environ.pop(key, None)
        if value is not None:
            os.environ[key] = value

print("\n=== Slugs aus der Tabelle ===")
slugs = dl.read_slugs()
check("83 Slugs", len(slugs) == 83, str(len(slugs)))
check("keine Platzhalterzeilen", all(s and "-" in s for s in slugs))

print("\n=== Merkmale extrahieren ===")
ef.DATA_DIR = dl.DATA_DIR
row = ef.features("gut")
check("3 Zeilen", row["n_zeilen"] == 3, str(row["n_zeilen"]))
check("4 Spalten", row["n_spalten"] == 4, str(row["n_spalten"]))
check("2 Features (id und Ziel raus)", row["n_features"] == 2, str(row["n_features"]))
check("Ziel aus train/test-Differenz", row["zielspalte"] == "preis", row["zielspalte"])
check("1 numerisches Feature", row["n_numerisch"] == 1, str(row["n_numerisch"]))
check("1 kategoriales Feature", row["n_kategorial"] == 1, str(row["n_kategorial"]))
check("keine fehlenden Werte", row["n_fehlende_werte"] == 0)

(dl.DATA_DIR / "luecken").mkdir(parents=True, exist_ok=True)
(dl.DATA_DIR / "luecken" / "train.csv").write_text(
    "id,a,b,ziel\n1,1,x,0\n2,,y,1\n3,3,,0\n", encoding="utf-8"
)
(dl.DATA_DIR / "luecken" / "test.csv").write_text("id,a,b\n4,4,z\n", encoding="utf-8")
row = ef.features("luecken")
check("2 fehlende Werte gezaehlt", row["n_fehlende_werte"] == 2, str(row["n_fehlende_werte"]))
check("2 Spalten mit Luecken", row["spalten_mit_fehlenden"] == 2, str(row["spalten_mit_fehlenden"]))
check("binaeres Ziel erkannt", row["aufgabe_vermutet"] == "binaer", row["aufgabe_vermutet"])
check("fehlt-Anteil berechnet", row["anteil_fehlend_prozent"] > 0, str(row["anteil_fehlend_prozent"]))

check("ohne train.csv -> None", ef.features("gibt-es-nicht") is None)

print("\n=== Lauf mit --only loescht die anderen Zeilen nicht ===")
# Unbedingt umbiegen, sonst schreibt der Test in die echte Merkmalstabelle.
ef.OUT_FILE = WORK / "features.csv"


def slugs_in_tabelle():
    with open(ef.OUT_FILE, newline="", encoding="utf-8-sig") as handle:
        return {r["slug"] for r in csv.DictReader(handle, delimiter=";")}


argv_vorher = sys.argv
try:
    sys.argv = ["extract_features.py"]
    ef.main()
    check("erst beide Datensaetze drin", slugs_in_tabelle() == {"gut", "luecken"},
          str(sorted(slugs_in_tabelle())))

    sys.argv = ["extract_features.py", "--only", "gut"]
    ef.main()
    check("nach --only immer noch beide", slugs_in_tabelle() == {"gut", "luecken"},
          str(sorted(slugs_in_tabelle())))
finally:
    sys.argv = argv_vorher

check("n_fast_eindeutig ist weg", "n_fast_eindeutig" not in ef.COLUMNS)

print("\n=== Metriken: Zuordnung aus der Uebersichtstabelle ===")
import metrics as mk  # noqa: E402
import run_models as rm  # noqa: E402

print("\n=== Diagnose: Deutung der Statuscodes ===")
import kaggle_diagnose as kd  # noqa: E402


def _zeile(dateien=200, alles=200, einzeln=200):
    return {"slug": "playground-series-s5e3", "dateien": dateien,
            "alles": alles, "einzeln": einzeln}


def _sagt(zeilen, stueck):
    return any(stueck in satz for satz in kd.deutung(zeilen))


check("alles gruen -> keine Klage", _sagt([_zeile()], "in Ordnung"))
check("401 -> Token abgelehnt",
      _sagt([_zeile(dateien=401, alles=401, einzeln=401)],
            "lehnt das Token ab"))
check("nur download-all faellt aus -> Endpunkt",
      _sagt([_zeile(alles=404)], "dieser eine Endpunkt"))
check("Daten gesperrt -> Regelzustimmung im Token-Konto",
      _sagt([_zeile(dateien=404, alles=404, einzeln=404)],
            "Regelzustimmung"))
check("unbekanntes Muster wird als solches benannt",
      _sagt([_zeile(dateien=500, alles=500, einzeln=500)],
            "Kein bekanntes Muster"))
check("ohne Zeilen keine Behauptung", kd.deutung([]) == [])
check("Deutung nennt nie ein Token",
      all(TOKEN not in satz and "KGAT" not in satz
          for z in ([_zeile()], [_zeile(dateien=401)], [_zeile(alles=404)])
          for satz in kd.deutung(z)))

print("\n=== Diagnose: die Kontrolle auf den User-Agent ===")
check("requests abgewiesen, eigener kommt durch -> benannt",
      any("User-Agent von requests" in satz for satz in
          kd.kontrolle_deuten({"eigener": (200, 63456),
                               "requests": (404, 0)})))
check("beides in Ordnung -> nichts zu sagen",
      kd.kontrolle_deuten({"eigener": (200, 10),
                           "requests": (200, 10)}) == [])
check("auch der eigene kommt nicht durch -> Netz zuerst",
      any("Netz und Erreichbarkeit" in satz for satz in
          kd.kontrolle_deuten({"eigener": (503, 0),
                               "requests": (503, 0)})))

print("\n=== Der User-Agent steckt in jeder Anfrage ===")
_alt_env = os.environ.get("KAGGLE_API_TOKEN")
os.environ["KAGGLE_API_TOKEN"] = TOKEN
try:
    _kopf = dl.read_token()
finally:
    if _alt_env is None:
        os.environ.pop("KAGGLE_API_TOKEN", None)
    else:
        os.environ["KAGGLE_API_TOKEN"] = _alt_env
check("read_token setzt einen User-Agent", "User-Agent" in _kopf)
check("und nicht den von requests",
      "python-requests" not in _kopf["User-Agent"], _kopf["User-Agent"])
check("der User-Agent nennt niemanden persoenlich",
      "@" not in dl.USER_AGENT and "tobias" not in dl.USER_AGENT.lower())

print("\n=== Fehlende Regelzustimmung nennt den Link ===")
hinweis = rm._freigabe_hinweis("playground-series-s5e7", "keine_freigabe")
check("404 nennt die Regel-URL",
      "competitions/playground-series-s5e7/rules" in hinweis, hinweis)
check("403 nennt sie auch",
      "/rules" in rm._freigabe_hinweis("abc", "regeln_fehlen"))
check("anderer Fehler bekommt keinen Regel-Hinweis",
      rm._freigabe_hinweis("abc", "http_500") == "")
check("der Hinweis nennt kein Token",
      "KGAT" not in hinweis and TOKEN not in hinweis)

print("\n=== Metriken: Codes und Richtungen ===")
check("alle Codes haben eine Richtung", set(mk.RICHTUNG) == set(mk.TEXT_ZU_CODE.values()))
check("alle Codes sagen was sie brauchen", set(mk.BRAUCHT) == set(mk.RICHTUNG))
check("alle Codes nennen ihre Aufgaben", set(mk.AUFGABEN) == set(mk.RICHTUNG))

# Jede Metrikangabe der echten Tabelle muss zuzuordnen sein, sonst rechnet
# der Durchlauf spaeter fuer einen Datensatz die falsche Zahl.
overview = rm.read_overview()
geladen = rm.read_features()
unbekannt = []
for slug in geladen:
    try:
        mk.code_fuer_text(overview[slug])
    except KeyError:
        unbekannt.append(overview[slug])
check("alle {} Metrikangaben zugeordnet".format(len(geladen)), not unbekannt, str(unbekannt))

check("R2 mit Hochzahl erkannt", mk.code_fuer_text("R\u00b2") == "r2")
check("R^2 erkannt", mk.code_fuer_text("R^2") == "r2")
check("Gross-/Kleinschreibung egal", mk.code_fuer_text("  auc  ") == "auc")
try:
    mk.code_fuer_text("F1 Score")
    check("unbekannte Metrik wirft Fehler", False, "kein Fehler")
except KeyError as exc:
    check("unbekannte Metrik wirft Fehler", "Unbekannte Metrik" in str(exc))

print("\n=== Metriken: Rechnung ===")
import numpy as np_  # noqa: E402

# Richtige Klasse steht in Zeile 1 auf Rang 1, in Zeile 2 auf Rang 2,
# in Zeile 3 auf Rang 4 - also ausserhalb der ersten drei.
proba = np_.array([
    [0.7, 0.2, 0.1, 0.0],
    [0.2, 0.7, 0.1, 0.0],
    [0.4, 0.3, 0.2, 0.1],
])
erwartet = (1.0 + 0.5 + 0.0) / 3
wert = mk.bewerte("map3", [0, 0, 3], proba, klassen=[0, 1, 2, 3])
check("MAP@3 rechnet 1/Rang", abs(wert - erwartet) < 1e-9, "{:.4f}".format(wert))

check("AUC nimmt die positive Spalte",
      mk.bewerte("auc", [0, 0, 1, 1], np_.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.2, 0.8]])) == 1.0)
check("RMSE bei perfekter Vorhersage 0", mk.bewerte("rmse", [1.0, 2.0], [1.0, 2.0]) == 0.0)
# Ein ungetuntes Regressionsmodell sagt negative Werte vorher, RMSLE
# vertraegt die nicht - abgeschnitten darf es nicht abstuerzen.
check("RMSLE schneidet negative Vorhersagen ab",
      mk.bewerte("rmsle", [0.0, 1.0], [-5.0, 1.0]) == 0.0)
check("Metrik passt nicht zur Aufgabe", not mk.passt_zur_aufgabe("rmse", "binaer"))
check("Metrik passt zur Aufgabe", mk.passt_zur_aufgabe("auc", "binaer"))

print("\n=== Durchlauf: Teilstichprobe ===")
import pandas as pd_  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

X_test = pd_.DataFrame({"a": range(100)})
y_test = pd_.Series([0] * 90 + [1] * 10)
rm.SUBSAMPLE = 20
k1 = rm.verkleinern(X_test, y_test, "binaer")
k2 = rm.verkleinern(X_test, y_test, "binaer")
check("genau SUBSAMPLE Zeilen", len(k1[0]) == 20, str(len(k1[0])))
check("zweimal dieselben Zeilen", list(k1[0].index) == list(k2[0].index))
check("Schichtung erhaelt das Verhaeltnis", k1[1].sum() == 2, str(k1[1].sum()))
check("kleiner Datensatz bleibt ganz", len(rm.verkleinern(X_test.head(5), y_test.head(5), "binaer")[0]) == 5)
check("Deckel schlaegt SUBSAMPLE", len(rm.verkleinern(X_test, y_test, "binaer", 40)[0]) == 40,
      str(len(rm.verkleinern(X_test, y_test, "binaer", 40)[0])))

print("\n=== Durchlauf: Deckel und Variantenname ===")
# Die Deckelung steht nur im Variantennamen. Geht die Umrechnung schief,
# landen zwei verschiedene Zeilenzahlen unter demselben Namen - und die
# Auswertung, die nach Variante filtert, mischt sie, ohne zu murren.
check("Vorgabe heisst n10000", rm.variante_name(10000) == "n10000", rm.variante_name(10000))
check("0 heisst voll", rm.variante_name(0) == "voll", rm.variante_name(0))
check("20000 heisst n20000", rm.variante_name(20000) == "n20000", rm.variante_name(20000))
check("negativ wird abgelehnt",
      _wirft(lambda: rm.variante_name(-1), ValueError))
check("Deckel aus n10000", rm.deckel_fuer("n10000") == 10000, str(rm.deckel_fuer("n10000")))
check("Deckel aus voll ist 0", rm.deckel_fuer("voll") == 0, str(rm.deckel_fuer("voll")))
check("Deckel aus n20000", rm.deckel_fuer("n20000") == 20000, str(rm.deckel_fuer("n20000")))
check("unbekannte Variante wird abgelehnt",
      _wirft(lambda: rm.deckel_fuer("gross"), ValueError))
check("leere Variante wird abgelehnt",
      _wirft(lambda: rm.deckel_fuer(""), ValueError))
check("Hin und zurueck trifft sich",
      all(rm.deckel_fuer(rm.variante_name(d)) == d
          for d in (0, 1, 2190, 10000, 20000, 50000)))
# Zwei verschiedene Deckel duerfen nie denselben Namen bekommen.
check("verschiedene Deckel, verschiedene Namen",
      len({rm.variante_name(d) for d in (0, 10000, 20000, 50000)}) == 4)

print("\n=== Durchlauf: Pakete vorab pruefen ===")
# Ein vergessenes 'pip install tabdpt' hat einmal 34 Fehlerzeilen erzeugt,
# und weil --laden vorher greift, wurde fuer jede erst der Datensatz
# heruntergeladen. Das muss vor dem ersten Datensatz auffallen.
import importlib.util as _ilu  # noqa: E402

check("rf und xgb gehen durch", rm.pakete_pruefen(["rf", "xgb"]) is None)
# Auf einem Rechner, auf dem tabdpt installiert ist, darf die Pruefung
# natuerlich nicht abbrechen - dann ist das hier nichts zu testen.
check("fehlendes Paket bricht ab",
      _wirft(lambda: rm.pakete_pruefen(["tabdpt"]), SystemExit)
      or _ilu.find_spec("tabdpt") is not None)
try:
    rm.pakete_pruefen(["tabdpt", "tabfm"])
    _meldung = ""
except SystemExit as exc:
    _meldung = str(exc)
check("Meldung nennt beide Pakete und pip",
      _meldung == "" or ("tabdpt" in _meldung and "tabfm" in _meldung
                         and "pip install" in _meldung), _meldung[:60])
check("unbekannter Modellname stoert nicht",
      rm.pakete_pruefen(["rf", "gibtsnicht"]) is None)

print("\n=== Durchlauf: Karte fuer TabDPT pruefen ===")
# TabDPT laesst voreingestellt nur FlashAttention zu, und die gibt es erst ab
# Rechenfaehigkeit 8.0. Auf einer T4 brach jeder Datensatz mit "No available
# kernel" ab. Das muss vor dem ersten Datensatz auffallen.
import sys as _sys  # noqa: E402
import types as _types  # noqa: E402


def _torch_mit(faehigkeit, cuda=True):
    """Winziger torch-Ersatz, der nur sagt, was fuer eine Karte da ist."""
    stub = _types.ModuleType("torch")
    stub.cuda = _types.SimpleNamespace(
        is_available=lambda: cuda,
        get_device_capability=lambda i=0: faehigkeit,
        get_device_name=lambda i=0: "Testkarte",
    )
    return stub


def _mit_karte(faehigkeit, modelle, cuda=True):
    echt = _sys.modules.get("torch")
    _sys.modules["torch"] = _torch_mit(faehigkeit, cuda)
    try:
        return rm.karte_pruefen(modelle)
    finally:
        if echt is None:
            _sys.modules.pop("torch", None)
        else:
            _sys.modules["torch"] = echt


check("ohne tabdpt keine Pruefung", _mit_karte((7, 5), ["rf", "tabfm"]) is None)
check("T4 bricht ab",
      _wirft(lambda: _mit_karte((7, 5), ["tabdpt"]), SystemExit))
check("L4 geht durch", _mit_karte((8, 9), ["tabdpt"]) is None)
check("A100 geht durch", _mit_karte((8, 0), ["tabdpt"]) is None)
check("ohne CUDA keine Pruefung",
      _mit_karte((7, 5), ["tabdpt"], cuda=False) is None)
try:
    _mit_karte((7, 5), ["tabdpt"])
    _k = ""
except SystemExit as exc:
    _k = str(exc)
check("Meldung nennt beide Auswege",
      "L4" in _k and "--tabdpt-ohne-flash" in _k, _k[:50])

rm.TABDPT_FLASH = False
check("ohne flash keine Pruefung", _mit_karte((7, 5), ["tabdpt"]) is None)
check("flashnein steht in der Version",
      "flashnein" in rm.modell_version("tabdpt"), rm.modell_version("tabdpt"))
rm.TABDPT_FLASH = True
check("flashja steht in der Version",
      "flashja" in rm.modell_version("tabdpt"), rm.modell_version("tabdpt"))

print("\n=== Durchlauf: TabICL ===")
# TabICL ist der Ausweg, wenn keine Karte mit Rechenfaehigkeit 8.0 zu haben
# ist: Es erzwingt keinen Attention-Kern. Darum darf karte_pruefen() hier
# gerade NICHT abbrechen - sonst waere der Ausweg zugemauert.
check("TabICL steht in MODELLE", "tabicl" in rm.MODELLE, str(rm.MODELLE))
check("TabICL auf T4 wird nicht abgelehnt",
      _mit_karte((7, 5), ["tabicl"]) is None)
check("TabICL und TabDPT zusammen brechen ab",
      _wirft(lambda: _mit_karte((7, 5), ["tabicl", "tabdpt"]), SystemExit))
check("Paketpruefung kennt tabicl",
      rm.PAKET_FUER.get("tabicl") == "tabicl", str(rm.PAKET_FUER.get("tabicl")))

rm.TABICL_ENSEMBLE = 8
rm._TABICL_BATCH_JETZT = 8
rm._TABICL_CKPT_JETZT = "tabicl-classifier-v2-20260212.ckpt"
check("Version nennt Ensemble, Buendel und Gewichtsdatei",
      rm.modell_version("tabicl").endswith(
          "ens8 batch8 tabicl-classifier-v2-20260212.ckpt"),
      rm.modell_version("tabicl"))


class _TabICLNachbildung:
    """Nimmt die Schalter an und merkt sie, laedt aber nichts."""

    def __init__(self, **schalter):
        self.schalter = schalter
        self.checkpoint_version = ("tabicl-regressor-v2-20260212.ckpt"
                                   if self.ist_regressor
                                   else "tabicl-classifier-v2-20260212.ckpt")

    ist_regressor = False


class _TabICLRegNachbildung(_TabICLNachbildung):
    ist_regressor = True


_tabicl_stub = _types.ModuleType("tabicl")
_tabicl_stub.TabICLClassifier = _TabICLNachbildung
_tabicl_stub.TabICLRegressor = _TabICLRegNachbildung
_sys.modules["tabicl"] = _tabicl_stub
try:
    rm.TABICL_ENSEMBLE = 8
    rm._TABICL_BATCH_JETZT = 4
    k = rm.modell("tabicl", "binaer")
    check("Klassifikator fuer Klassifikation", not k.ist_regressor)
    check("Ensemble wird uebergeben", k.schalter["n_estimators"] == 8,
          str(k.schalter))
    check("Buendelgroesse wird uebergeben", k.schalter["batch_size"] == 4,
          str(k.schalter))
    check("Startwert wird gesetzt", k.schalter["random_state"] == rm.SEED,
          str(k.schalter.get("random_state")))
    check("verbose aus", k.schalter["verbose"] is False)
    check("device bleibt offen", "device" not in k.schalter, str(k.schalter))
    check("Gewichtsdatei gemerkt",
          rm._TABICL_CKPT_JETZT == "tabicl-classifier-v2-20260212.ckpt",
          rm._TABICL_CKPT_JETZT)
    r = rm.modell("tabicl", "regression")
    check("Regressor fuer Regression", r.ist_regressor)
    check("Gewichtsdatei des Regressors in der Version",
          "regressor-v2" in rm.modell_version("tabicl"),
          rm.modell_version("tabicl"))
finally:
    _sys.modules.pop("tabicl", None)


print("\n=== Durchlauf: Token vorab pruefen ===")
# read_token() beendet das Programm mit sys.exit, also SystemExit - und das
# ist keine Exception. Das "except Exception" um hole_daten() faengt es
# nicht, der Lauf stirbt beim ersten fehlenden Datensatz ohne eine Zeile.
# In Colab ist die Meldung dabei unsichtbar, weil subprocess auf
# Dateideskriptor 1 schreibt. Deshalb: vorher laut.
_token_umgebung = os.environ.get("KAGGLE_API_TOKEN")
_daten_vorher = rm.DATA_DIR
_pt_vorher, _ht_vorher = dl.PROJECT_TOKEN_FILE, dl.TOKEN_FILE
dl.PROJECT_TOKEN_FILE = WORK / "kein_projekt_token"
dl.TOKEN_FILE = WORK / "kein_home_token"
rm.DATA_DIR = WORK / "tokendaten"
(rm.DATA_DIR / "da").mkdir(parents=True, exist_ok=True)
(rm.DATA_DIR / "da" / "train.csv").write_text("a;b\n1;2\n", encoding="utf-8")
try:
    os.environ.pop("KAGGLE_API_TOKEN", None)

    check("ohne --laden wird nichts geprueft",
          rm.token_pruefen(False, ["fehlt1", "fehlt2"]) is None)
    check("liegen die Daten schon da, braucht es kein Token",
          rm.token_pruefen(True, ["da"]) is None)

    try:
        rm.token_pruefen(True, ["da", "fehlt1", "fehlt2"])
        check("fehlendes Token bricht vorab ab", False, "kein Abbruch")
    except SystemExit as grund:
        text = str(grund)
        check("fehlendes Token bricht vorab ab", True)
        check("die Meldung nennt die Zahl der fehlenden Datensaetze",
              "Betroffen sind 2 Datensaetze" in text, text[-200:])
        check("die Meldung nennt den ersten fehlenden",
              "fehlt1" in text, text[-200:])
        check("die Meldung nennt den Datenordner",
              str(rm.DATA_DIR) in text, text[-200:])
        check("die Anleitung von read_token bleibt erhalten",
              "KGAT_" in text, text[:120])

    try:
        rm.token_pruefen(True, ["da", "fehlt1"])
        check("Einzahl bei einem Datensatz", False, "kein Abbruch")
    except SystemExit as grund:
        check("Einzahl bei einem Datensatz",
              "Betroffen ist 1 Datensatz" in str(grund), str(grund)[-120:])

    os.environ["KAGGLE_API_TOKEN"] = TOKEN
    check("mit Token laeuft es durch",
          rm.token_pruefen(True, ["da", "fehlt1"]) is None)
    # Das Token darf in keiner Meldung landen, auch nicht gekuerzt.
    os.environ.pop("KAGGLE_API_TOKEN", None)
    dl.PROJECT_TOKEN_FILE.write_text(TOKEN, encoding="utf-8")
    try:
        rm.token_pruefen(True, ["fehlt1"])
        check("Token aus der Datei genuegt ebenfalls", True)
    except SystemExit as grund:
        check("Token aus der Datei genuegt ebenfalls", False, str(grund)[:80])
    dl.PROJECT_TOKEN_FILE.unlink()
    try:
        rm.token_pruefen(True, ["fehlt1"])
        check("ohne Datei wieder Abbruch", False, "kein Abbruch")
    except SystemExit as grund:
        check("das Token steht nicht in der Meldung",
              TOKEN not in str(grund) and TOKEN[5:15] not in str(grund))
finally:
    dl.PROJECT_TOKEN_FILE, dl.TOKEN_FILE = _pt_vorher, _ht_vorher
    rm.DATA_DIR = _daten_vorher
    if _token_umgebung is None:
        os.environ.pop("KAGGLE_API_TOKEN", None)
    else:
        os.environ["KAGGLE_API_TOKEN"] = _token_umgebung


print("\n=== Durchlauf: TabPFN oberhalb der Vortrainingsgrenze ===")
# Zwei verschiedene Decken, die in einer Leiter leicht verwechselt werden:
# Die Weigerung des Pakets (TabPFNValidationError) kommt bei einer festen
# Zeilenzahl, der Speicherfehler der Karte kommt dort, wo die Karte endet.
# Nur die zweite ist eine Aussage ueber die Last. Der Schalter trennt sie.


class _TabPFNNachbildung:
    def __init__(self, **schalter):
        self.schalter = dict(schalter)

    @classmethod
    def create_default_for_version(cls, version):
        bau = cls()
        bau.schalter["version"] = version
        return bau

    def set_params(self, **neue):
        self.schalter.update(neue)
        return self


class _TabPFNRegNachbildung(_TabPFNNachbildung):
    pass


_tabpfn_stub = _types.ModuleType("tabpfn")
_tabpfn_stub.__version__ = "9.2.0"
_tabpfn_stub.TabPFNClassifier = _TabPFNNachbildung
_tabpfn_stub.TabPFNRegressor = _TabPFNRegNachbildung
_tabpfn_konst = _types.ModuleType("tabpfn.constants")
_tabpfn_konst.ModelVersion = {"V3_5": "v3.5", "V2": "v2"}
_tabpfn_stub.constants = _tabpfn_konst
_sys.modules["tabpfn"] = _tabpfn_stub
_sys.modules["tabpfn.constants"] = _tabpfn_konst
_grenzen_vorher = rm.TABPFN_GRENZEN_AUS
try:
    check("Voreinstellung laesst die Grenze stehen",
          _grenzen_vorher is False, str(_grenzen_vorher))
    rm.TABPFN_GRENZEN_AUS = False
    k = rm.modell("tabpfn", "binaer")
    check("ohne Schalter wird die Grenze nicht angetastet",
          "ignore_pretraining_limits" not in k.schalter, str(k.schalter))
    check("ohne Schalter kein Vermerk in der Version",
          "grenzenaus" not in rm.modell_version("tabpfn"),
          rm.modell_version("tabpfn"))

    rm.TABPFN_GRENZEN_AUS = True
    k = rm.modell("tabpfn", "binaer")
    check("mit Schalter rechnet TabPFN weiter",
          k.schalter.get("ignore_pretraining_limits") is True, str(k.schalter))
    check("Startwert bleibt gesetzt",
          k.schalter.get("random_state") == rm.SEED,
          str(k.schalter.get("random_state")))
    check("Schalter steht in der Version",
          rm.modell_version("tabpfn").endswith("V3_5 grenzenaus"),
          rm.modell_version("tabpfn"))
    r = rm.modell("tabpfn", "regression")
    check("auch der Regressor rechnet weiter",
          r.schalter.get("ignore_pretraining_limits") is True,
          str(r.schalter))

    # Greift der Schalter nicht, muss das auffallen statt stillzuhalten:
    # sonst kaeme die Weigerung des Pakets und saehe wie eine Decke aus.
    class _Stur(_TabPFNNachbildung):
        def set_params(self, **neue):
            if "ignore_pretraining_limits" in neue:
                raise ValueError("kennt den Schalter nicht")
            return super().set_params(**neue)

    _tabpfn_stub.TabPFNClassifier = _Stur
    check("ein Paket ohne diesen Schalter bricht ab",
          _wirft(lambda: rm.modell("tabpfn", "binaer"), ValueError))
    _tabpfn_stub.TabPFNClassifier = _TabPFNNachbildung
finally:
    rm.TABPFN_GRENZEN_AUS = _grenzen_vorher
    _sys.modules.pop("tabpfn", None)
    _sys.modules.pop("tabpfn.constants", None)


print("\n=== Durchlauf: Spitze im Grafikspeicher ===")
# Die Zahl beantwortet, wie weit es bis zur Kante ist. Eine Laufzeit allein
# sagt das nicht: Ein Lauf kann schnell sein und trotzdem einen Schritt vor
# dem Speicherfehler stehen.


def _torch_speicher(bytes_belegt, cuda=True, karte="Tesla T4",
                    karte_bytes=15 * 1024 ** 3):
    stub = _types.ModuleType("torch")
    stand = {"zurueckgesetzt": 0}
    stub.cuda = _types.SimpleNamespace(
        is_available=lambda: cuda,
        max_memory_allocated=lambda: bytes_belegt,
        get_device_properties=lambda i: _types.SimpleNamespace(
            name=karte, total_memory=karte_bytes),
        reset_peak_memory_stats=lambda: stand.__setitem__(
            "zurueckgesetzt", stand["zurueckgesetzt"] + 1),
    )
    return stub, stand


_echt_torch = _sys.modules.get("torch")
_stub, _stand = _torch_speicher(3 * 1024 ** 3)
_sys.modules["torch"] = _stub
try:
    check("GiB werden aus Bytes gerechnet",
          abs(rm.gpu_spitze_lesen("tabicl") - 3.0) < 1e-9,
          str(rm.gpu_spitze_lesen("tabicl")))
    check("rf misst nichts", rm.gpu_spitze_lesen("rf") == 0.0)
    check("xgb misst nichts", rm.gpu_spitze_lesen("xgb") == 0.0)
    rm.gpu_spitze_zuruecksetzen("tabicl")
    check("Zaehler wird zurueckgesetzt", _stand["zurueckgesetzt"] == 1,
          str(_stand))
    rm.gpu_spitze_zuruecksetzen("rf")
    check("fuer rf wird nichts zurueckgesetzt", _stand["zurueckgesetzt"] == 1,
          str(_stand))
    for m in ("tabpfn", "tabfm", "tabdpt", "tabicl"):
        if rm.gpu_spitze_lesen(m) == 0.0:
            check("Fundamentmodell " + m + " wird gemessen", False)
            break
    else:
        check("alle vier Fundamentmodelle werden gemessen", True)

    # Ohne die Karte ist eine Spitze nicht zu lesen: 15,38 GiB sind auf einer
    # T4 unmoeglich und auf einer L4 noch die Haelfte Luft.
    check("Karte nennt Namen und Groesse",
          rm.gpu_karte("tabicl") == "Tesla T4 15.00 GiB",
          rm.gpu_karte("tabicl"))
    check("rf fragt die Karte nicht", rm.gpu_karte("rf") == "")
    _stub_l4, _ = _torch_speicher(16 * 1024 ** 3, karte="NVIDIA L4",
                                  karte_bytes=22 * 1024 ** 3)
    _sys.modules["torch"] = _stub_l4
    check("eine andere Karte wird auch so genannt",
          rm.gpu_karte("tabfm") == "NVIDIA L4 22.00 GiB", rm.gpu_karte("tabfm"))
    _sys.modules["torch"] = _stub

    _stub_ohne, _ = _torch_speicher(3 * 1024 ** 3, cuda=False)
    _sys.modules["torch"] = _stub_ohne
    check("ohne CUDA keine Zahl", rm.gpu_spitze_lesen("tabicl") == 0.0)
    check("ohne CUDA keine Karte", rm.gpu_karte("tabicl") == "")

    # Wirft die Karte beim Auslesen, darf das den Lauf nicht kosten.
    _kaputt = _types.ModuleType("torch")
    _kaputt.cuda = _types.SimpleNamespace(
        is_available=lambda: True,
        max_memory_allocated=lambda: 1 / 0,
        get_device_properties=lambda i: 1 / 0,
        reset_peak_memory_stats=lambda: None,
    )
    _sys.modules["torch"] = _kaputt
    check("Fehler beim Auslesen wird geschluckt",
          rm.gpu_spitze_lesen("tabicl") == 0.0)
    check("Fehler beim Kartennamen wird geschluckt",
          rm.gpu_karte("tabicl") == "")
    # Ist torch gar nicht geladen, darf nichts es nachladen: Sonst dauert
    # ein rf-Lauf ohne Karte ploetzlich Sekunden laenger.
    _sys.modules.pop("torch", None)
    check("ohne geladenes torch keine Zahl",
          rm.gpu_spitze_lesen("tabicl") == 0.0)
    check("ohne geladenes torch keine Karte", rm.gpu_karte("tabicl") == "")
    check("ohne geladenes torch wird torch nicht nachgeladen",
          "torch" not in _sys.modules)
finally:
    _sys.modules.pop("torch", None)
    if _echt_torch is not None:
        _sys.modules["torch"] = _echt_torch

print("\n=== Durchlauf: ganze Kette auf Minidaten ===")
mini = WORK / "mdata" / "mini"
mini.mkdir(parents=True, exist_ok=True)
rows_mini = ["id,zahl,text,ziel"]
for i in range(60):
    ziel = i % 2
    zahl = "" if i == 5 else str(ziel * 10 + i % 3)  # eine Luecke fuer den Imputer
    rows_mini.append("{},{},{},{}".format(i, zahl, "a" if i % 3 else "b", ziel))
(mini / "train.csv").write_text("\n".join(rows_mini) + "\n", encoding="utf-8")

rm.DATA_DIR = WORK / "mdata"
rm.OUT_FILE = WORK / "ergebnisse.csv"
rm.FOLDS = 3
rm.SUBSAMPLE = 10_000
zeile_mini = {"aufgabe_vermutet": "binaer", "zielspalte": "ziel", "n_zeilen": "60"}

ergebnis = rm.rechne("mini", "rf", "n10000", zeile_mini, "AUC")
check("Status ok", ergebnis["status"] == "ok", str(ergebnis.get("hinweis")))
check("id wird nicht als Feature gezaehlt", ergebnis["n_features"] == 2, str(ergebnis["n_features"]))
check("Luecke bricht nichts", ergebnis["n_zeilen_genutzt"] == 60, str(ergebnis["n_zeilen_genutzt"]))
check("3 Foldwerte", len(ergebnis["werte_folds"].split("|")) == 3, ergebnis["werte_folds"])
check("AUC ueber Zufall", ergebnis["wert_mittel"] > 0.7, str(ergebnis["wert_mittel"]))
check("Richtung mitgeschrieben", ergebnis["richtung"] == 1)

ergebnis_xgb = rm.rechne("mini", "xgb", "n10000", zeile_mini, "AUC")
check("XGBoost laeuft auch", ergebnis_xgb["status"] == "ok", str(ergebnis_xgb.get("hinweis")))

# Ein anderer Deckel muss wirklich greifen, nicht nur anders heissen.
ergebnis_n20 = rm.rechne("mini", "rf", "n20", zeile_mini, "AUC")
check("fremder Deckel greift", ergebnis_n20["n_zeilen_genutzt"] == 20,
      str(ergebnis_n20["n_zeilen_genutzt"]))
check("Variante steht in der Zeile", ergebnis_n20["variante"] == "n20",
      ergebnis_n20["variante"])
ergebnis_voll = rm.rechne("mini", "rf", "voll", zeile_mini, "AUC")
check("voll nimmt alle Zeilen", ergebnis_voll["n_zeilen_genutzt"] == 60,
      str(ergebnis_voll["n_zeilen_genutzt"]))

print("\n=== Durchlauf: Wiederaufnahme ===")
check("vorher nichts fertig", rm.read_done() == set(), str(rm.read_done()))
rm.append_row(ergebnis)
rm.append_row(ergebnis_xgb)
fertig = rm.read_done()
check("beide Kombinationen erkannt",
      fertig == {("mini", "rf", "n10000"), ("mini", "xgb", "n10000")}, str(sorted(fertig)))
check("andere Variante gilt nicht als fertig", ("mini", "rf", "voll") not in fertig)
with open(rm.OUT_FILE, newline="", encoding="utf-8-sig") as handle:
    zeilen_erg = list(csv.DictReader(handle, delimiter=";"))
check("Kopfzeile nur einmal", len(zeilen_erg) == 2, str(len(zeilen_erg)))

# Ein Lauf ohne TABPFN_TOKEN schreibt fuer jeden Datensatz eine Fehlerzeile.
# Wuerden die als fertig gelten, liefe der naechste Lauf nach dem Eintragen
# des Tokens ins Leere und die Tabelle bliebe ohne TabPFN.
rm.append_row({
    "slug": "mini", "modell": "tabpfn", "variante": "n10000",
    "status": "fehler", "hinweis": "TabPFNLicenseError: kein Token",
})
fertig_nach_fehler = rm.read_done()
check("Fehlerzeile gilt nicht als fertig",
      ("mini", "tabpfn", "n10000") not in fertig_nach_fehler,
      str(sorted(fertig_nach_fehler)))
check("erfolgreiche Zeilen bleiben fertig",
      ("mini", "rf", "n10000") in fertig_nach_fehler)

print("\n=== Durchlauf: unpassende Metrik wird gemeldet ===")
schief = rm.rechne("mini", "rf", "n10000", zeile_mini, "RMSE")
check("Status metrik_passt_nicht", schief["status"] == "metrik_passt_nicht", schief["status"])
check("nichts gerechnet", schief["wert_mittel"] == "")

print("\n=== Durchlauf: Umgebung wird festgehalten ===")
check("umgebung ist Ergebnisspalte", "umgebung" in rm.COLUMNS)
u = rm.umgebung()
check("Umgebung nennt beide Versionen",
      "skl" in u and "xgb" in u and "py" in u, u)
check("Umgebung steht in der Ergebniszeile", ergebnis["umgebung"] == u, ergebnis["umgebung"])

print("\n=== Durchlauf: Grafikspeicher ===")
# Ein vollgelaufener Grafikspeicher muss erkannt werden, ohne torch zu
# importieren - sonst braeuchte auch ein Lauf mit nur rf und xgb torch.


class _Knapp(Exception):
    pass


_Knapp.__name__ = "OutOfMemoryError"
check("OutOfMemoryError wird erkannt", rm._ist_speichermangel(_Knapp("irgendwas")))
check("Meldung im Text wird erkannt",
      rm._ist_speichermangel(RuntimeError("CUDA out of memory. Tried to allocate")))
check("gewoehnlicher Fehler gilt nicht als Speichermangel",
      not rm._ist_speichermangel(ValueError("Spalte fehlt")))
# Ohne torch in sys.modules darf das Freigeben nichts tun und nicht scheitern.
check("Freigeben laeuft ohne torch durch", rm.gpu_speicher_freigeben() is None)
check("GPU-Bericht schweigt ohne Fundamentmodell", rm.gpu_bericht(["rf", "xgb"]) is None)
# Die Buendelgroesse gehoert in die Version, auch wenn der Versuch scheitert.
rm._TABFM_BATCH_JETZT = 4
check("Buendelgroesse steht in der Version",
      rm.modell_version("tabfm") == "tabfm v1.0.0 bfloat16 batch4 chunkauto", rm.modell_version("tabfm"))
check("Version bleibt leer statt zu scheitern", rm._version_ruhig("gibtesnicht") == "")

# Rueckfall: zweimal zu wenig Speicher, dann klappt es mit einem Viertel.
rm.TABFM_BATCH = 8
versuche = []
echt_rechne = rm.rechne


def _rechne_knapp(slug, name, variante, zeile, metrik_text):
    versuche.append(rm._TABFM_BATCH_JETZT)
    if len(versuche) < 3:
        raise _Knapp("CUDA out of memory. Tried to allocate 23.84 GiB")
    return {"slug": slug, "modell": name, "status": "ok",
            "modell_version": rm.modell_version(name)}


rm.rechne = _rechne_knapp
try:
    zeile = rm.rechne_mit_rueckfall("mini", "tabfm", "n10000", {}, "AUC")
finally:
    rm.rechne = echt_rechne
check("halbiert bis es passt", versuche == [8, 4, 2], str(versuche))
check("Rueckfall liefert ein Ergebnis", zeile["status"] == "ok", str(zeile))
check("die benutzte Buendelgroesse steht in der Zeile",
      zeile["modell_version"] == "tabfm v1.0.0 bfloat16 batch2 chunkauto", zeile["modell_version"])

# Bei 1 ist Schluss - sonst laeuft die Schleife endlos.
versuche_bis_eins = []


def _rechne_immer_knapp(slug, name, variante, zeile, metrik_text):
    versuche_bis_eins.append(rm._TABFM_BATCH_JETZT)
    raise _Knapp("CUDA out of memory")


rm.rechne = _rechne_immer_knapp
try:
    zeile = rm.rechne_mit_rueckfall("mini", "tabfm", "n10000", {}, "AUC")
finally:
    rm.rechne = echt_rechne
check("gibt bei batch1 auf", versuche_bis_eins == [8, 4, 2, 1], str(versuche_bis_eins))
check("dann steht fehler in der Zeile", zeile["status"] == "fehler", str(zeile))
check("die Fehlerzeile haelt die Buendelgroesse fest",
      zeile["modell_version"] == "tabfm v1.0.0 bfloat16 batch1 chunkauto", zeile["modell_version"])

# Ein Fehler, der nichts mit Speicher zu tun hat, wird nicht wiederholt.
andere = []


def _rechne_kaputt(slug, name, variante, zeile, metrik_text):
    andere.append(1)
    raise ValueError("Spalte fehlt")


rm.rechne = _rechne_kaputt
try:
    zeile = rm.rechne_mit_rueckfall("mini", "tabfm", "n10000", {}, "AUC")
finally:
    rm.rechne = echt_rechne
check("anderer Fehler wird nicht wiederholt", len(andere) == 1, str(len(andere)))
check("und landet als fehler in der Zeile",
      zeile["status"] == "fehler" and "ValueError" in zeile["hinweis"], str(zeile))

# Bei rf und xgb gibt es nichts zu halbieren.
rf_versuche = []


def _rechne_rf_knapp(slug, name, variante, zeile, metrik_text):
    rf_versuche.append(1)
    raise _Knapp("CUDA out of memory")


rm.rechne = _rechne_rf_knapp
try:
    rm.rechne_mit_rueckfall("mini", "rf", "n10000", {}, "AUC")
finally:
    rm.rechne = echt_rechne
check("bei rf wird nicht halbiert", len(rf_versuche) == 1, str(len(rf_versuche)))

# Haeppchengroessen: die Namen stammen aus TabFMs model.py. row_chunk_size
# sitzt auf CellEmbedder und RowInteraction, ffn_chunk_size auf
# MultiheadAttentionBlock, col_chunk_size auf ColEmbedding - und col soll
# ausdruecklich nicht angefasst werden.


class _Baustein:
    def __init__(self, **knoepfe):
        for k, v in knoepfe.items():
            setattr(self, k, v)


class _Modell:
    def __init__(self, teile):
        self._teile = teile

    def modules(self):
        return list(self._teile)


zelle = _Baustein(row_chunk_size=4096)
reihe = _Baustein(row_chunk_size=4096)
spalte = _Baustein(col_chunk_size=16)
block_a = _Baustein(ffn_chunk_size=8192)
block_b = _Baustein(ffn_chunk_size=8192)
ohne = _Baustein()
modell = _Modell([zelle, reihe, spalte, block_a, block_b, ohne])

getroffen = rm.tabfm_chunks_setzen(modell, 1024)
check("alle Haeppchenknoepfe getroffen", getroffen == 4, str(getroffen))
check("row auf den gewuenschten Wert",
      (zelle.row_chunk_size, reihe.row_chunk_size) == (1024, 1024))
check("ffn auf das Doppelte",
      (block_a.ffn_chunk_size, block_b.ffn_chunk_size) == (2048, 2048))
check("col bleibt unberuehrt", spalte.col_chunk_size == 16)
check("Baustein ohne Knopf stoert nicht", not hasattr(ohne, "row_chunk_size"))
check("leeres Modell meldet null", rm.tabfm_chunks_setzen(_Modell([]), 1024) == 0)

# Die Voreinstellung 4096 ist laut Quelltext fuer 40 GB gewaehlt.
check("T4 bekommt kleine Haeppchen", rm.tabfm_chunk_waehlen(14.56) == 1024,
      str(rm.tabfm_chunk_waehlen(14.56)))
check("L4 bekommt mittlere", rm.tabfm_chunk_waehlen(24.0) == 2048,
      str(rm.tabfm_chunk_waehlen(24.0)))
check("A100 behaelt die Voreinstellung", rm.tabfm_chunk_waehlen(40.0) == 4096,
      str(rm.tabfm_chunk_waehlen(40.0)))

# Praezision und Haeppchen gehoeren in die Version, weil die Praezision das
# Ergebnis aendert und Zeilen sonst stillschweigend gemischt wuerden.
rm._TABFM_BATCH_JETZT = 8
rm._TABFM_CHUNK_JETZT = 1024
check("Version nennt Praezision, Buendel und Haeppchen",
      rm.modell_version("tabfm") == "tabfm v1.0.0 bfloat16 batch8 chunk1024",
      rm.modell_version("tabfm"))
rm.TABFM_DTYPE = "float32"
check("andere Praezision ergibt andere Version",
      rm.modell_version("tabfm") == "tabfm v1.0.0 float32 batch8 chunk1024",
      rm.modell_version("tabfm"))
rm.TABFM_DTYPE = "bfloat16"
rm._TABFM_CHUNK_JETZT = 0
check("ohne gesetzte Haeppchen steht auto",
      rm.modell_version("tabfm").endswith("chunkauto"), rm.modell_version("tabfm"))
rm._TABFM_BATCH_JETZT = rm.TABFM_BATCH
rm._TABFM_BATCH_JETZT = rm.TABFM_BATCH
rm._TABFM_BATCH_JETZT = rm.TABFM_BATCH

print("\n=== Durchlauf: TabDPT-Huelle ===")
# TabDPT nimmt seine Schalter in predict(), nicht im Konstruktor, besteht auf
# numpy und gibt bei der Klassifikation Klassenindizes zurueck. Die Huelle
# glaettet das; getestet wird gegen eine Nachbildung, damit hier kein
# fremdes Modell geladen werden muss.


class _TabDPTNachbildung:
    """Haelt fest, womit sie aufgerufen wurde, und besteht auf numpy."""

    def __init__(self):
        self.gefittet = None
        self.aufrufe = []

    def fit(self, X, y):
        assert isinstance(X, np_.ndarray), "X must be a numpy array"
        assert isinstance(y, np_.ndarray), "y must be a numpy array"
        self.gefittet = (X, y)
        return self

    def predict(self, X, **kwargs):
        self.aufrufe.append(("predict", kwargs))
        # Wie das echte TabDPT: Klassenindizes, nicht Klassennamen.
        return np_.zeros(len(X), dtype=int)

    def ensemble_predict_proba(self, X, **kwargs):
        self.aufrufe.append(("ensemble_predict_proba", kwargs))
        return np_.tile([0.7, 0.2, 0.1], (len(X), 1))

    def predict_proba(self, X, **kwargs):
        self.aufrufe.append(("predict_proba", kwargs))
        raise AssertionError("predict_proba waere ein Durchgang ohne Ensemble")


# y kommt als pandas-Series aus dem Fold und hat eine Luecke: Klasse 2 fehlt.
X_mini = pd_.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [0.0, 1.0, 0.0, 1.0]})
y_mini = pd_.Series([0, 1, 3, 3])

nach = _TabDPTNachbildung()
huelle = rm.TabDPTHuelle(nach, "classification", n_ensembles=8)
huelle.fit(X_mini, y_mini)

check("fit bekommt numpy statt pandas",
      isinstance(nach.gefittet[0], np_.ndarray)
      and isinstance(nach.gefittet[1], np_.ndarray))
check("classes_ haelt die echten Klassen",
      list(huelle.classes_) == [0, 1, 3], str(huelle.classes_))
check("Luecke in den Klassen wird geschlossen",
      sorted(set(nach.gefittet[1].tolist())) == [0, 1, 2],
      str(nach.gefittet[1]))

# predict gibt Indizes zurueck, die Huelle muss sie zurueckuebersetzen.
vorhersage = huelle.predict(X_mini)
check("Klassenindizes werden zu Klassen", list(vorhersage) == [0, 0, 0, 0],
      str(vorhersage))

nach2 = _TabDPTNachbildung()
h2 = rm.TabDPTHuelle(nach2, "classification", n_ensembles=4)
h2.fit(X_mini, pd_.Series([0, 1, 2, 2]))
h2.predict(X_mini)
check("predict nimmt die Schalter mit",
      nach2.aufrufe[-1][1] == {"n_ensembles": 4, "seed": rm.SEED},
      str(nach2.aufrufe[-1]))

# Der wichtigste Punkt: Wahrscheinlichkeiten muessen ueber
# ensemble_predict_proba laufen. predict_proba kennt kein n_ensembles und
# waere ein einzelner Durchgang, also ein anderes Modell.
h2.predict_proba(X_mini)
check("Wahrscheinlichkeiten gehen ueber das Ensemble",
      nach2.aufrufe[-1][0] == "ensemble_predict_proba",
      nach2.aufrufe[-1][0])

# Startwert: ohne ihn waere das Ensemble nicht wiederholbar.
check("der Startwert wird immer mitgegeben",
      all(k[1].get("seed") == rm.SEED for k in nach2.aufrufe
          if k[0] != "predict_proba"))

# 0 und None heissen 'Voreinstellung der Bibliothek' und werden weggelassen,
# damit TabDPT seine eigenen Vorgaben benutzt.
h3 = rm.TabDPTHuelle(_TabDPTNachbildung(), "classification",
                     context_size=None, batch_size=None)
check("Voreinstellungen werden nicht ueberschrieben",
      set(h3._schalter()) == {"n_ensembles", "seed"}, str(h3._schalter()))
h4 = rm.TabDPTHuelle(_TabDPTNachbildung(), "classification",
                     context_size=2048, batch_size=512)
check("gesetzte Werte werden durchgegeben",
      h4._schalter()["context_size"] == 2048
      and h4._schalter()["batch_size"] == 512, str(h4._schalter()))

# Regression: kein classes_, y als Fliesskommazahl.
nachr = _TabDPTNachbildung()
hr = rm.TabDPTHuelle(nachr, "regression")
hr.fit(X_mini, pd_.Series([1.5, 2.5, 3.5, 4.5]))
check("Regression setzt kein classes_", not hasattr(hr, "classes_"))
check("Regression fittet auf Fliesskommazahlen",
      nachr.gefittet[1].dtype.kind == "f", str(nachr.gefittet[1].dtype))

# Ohne ein Attribut mit Unterstrich am Ende haelt sklearn den Schaetzer fuer
# ungefittet. Bei der Klassifikation entsteht classes_, bei der Regression
# entstand lange keines - die Pipeline warnte dann in jedem Fold, und ab
# scikit-learn 1.8 waere daraus ein Fehler geworden.
from sklearn.utils.validation import check_is_fitted as _ist_gefittet  # noqa: E402
for _aufgabe, _ziel in (("regression", pd_.Series([1.5, 2.5, 3.5, 4.5])),
                        ("classification", pd_.Series([0, 1, 0, 1]))):
    _h = rm.TabDPTHuelle(_TabDPTNachbildung(), _aufgabe)
    _h.fit(X_mini, _ziel)
    try:
        _ist_gefittet(_h)
        _gefittet = True
    except Exception:
        _gefittet = False
    check("{} gilt nach fit als gefittet".format(_aufgabe), _gefittet)
    check("{} merkt sich die Merkmalszahl".format(_aufgabe),
          _h.n_features_in_ == X_mini.shape[1], str(_h.n_features_in_))

# Version: ens und kontext aendern das Ergebnis und muessen drinstehen.
rm.TABDPT_ENSEMBLE = 8
rm.TABDPT_KONTEXT = 0
rm._TABDPT_HAEPPCHEN_JETZT = 0
check("Version nennt Ensemble, Kontext und Haeppchen",
      rm.modell_version("tabdpt").startswith("tabdpt ")
      and rm.modell_version("tabdpt").endswith(
          "ens8 kontextalle haeppchenauto flashja"),
      rm.modell_version("tabdpt"))
rm.TABDPT_KONTEXT = 2048
rm._TABDPT_HAEPPCHEN_JETZT = 4096
check("gesetzter Kontext steht in der Version",
      rm.modell_version("tabdpt").endswith(
          "ens8 kontext2048 haeppchen4096 flashja"),
      rm.modell_version("tabdpt"))
rm.TABDPT_KONTEXT = 0
rm._TABDPT_HAEPPCHEN_JETZT = 0

# Rueckfall bei Speichermangel: erst von der Voreinstellung auf 8192, dann
# halbieren bis 256. Der Kontext bleibt unangetastet.
rm.TABDPT_HAEPPCHEN = 0
dpt_versuche = []
echt_rechne_dpt = rm.rechne


def _rechne_dpt_knapp(slug, name, variante, zeile, metrik_text):
    dpt_versuche.append(rm._TABDPT_HAEPPCHEN_JETZT)
    raise _Knapp("CUDA out of memory. Tried to allocate 1.68 GiB")


rm.rechne = _rechne_dpt_knapp
try:
    zeile_dpt = rm.rechne_mit_rueckfall("mini", "tabdpt", "n10000", {}, "AUC")
finally:
    rm.rechne = echt_rechne_dpt
check("Haeppchen werden halbiert bis 256",
      dpt_versuche == [0, 8192, 4096, 2048, 1024, 512, 256], str(dpt_versuche))
check("danach wird aufgegeben", zeile_dpt["status"] == "fehler",
      str(zeile_dpt))
check("der Kontext bleibt unangetastet", rm.TABDPT_KONTEXT == 0)

# Ein gewoehnlicher Fehler wird nicht als Speichermangel behandelt.
dpt_einmal = []
rm._TABDPT_HAEPPCHEN_JETZT = 0


def _rechne_dpt_kaputt(slug, name, variante, zeile, metrik_text):
    dpt_einmal.append(rm._TABDPT_HAEPPCHEN_JETZT)
    raise ValueError("Spalte fehlt")


rm.rechne = _rechne_dpt_kaputt
try:
    rm.rechne_mit_rueckfall("mini", "tabdpt", "n10000", {}, "AUC")
finally:
    rm.rechne = echt_rechne_dpt
check("ein echter Fehler wird nicht wiederholt", dpt_einmal == [0],
      str(dpt_einmal))

# Der eigentliche Pruefstein: die Huelle in derselben Pipeline, die rechne()
# baut. Dort kommt X als numpy aus dem ColumnTransformer und y als Series,
# und die Metriken greifen auf classes_ zu. Mit Textspalte, damit der
# OrdinalEncoder mitlaeuft.
X_pipe = pd_.DataFrame({
    "zahl": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    "text": ["a", "b", "a", "b", "a", "b"],
})
y_pipe = pd_.Series([0, 1, 0, 1, 0, 1])
nachp = _TabDPTNachbildung()
pipe_dpt = Pipeline([
    ("vor", rm.vorverarbeitung(X_pipe)),
    ("modell", rm.TabDPTHuelle(nachp, "classification")),
])
pipe_dpt.fit(X_pipe, y_pipe)
check("Huelle fittet in der Pipeline", nachp.gefittet is not None)
check("der ColumnTransformer liefert numpy an TabDPT",
      isinstance(nachp.gefittet[0], np_.ndarray)
      and nachp.gefittet[0].shape == (6, 2), str(nachp.gefittet[0].shape))
proba = pipe_dpt.predict_proba(X_pipe)
check("predict_proba laeuft durch die Pipeline", proba.shape[0] == 6,
      str(proba.shape))
check("classes_ ist ueber die Pipeline erreichbar",
      list(pipe_dpt.named_steps["modell"].classes_) == [0, 1],
      str(pipe_dpt.named_steps["modell"].classes_))
check("auch ueber die Pipeline geht es ueber das Ensemble",
      nachp.aufrufe[-1][0] == "ensemble_predict_proba", nachp.aufrufe[-1][0])

# Und der TabFM-Zweig darf von TabDPT nichts abbekommen.
rm._TABFM_BATCH_JETZT = rm.TABFM_BATCH
rm._TABDPT_HAEPPCHEN_JETZT = rm.TABDPT_HAEPPCHEN
check("tabdpt steht in der Modellliste", "tabdpt" in rm.MODELLE)
check("GPU-Bericht gilt auch fuer tabdpt",
      rm.gpu_bericht(["rf", "xgb"]) is None)


print("\n=== Durchlauf: TabICL, Rueckfall bei Speichermangel ===")
# Rueckfall bei Speichermangel: halbieren bis 1, dann aufgeben.
rm.TABICL_BATCH = 8
versuche_icl = []


def _rechne_icl_knapp(slug, name, variante, zeile, metrik_text):
    versuche_icl.append(rm._TABICL_BATCH_JETZT)
    raise _Knapp("CUDA out of memory. Tried to allocate 4.00 GiB")


echt_rechne_icl = rm.rechne
rm.rechne = _rechne_icl_knapp
try:
    zeile_icl = rm.rechne_mit_rueckfall("mini", "tabicl", "n10000", {}, "AUC")
finally:
    rm.rechne = echt_rechne_icl
check("halbiert bis 1", versuche_icl == [8, 4, 2, 1], str(versuche_icl))
check("danach wird aufgegeben", zeile_icl["status"] == "fehler", str(zeile_icl))
check("die letzte Buendelgroesse steht in der Zeile",
      "batch1" in zeile_icl["modell_version"], zeile_icl["modell_version"])
rm._TABICL_BATCH_JETZT = rm.TABICL_BATCH

print("\n=== Durchlauf: Ausgabepfad ===")
argv_vorher = sys.argv
ausgabe_dir = WORK / "drive_ordner"
ausgabe_dir.mkdir(exist_ok=True)
try:
    # Ein Ordner als --ausgabe muss zur Datei darin werden, sonst versucht das
    # Skript, auf den Ordner selbst zu schreiben.
    sys.argv = ["run_models.py", "--only", "gibtesnicht", "--ausgabe", str(ausgabe_dir)]
    try:
        rm.main()
    except SystemExit:
        pass
    check("Ordner wird zur Datei darin",
          rm.OUT_FILE == ausgabe_dir / "model_results.csv", str(rm.OUT_FILE))

    # Ein Ordner, den es noch nicht gibt - der Fall beim ersten Lauf in einen
    # frischen Ergebnisordner. Ohne die Suffixpruefung entstuende hier eine
    # Datei mit dem Ordnernamen.
    neuer_ordner = WORK / "noch_nicht_da"
    sys.argv = ["run_models.py", "--only", "gibtesnicht",
                "--ausgabe", str(neuer_ordner)]
    try:
        rm.main()
    except SystemExit:
        pass
    check("neuer Ordner als --ausgabe wird zum Ordner",
          rm.OUT_FILE == neuer_ordner / "model_results.csv", str(rm.OUT_FILE))

    datei = WORK / "woanders.csv"
    sys.argv = ["run_models.py", "--only", "gibtesnicht", "--ausgabe", str(datei)]
    try:
        rm.main()
    except SystemExit:
        pass
    check("Dateipfad bleibt wie angegeben", rm.OUT_FILE == datei, str(rm.OUT_FILE))

    sys.argv = ["run_models.py", "--only", "gibtesnicht", "--daten", str(WORK / "anders")]
    try:
        rm.main()
    except SystemExit:
        pass
    check("Datenordner wird uebernommen", rm.DATA_DIR == WORK / "anders", str(rm.DATA_DIR))
finally:
    sys.argv = argv_vorher

print("\n=== Durchlauf: Download bei Bedarf ===")
rm.DATA_DIR = WORK / "mdata"
echt_download, echt_token = dl.download, dl.read_token
try:
    dl.read_token = lambda: {"Authorization": "Bearer egal"}
    dl.download = lambda slug, headers: ("regeln_fehlen", 0.0, 0.0)
    try:
        rm.hole_daten("irgendwas")
        check("fehlgeschlagener Download wirft Fehler", False, "kein Fehler")
    except RuntimeError as exc:
        check("fehlgeschlagener Download wirft Fehler", "regeln_fehlen" in str(exc), str(exc)[:60])

    dl.download = lambda slug, headers: ("ok", 1.5, 2.5)
    check("geglueckter Download gibt Zeit und Groesse", rm.hole_daten("x") == (1.5, 2.5))
    dl.download = lambda slug, headers: ("uebersprungen", 0.0, 0.0)
    check("vorhandene Daten gelten als Erfolg", rm.hole_daten("x") == (0.0, 0.0))
finally:
    dl.download, dl.read_token = echt_download, echt_token

print("\n=== Tuning: die Suche sieht den Testteil nie ===")
# Das ist die eine Eigenschaft, an der bei Forschungsfrage 2 alles haengt.
# Sieht die Suche den Testteil des aeusseren Folds, faellt der gemessene
# Gewinn zu hoch aus - und zwar genau bei der Frage, ob Tuning reicht, um die
# Fundamentmodelle einzuholen. Geprueft wird deshalb an den Zeilenzahlen:
# Kein einziges fit() darf mehr Zeilen sehen als der Trainingsteil hat.
from sklearn.ensemble import RandomForestClassifier as _EchterWald  # noqa: E402


class SpionWald(_EchterWald):
    """Merkt sich, wie viele Zeilen jedes fit() bekommen hat."""

    groessen = []

    def fit(self, X, y, **kw):
        SpionWald.groessen.append(len(X))
        return super().fit(X, y, **kw)


_wald_vorher = rm.RandomForestClassifier
_versuche_vorher, _innen_vorher = rm.TUNING_VERSUCHE, rm.TUNING_INNEN
try:
    rm.RandomForestClassifier = SpionWald
    rm.TUNING_VERSUCHE, rm.TUNING_INNEN = 2, 2

    _rng = np_.random.default_rng(0)
    _X = pd_.DataFrame(_rng.normal(size=(120, 4)), columns=list("abcd"))
    _y = pd_.Series((_X["a"] + _rng.normal(scale=0.3, size=120) > 0).astype(int))
    _X_tr, _X_te = _X.iloc[:100], _X.iloc[100:]
    _y_tr, _y_te = _y.iloc[:100], _y.iloc[100:]

    SpionWald.groessen = []
    _wert, _sek, _gewaehlt = rm.ein_fold(
        "rf_tuned", "binaer", "auc", _X_tr, _X_te, _y_tr, _y_te,
        rm.vorverarbeitung(_X_tr))

    check("kein fit sieht mehr als den Trainingsteil",
          max(SpionWald.groessen) == len(_X_tr),
          "groesstes fit {} von {} Trainingszeilen".format(
              max(SpionWald.groessen), len(_X_tr)))
    check("der Testteil bleibt draussen",
          all(g < len(_X_tr) + len(_X_te) for g in SpionWald.groessen))
    check("2 Versuche mal 2 innere Folds, dann einmal neu auf allem",
          sorted(SpionWald.groessen) == [50, 50, 50, 50, 100],
          str(sorted(SpionWald.groessen)))
    check("die gewaehlten Parameter kommen zurueck",
          isinstance(_gewaehlt, dict) and "n_estimators" in _gewaehlt)
    check("die Zeit enthaelt die Suche", _sek > 0)

    check("modell_version nennt Budget und innere Folds",
          rm.modell_version("rf_tuned") == "rf getunt zufallssuche 2versuche 2innen",
          rm.modell_version("rf_tuned"))

    # Ungetunt bleibt alles wie bisher, nur dass ein drittes Feld zurueckkommt.
    SpionWald.groessen = []
    _wert2, _sek2, _leer = rm.ein_fold(
        "rf", "binaer", "auc", _X_tr, _X_te, _y_tr, _y_te,
        rm.vorverarbeitung(_X_tr))
    check("ungetunt wird genau einmal trainiert", SpionWald.groessen == [100],
          str(SpionWald.groessen))
    check("ungetunt gibt keine Parameterwahl", _leer == {})
finally:
    rm.RandomForestClassifier = _wald_vorher
    rm.TUNING_VERSUCHE, rm.TUNING_INNEN = _versuche_vorher, _innen_vorher

print("\n=== Tuning: Suchrichtung, innere Folds, Parameterdatei ===")
# Gesucht wird immer nach dem groessten Wert. Bei RMSE ist aber klein gut,
# deshalb muss der Punktgeber das Vorzeichen drehen - sonst wuerde die Suche
# das schlechteste Modell waehlen.


class _Fest:
    """Ein Modell, das immer dieselbe Zahl vorhersagt."""

    def __init__(self, wert):
        self.wert = wert

    def predict(self, X):
        return np_.full(len(X), self.wert)


_punkte = rm.punktgeber("rmse")
_X_egal = np_.zeros((3, 1))
_y_wahr = np_.array([1.0, 2.0, 3.0])
check("bei RMSE gewinnt der kleinere Fehler",
      _punkte(_Fest(2.0), _X_egal, _y_wahr) > _punkte(_Fest(9.0), _X_egal, _y_wahr))
check("bei RMSE ist der Punktwert negativ",
      _punkte(_Fest(2.0), _X_egal, _y_wahr) < 0)

_punkte_auc = rm.punktgeber("auc")
check("bei AUC bleibt das Vorzeichen", rm.mk.RICHTUNG["auc"] == 1)

# Eine Klasse mit nur zwei Mitgliedern laesst keine drei geschichteten Folds
# zu. Statt abzubrechen wird heruntergezaehlt.
_y_selten = np_.array([0] * 20 + [1, 1])
check("innere Folds sinken auf die seltenste Klasse",
      rm.InnereFolds("binaer", 3).get_n_splits(None, _y_selten) == 2)
check("ohne seltene Klasse bleibt es bei der Vorgabe",
      rm.InnereFolds("binaer", 3).get_n_splits(None, np_.array([0] * 20 + [1] * 20)) == 3)
check("bei Regression wird nicht geschichtet",
      rm.InnereFolds("regression", 3).get_n_splits(None, np_.arange(20)) == 3)

# Die Parameterdatei liegt neben der Ergebnisdatei und laesst model_results.csv
# unberuehrt - die lesen die Auswertung und die Skripte der anderen.
_out_vorher = rm.OUT_FILE
try:
    rm.OUT_FILE = WORK / "tunausgabe" / "model_results.csv"
    rm.append_tuning([{"slug": "s9e9", "modell": "rf_tuned", "variante": "n10000",
                       "fold": 1, "parameter": '{"n_estimators": 100}',
                       "modell_version": "x", "zeitpunkt": "jetzt"}])
    _param_datei = WORK / "tunausgabe" / "tuning_params.csv"
    check("tuning_params.csv liegt neben den Ergebnissen", _param_datei.is_file())
    with open(_param_datei, encoding="utf-8-sig", newline="") as _h:
        _zeilen = list(csv.DictReader(_h, delimiter=";"))
    check("die Parameterzeile steht vollstaendig drin",
          len(_zeilen) == 1 and _zeilen[0]["modell"] == "rf_tuned"
          and _zeilen[0]["fold"] == "1")
    check("leere Uebergabe schreibt nichts",
          rm.append_tuning([]) is None)
finally:
    rm.OUT_FILE = _out_vorher

print("\n=== Raenge: getunte Zeilen zaehlen nicht von allein mit ===")
import aggregate_ranks as ar  # noqa: E402

# Der getunte Lauf schreibt in dieselbe Datei, aber nur fuer vier Datensaetze.
# Wuerden rf_tuned und xgb_tuned ohne Nachfrage als eigene Modelle gelten,
# fielen alle Datensaetze ohne sie heraus - aus 34 wuerden 4, lautlos.
_mix = WORK / "mix_ergebnisse.csv"
_zeilen_mix = []
for _slug, _hat_tuned in (("d1", True), ("d2", False), ("d3", False)):
    for _mod in ("rf", "xgb", "rf_tuned"):
        if _mod == "rf_tuned" and not _hat_tuned:
            continue
        _zeilen_mix.append({
            "slug": _slug, "modell": _mod, "variante": "n10000", "status": "ok",
            "wert_mittel": "0.9" if _mod == "rf" else "0.8",
            "richtung": "1", "metrik_code": "auc", "umgebung": "test",
        })
with open(_mix, "w", newline="", encoding="utf-8-sig") as _h:
    _w = csv.DictWriter(_h, fieldnames=list(_zeilen_mix[0]), delimiter=";")
    _w.writeheader()
    _w.writerows(_zeilen_mix)

_voll, _, _, _fehlend, _ = ar.lade_ergebnisse(_mix, "n10000", ar.STANDARD_MODELLE)
check("ohne Angabe bleiben alle drei Datensaetze drin",
      len(_voll) == 3 and _fehlend == [], "{} Datensaetze".format(len(_voll)))
check("rf_tuned ist dann keine Spalte", "rf_tuned" not in _voll.columns)

_voll2, _, _, _fehlend2, _ = ar.lade_ergebnisse(
    _mix, "n10000", ["rf", "xgb", "rf_tuned"])
check("ausdruecklich angefordert zaehlt rf_tuned mit",
      len(_voll2) == 1 and sorted(_fehlend2) == ["d2", "d3"],
      "{} vollstaendig, fehlend {}".format(len(_voll2), sorted(_fehlend2)))

print("\n=== Raenge: Richtung wird beachtet ===")

werte_t = pd_.DataFrame(
    {"a": [0.9, 10.0], "b": [0.8, 20.0], "c": [0.7, 30.0]},
    index=["gross_gut", "klein_gut"],
)
richtung_t = pd_.Series({"gross_gut": 1, "klein_gut": -1})
r = ar.raenge(werte_t, richtung_t)
# Bei richtung +1 ist der groesste Wert Rang 1, bei -1 der kleinste. Genau
# hier waere ein Vorzeichenfehler in der Auswertung unsichtbar.
check("hoeher ist besser: groesster Wert bekommt Rang 1",
      list(r.loc["gross_gut"]) == [1.0, 2.0, 3.0], str(list(r.loc["gross_gut"])))
check("kleiner ist besser: kleinster Wert bekommt Rang 1",
      list(r.loc["klein_gut"]) == [1.0, 2.0, 3.0], str(list(r.loc["klein_gut"])))

gleich = pd_.DataFrame({"a": [0.5], "b": [0.5], "c": [0.1]}, index=["x"])
r_gleich = ar.raenge(gleich, pd_.Series({"x": 1}))
check("Bindungen bekommen den mittleren Rang",
      list(r_gleich.loc["x"]) == [1.5, 1.5, 3.0], str(list(r_gleich.loc["x"])))

print("\n=== Kritische Differenz und Gruppen ===")
# Nachgerechnet: 2.569 * sqrt(4*5 / (6*13)) = 1.3009...
cd_t = ar.kritische_differenz(4, 13)
check("CD fuer 4 Modelle und 13 Datensaetze", abs(cd_t - 1.3009) < 1e-3, "{:.4f}".format(cd_t))
check("kein CD fuer sehr viele Modelle", ar.kritische_differenz(42, 13) is None)

mittel_t = pd_.Series({"a": 1.0, "b": 1.5, "c": 3.0})
check("nur die nahen Modelle bilden eine Gruppe",
      ar.gruppen(mittel_t, 1.0) == [["a", "b"]], str(ar.gruppen(mittel_t, 1.0)))
check("bei grossem CD sind alle in einer Gruppe",
      ar.gruppen(mittel_t, 5.0) == [["a", "b", "c"]], str(ar.gruppen(mittel_t, 5.0)))
check("bei winzigem CD keine Gruppe", ar.gruppen(mittel_t, 0.01) == [])

print("\n=== Raenge: unvollstaendige Datensaetze ===")
rang_datei = WORK / "ergebnisse_rang.csv"
kopf = ("slug;modell;variante;status;wert_mittel;richtung;metrik_code;umgebung")
zeilen_rang = [kopf]
for slug, wert in (("d1", 0.9), ("d2", 0.8), ("d3", 0.7)):
    for m in ("rf", "xgb", "tabpfn"):
        # Bei d3 fehlt tabpfn - dieser Datensatz darf nicht mitgezaehlt werden,
        # sonst verschieben sich die Raenge der anderen Modelle.
        if slug == "d3" and m == "tabpfn":
            continue
        zeilen_rang.append("{};{};n10000;ok;{};1;auc;test".format(slug, m, wert))
rang_datei.write_text("\n".join(zeilen_rang) + "\n", encoding="utf-8-sig")

werte_g, richtung_g, metrik_g, fehlend_g, umg_g = ar.lade_ergebnisse(
    rang_datei, "n10000", None)
check("unvollstaendiger Datensatz faellt raus", fehlend_g == ["d3"], str(fehlend_g))
check("zwei vollstaendige bleiben", len(werte_g) == 2, str(len(werte_g)))
check("Umgebung wird gemeldet", umg_g == ["test"], str(umg_g))

# Nach einem Lauf mit --neu steht dieselbe Kombination zweimal in der Datei.
# pivot_table wuerde beide mitteln: aus 0.9 und 0.5 wuerde 0.7 - ein Wert, den
# kein Lauf gemessen hat. Gelten soll die letzte Zeile.
doppelt_datei = WORK / "ergebnisse_doppelt.csv"
zeilen_doppelt = list(zeilen_rang) + ["d1;rf;n10000;ok;0.5;1;auc;test"]
doppelt_datei.write_text("\n".join(zeilen_doppelt) + "\n", encoding="utf-8-sig")
werte_d, _, _, _, _ = ar.lade_ergebnisse(doppelt_datei, "n10000", None)
check("Doppelzeile wird nicht gemittelt",
      abs(werte_d.loc["d1", "rf"] - 0.5) < 1e-9, str(werte_d.loc["d1", "rf"]))

fehlt_datei = WORK / "ohne_richtung.csv"
fehlt_datei.write_text("slug;modell;variante;status;wert_mittel;metrik_code\n", encoding="utf-8-sig")
try:
    ar.lade_ergebnisse(fehlt_datei, "n10000", None)
    check("fehlende Spalte wird gemeldet", False, "kein Fehler")
except SystemExit as exc:
    check("fehlende Spalte wird gemeldet", "richtung" in str(exc), str(exc)[:60])

print("\n=== Raenge: ganzer Lauf schreibt Tabelle und Bild ===")
rang_aus = WORK / "rang_ausgabe"
argv_vorher = sys.argv
try:
    sys.argv = ["aggregate_ranks.py", "--ergebnisse", str(rang_datei),
                "--ausgabe", str(rang_aus)]
    ar.main()
finally:
    sys.argv = argv_vorher
check("Rangtabelle geschrieben", (rang_aus / "ranks_n10000.csv").is_file())
check("Diagramm geschrieben", (rang_aus / "cd_n10000.png").is_file())
with open(rang_aus / "ranks_n10000.csv", newline="", encoding="utf-8-sig") as handle:
    rang_zeilen = list(csv.DictReader(handle, delimiter=";"))
check("eine Zeile je vollstaendigem Datensatz", len(rang_zeilen) == 2, str(len(rang_zeilen)))
check("Metrik steht in der Rangtabelle", rang_zeilen[0]["metrik_code"] == "auc")

# Im Testdatensatz liegen alle Modelle gleich. Friedman gibt dann nan zurueck,
# und ein naiver Vergleich wuerde daraus einen belegten Unterschied machen.
import io as io_  # noqa: E402
import contextlib  # noqa: E402

puffer = io_.StringIO()
argv_vorher = sys.argv
try:
    sys.argv = ["aggregate_ranks.py", "--ergebnisse", str(rang_datei),
                "--ausgabe", str(rang_aus)]
    with contextlib.redirect_stdout(puffer):
        ar.main()
finally:
    sys.argv = argv_vorher
ausgabe_text = puffer.getvalue()
check("nan wird nicht als Unterschied gelesen",
      "Kein Testergebnis" in ausgabe_text and "unterscheiden sich" not in ausgabe_text,
      str([z.strip() for z in ausgabe_text.splitlines() if "Friedman" in z][:1]))

server.shutdown()
shutil.rmtree(WORK, ignore_errors=True)

print("\n" + "=" * 55)
if failures:
    print("FEHLGESCHLAGEN: {} von {}: {}".format(len(failures), len(failures), failures))
    sys.exit(1)
print("Alle Pruefungen bestanden.")
