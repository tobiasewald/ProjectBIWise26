#!/usr/bin/env python3
"""Findet heraus, warum Kaggle die Daten eines Wettbewerbs nicht herausgibt.

Der Downloader meldet nur einen Statuscode. Das reicht nicht: Ein 404 kann
heissen, dass das Konto den Wettbewerb nicht sehen darf, dass die Regeln
fehlen - oder dass ausgerechnet der eine benutzte Endpunkt nicht mehr da
ist, waehrend die anderen arbeiten.

Dieses Skript fragt dieselbe Sache auf vier Wegen und stellt die Antworten
nebeneinander. Daraus laesst sich ablesen, wo es klemmt:

    kontrolle  datasets/list, ohne Token, zwei verschiedene User-Agents
    dateien    competitions/data/list/<slug>       Dateiliste sichtbar?
    alles      competitions/data/download-all/<slug>  Weg des Downloaders
    einzeln    competitions/data/download/<slug>/train.csv  eine Datei

Gelesen wird nichts weiter als der Statuscode. Die Archive werden nicht
geladen - die Anfrage wird abgebrochen, sobald der Code da ist.

Die Kontrolle steht bewusst zuerst: Weist Kaggle schon die oeffentliche
Liste ab, sagen alle Codes darunter nichts ueber Rechte aus.

    python scripts/kaggle_diagnose.py --nur-kontrolle
    python scripts/kaggle_diagnose.py s5e3 s5e7
    python scripts/kaggle_diagnose.py --alle

Das Token wird nie ausgegeben, nur seine Quelle.
"""

import argparse
import sys

import requests

import download_competitions as dl

BASIS = "https://www.kaggle.com/api/v1/"
# Lange genug fuer eine Antwort, kurz genug, dass vier Fragen mal mehrere
# Wettbewerbe nicht in eine Kaffeepause ausarten.
ZEIT = 60


def kontrolle():
    """Antwortet Kaggle dem Skript ueberhaupt?

    Gefragt wird nach datasets/list - oeffentlich, ohne Token. Einmal
    mit unserem User-Agent, einmal mit dem, den requests von sich aus
    setzt. Kommt auf den zweiten ein 404 mit leerem Rumpf und auf den
    ersten eine 200, dann liegt es nicht an Rechten, nicht am Token und
    nicht am Wettbewerb, sondern an der Abwehr gegen Skripte. Dieser
    eine Vergleich haette am 07.12.2026 Stunden gespart.
    """
    ergebnis = {}
    for name, kopf in (("eigener", {"User-Agent": dl.USER_AGENT}),
                       ("requests", {})):
        try:
            antwort = requests.get(BASIS + "datasets/list",
                                   headers=kopf, timeout=ZEIT)
            ergebnis[name] = (antwort.status_code, len(antwort.content))
        except requests.RequestException as grund:
            ergebnis[name] = (type(grund).__name__, 0)
    return ergebnis


def kontrolle_deuten(ergebnis):
    """Worte zum Ergebnis der Kontrolle. Leere Liste heisst: in Ordnung."""
    eigener, voreinstellung = ergebnis["eigener"], ergebnis["requests"]
    if eigener[0] == 200 and voreinstellung[0] == 404:
        return [
            "Kaggle weist den User-Agent von requests ab (404, leerer",
            "Rumpf), antwortet aber auf unseren. Genau das war der Fehler",
            "vom 07.12.2026. Die Skripte setzen den User-Agent seitdem;",
            "wer eigenen Code schreibt, muss das auch tun.",
        ]
    if eigener[0] != 200:
        return [
            "Schon die oeffentliche Liste kommt nicht an "
            "({}).".format(eigener[0]),
            "Dann ist es nicht das Token und nicht der Wettbewerb.",
            "Erst Netz und Erreichbarkeit pruefen.",
        ]
    return []


def _code(pfad, headers, strom=False):
    """Statuscode einer Anfrage. Bei strom=True ohne den Rumpf zu laden."""
    try:
        antwort = requests.get(BASIS + pfad, headers=headers,
                               stream=strom, timeout=ZEIT)
    except requests.RequestException as grund:
        return None, type(grund).__name__
    try:
        if strom:
            # Nur die Kopfzeilen interessieren. Das Archiv kann Gigabyte
            # gross sein, und geladen werden soll es hier nicht.
            return antwort.status_code, ""
        return antwort.status_code, antwort
    finally:
        if strom:
            antwort.close()


def pruefe(slug, headers):
    """Vier Fragen zu einem Wettbewerb. Gibt eine Zeile zum Ausgeben zurueck."""
    dateien_code, _ = _code("competitions/data/list/" + slug, headers)
    alles_code, _ = _code("competitions/data/download-all/" + slug,
                          headers, strom=True)
    einzeln_code, _ = _code(
        "competitions/data/download/" + slug + "/train.csv",
        headers, strom=True)
    return {
        "slug": slug,
        "dateien": dateien_code,
        "alles": alles_code,
        "einzeln": einzeln_code,
    }


def deutung(zeilen):
    """Sagt in Worten, was die Codes zusammen bedeuten."""
    if not zeilen:
        return []

    def alle(feld, *werte):
        return all(z[feld] in werte for z in zeilen)

    if alle("dateien", 200) and alle("alles", 200):
        return ["Alles in Ordnung. Der Download sollte laufen."]

    if alle("dateien", 401):
        return [
            "Kaggle lehnt das Token ab (401).",
            "Neues Token: kaggle.com/settings -> API -> 'Create New Token'.",
        ]

    if alle("dateien", 200) and alle("alles", 404):
        return [
            "Die Dateiliste kommt (200), nur download-all nicht (404).",
            "Das ist kein Rechteproblem, sondern dieser eine Endpunkt.",
            "Ausweg: die Dateien einzeln ueber",
            "competitions/data/download/<slug>/<datei> holen.",
        ]

    if alle("dateien", 404):
        return [
            "Der Zugriff auf die Daten wird verweigert (404), obwohl die",
            "Kontrolle oben zeigt, dass Kaggle dem Skript antwortet.",
            "Dann fehlt die Regelzustimmung - und zwar in genau dem",
            "Konto, zu dem das Token gehoert. Das muss nicht das Konto",
            "sein, in dem der Browser angemeldet ist.",
        ]

    return [
        "Kein bekanntes Muster. Die Codes oben zusammen mit dem Lauf",
        "weitergeben, dann laesst es sich eingrenzen.",
    ]


def main():
    zerleger = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    zerleger.add_argument("slugs", nargs="*",
                          help="Teilstuecke von Slugs, z. B. s5e3 s5e7")
    zerleger.add_argument("--alle", action="store_true",
                          help="alle Wettbewerbe der Uebersichtstabelle")
    zerleger.add_argument("--nur-kontrolle", action="store_true",
                          help="nur pruefen, ob Kaggle dem Skript "
                               "ueberhaupt antwortet (ohne Token)")
    args = zerleger.parse_args()

    ergebnis = kontrolle()
    print()
    print("Kontrolle an datasets/list, oeffentlich, ohne Token:")
    for name in ("eigener", "requests"):
        code, laenge = ergebnis[name]
        print("  User-Agent {:<9} -> {} ({} Byte)".format(
            name, code, laenge))
    saetze = kontrolle_deuten(ergebnis)
    for satz in saetze:
        print("  " + satz)
    if args.nur_kontrolle:
        return
    if saetze:
        print()
        print("  Weiter mit den Wettbewerben - die Codes unten sind mit")
        print("  gesetztem User-Agent gemessen.")

    bekannt = dl.read_slugs()
    if args.alle:
        gewaehlt = bekannt
    elif args.slugs:
        nadeln = [n.lower() for n in args.slugs]
        gewaehlt = [s for s in bekannt if any(n in s for n in nadeln)]
    else:
        zerleger.error(
            "Entweder Slugs angeben, --alle oder --nur-kontrolle.")
    if not gewaehlt:
        sys.exit("Kein Wettbewerb passt dazu.")

    headers = dl.read_token()
    print()
    print("{:<30} {:>8} {:>7} {:>8}".format(
        "Wettbewerb", "dateien", "alles", "einzeln"))
    print("-" * 56)

    zeilen = []
    for slug in gewaehlt:
        zeile = pruefe(slug, headers)
        zeilen.append(zeile)
        print("{:<30} {:>8} {:>7} {:>8}".format(
            slug[-30:],
            *[zeile[f] if zeile[f] is not None else "-"
              for f in ("dateien", "alles", "einzeln")]))

    print()
    for satz in deutung(zeilen):
        print("  " + satz)
    print()


if __name__ == "__main__":
    main()
