# Zeilengrenzen der Modelle und wie die Laufzeiten gerechnet sind

Antwort auf zwei Fragen: Welche Grenzen haben die Fundamentmodelle wirklich,
und wie kommt die Aussage zustande, dass ein Lauf auf allen Zeilen zu lange
dauert. Alle Angaben sind im Quelltext der jeweiligen Pakete nachgesehen,
nicht aus deren Dokumentation übernommen — bei TabFM weicht die Dokumentation
an zwei Stellen vom Quelltext ab (siehe `README.md`, Abschnitt
„Der TabFM-README widerspricht an zwei Stellen dem Quelltext").

Stand: 02.12.2026. Gemessen am 15.11.2026 auf einer Colab-L4.

---

## Die kurze Antwort

**Keines der fünf Modelle verbietet große Tabellen.** Ein Lauf auf allen
Zeilen scheitert nicht an einer Grenze, sondern an zwei anderen Dingen:

1. **Bei TabFM und TabDPT müsste man eine Voreinstellung überschreiben.**
   Beide nehmen voreingestellt *alle* Zeilen als Kontext und laufen damit in
   einen Speicherfehler; abwenden ließe sich das nur, indem man den Kontext
   kleiner stellt — und genau das untersucht die Arbeit nicht. Verglichen
   werden ungetunte Voreinstellungen. **Bei TabPFN gilt das weniger weit als
   zunächst angenommen:** Seine Vortrainingsgrenze liegt gemessen bei
   mindestens 160.000 Zeilen, nicht bei 10.000, und bis dahin braucht es
   `ignore_pretraining_limits` überhaupt nicht.
2. **Die Rechenzeit ist die eigentliche Grenze, nicht der Speicher.** Bei
   TabFM hochgerechnet rund 22 Stunden je Datensatz, bei 34 Datensätzen etwa
   einen Monat; eine Colab-Sitzung bricht nach etwa 12 Stunden ab, ein
   einzelner Datensatz passt also nicht einmal in eine Sitzung. Für TabICL
   und TabPFN ist das jetzt gemessen statt hochgerechnet: Bei 200.000 Zeilen
   — 1,7 % von S4E7 — brauchte TabPFN 43 Minuten für einen Datensatz und
   hatte dabei noch Grafikspeicher frei (Abschnitt „Das Ergebnis vom
   06.12.2026").

Wald und Boosting haben beide Probleme nicht. Für sie ist der Lauf auf allen
Zeilen vorgesehen und heißt im Projekt `--deckel 0`.

---

## Die Grenzen, Modell für Modell

| Modell | harte Zeilengrenze | was passiert darüber | abschaltbar |
|---|---|---|---|
| Random Forest | keine | — | — |
| XGBoost | keine | — | — |
| TabPFN 3.5 | ja, steht im Checkpoint | `TabPFNValidationError`, Abbruch | `ignore_pretraining_limits=True` |
| TabFM 1.0.0 | keine | Speicherfehler, dann quadratisch wachsende Rechenzeit | `max_num_rows` deckelt den Kontext |
| TabDPT 1.3 | keine | Speicherfehler (laut eigener Doku) | `context_size` deckelt den Kontext |

TabDPT hat dafür eine Grenze anderer Art: Es braucht eine GPU mit
**Rechenfähigkeit ≥ 8.0** (L4, A100). Auf einer T4 bricht jeder Datensatz ab,
weil TabDPT die Attention voreingestellt auf FlashAttention einschränkt und
die es dort nicht gibt. Siehe `README.md`, Abschnitt „TabDPT läuft nicht auf
jeder GPU".

### TabPFN: die einzige echte Grenze

TabPFN prüft die Zeilenzahl und **bricht ab**, es warnt nicht:

```python
if num_samples > max_num_samples:
    raise TabPFNValidationError(
        f"Number of samples `{num_samples:,}` in the input data is greater than "
        f"the maximum number of samples `{max_num_samples:,}` officially supported"
        f" by TabPFN. Set `ignore_pretraining_limits=True` to override this error!")
```
`tabpfn/validation.py`, `_validate_num_samples_and_features()`

Woher `max_num_samples` kommt, hängt an der Version:

| Version | Zeilen | Merkmale | Klassen |
|---|---|---|---|
| TabPFN-2 | 10.000 | 500 | 10 |
| TabPFN-2.5 | 50.000 | 2.000 | 10 |
| **TabPFN-3.5** (unsere) | steht im Checkpoint, gemessen ≥ 160.000 | ebenso | ebenso |

Ab Version 3 liest TabPFN diese Werte aus der Gewichtsdatei statt aus dem
Paket. Im Quelltext steht das so:

> Note that for model versions after v2, the inference config is stored in
> the checkpoints itself and this function is not called.

`tabpfn/inference_config.py`, `InferenceConfig.get_default()`

Aus der Gewichtsdatei gelesen haben wir den Wert nicht, die liegt nur in
Colab. Gemessen haben wir ihn: **Er ist mindestens 160.000** (Leiter vom
06.12.2026, `messungen.ipynb` Abschnitt 2, TabPFN 10.3.0 unter `V3_5`). Bei
200.000 Zeilen und fünf Folds sieht `fit()` 160.000 Zeilen, und
`_validate_num_samples_and_features` hat nicht widersprochen — ohne
`ignore_pretraining_limits`.

Die oft zitierten „10.000 Zeilen von TabPFN" sind damit nicht nur der Wert
von TabPFN-**2**, sondern für unseren Checkpoint um mehr als eine
Größenordnung zu niedrig. Wer die Zahl in der Arbeit nennt, nennt sie als
Messung an diesem Checkpoint, mit der Einschränkung, dass es eine untere
Schranke ist: Wo die Grenze wirklich liegt, ist offen, weil die Leiter sie
nicht erreicht hat.

Zwei weitere Grenzen von TabPFN, die nichts mit der Tabellengröße zu tun
haben, aber in der Arbeit erwähnt werden sollten:

- **10 Klassen.** Darüber braucht TabPFN einen Zusatzschritt. Keiner unserer
  Datensätze liegt darüber.
- **Auf der CPU 5.000 Zeilen**, und das ist ein `RuntimeError`, kein Hinweis.
  Für Version 2, 2.5 und 2.6 sind es sogar nur 1.000
  (`cpu_sample_limit()` in `tabpfn/inference_config.py`). Deshalb braucht
  TabPFN bei uns eine GPU.

### TabFM: keine Grenze, aber ein Fold ist eine einzige Folge

Die Voreinstellungen, nachgesehen in `tabfm/src/classifier_and_regressor.py`:

```python
n_estimators: int = 32
max_num_features: Optional[int] = 500
max_num_rows: Optional[int] = None      # = alle Zeilen
batch_size: Optional[int] = 1
```

`None` heißt wirklich „alle Zeilen":

```python
n_rows = self.X_.shape[0]
if self.max_num_rows is not None:
    n_rows = min(n_rows, self.max_num_rows)
```

Es gibt also keine Grenze, die etwas verbietet. Das Problem ist ein anderes:
**TabFM lernt nicht, es liest die Trainingsdaten als Kontext.** Ein Fold geht
deshalb als *eine* Folge durch das Modell — Kontext und Testzeilen zusammen.
Bei 10.000 Zeilen und fünf Folds sind das 8.000 Kontext- plus 2.000
Testzeilen, also 10.000 Positionen.

Der Aufwand der Aufmerksamkeit wächst mit dem **Quadrat** dieser Zahl. Und
`batch_size` hilft dagegen nicht, denn es teilt nur die Ensemble-Mitglieder,
nie die Folge:

```python
batch_size_per_process = self.batch_size or Xs.shape[0]   # shape[0] = Mitglieder
```

`max_num_rows` deckelt den **Kontext**, nicht die Testzeilen. Auf allen Zeilen
bliebe die Folge also auch mit Deckel lang, weil die Testzeilen mitwachsen.

### TabDPT: keine Grenze, aber die Voreinstellung ist „alle Zeilen"

TabDPT löst die Größenfrage über Retrieval und hat deshalb keine harte
Grenze. Die Bibliothek stellt `context_size` aber auf `None` ein, und die
Autoren schreiben selbst dazu:

> `context_size`: Maximum number of train points in the context. Uses all
> points if `None`, which can lead to GPU OOMs.

Das TabDPT-Paper rechnet mit 2048. Wir nehmen die Voreinstellung der
Bibliothek, wie bei allen anderen Modellen auch. Auf 594.000 Zeilen würde
diese Voreinstellung mit hoher Wahrscheinlichkeit in einen Speicherfehler
laufen; `context_size` zu setzen würde das Ergebnis verändern und wäre damit
kein ungetunter Lauf mehr.

---

## Was gemessen ist

Variante `n10000`, fünf Folds, 34 Datensätze, Colab-L4, 15.11.2026.
Spalte `sekunden_gesamt` — **nicht** `sekunden_fit`, die bei den
Fundamentmodellen fast nichts erfasst, weil deren `fit()` nur den Kontext
ablegt und die Arbeit erst bei der Vorhersage anfällt.

| Modell | Summe | Median je Datensatz | schnellster | langsamster |
|---|---|---|---|---|
| XGBoost | 221 s | 3,8 s | 0,7 s | 37,6 s |
| **TabICL 2.2.1** | **536 s** | **11,7 s** | 8,4 s | 101,2 s |
| Random Forest | 661 s | 11,0 s | 2,4 s | 79,2 s |
| TabPFN 3.5 | 2.543 s = 0,7 h | 62,1 s | 24,6 s | 475,4 s |
| TabFM 1.0.0 | 20.535 s = **5,7 h** | 486 s | 405 s | 4.376 s |

TabFM ist also etwa **23-mal** so teuer wie Wald und Boosting zusammen
(20.535 s gegen 882 s) und **38-mal** so teuer wie TabICL.

TabICL fällt aus dem Muster: Es ist ein Fundamentmodell und trotzdem so
schnell wie der Random Forest. Gemessen am 05.12.2026 auf einer **T4**, also
auf der schwächsten Karte im Feld — TabPFN und TabFM liefen auf einer L4.
Der Vergleich geht damit sogar zu TabICLs Ungunsten.

Das ist der Punkt, an dem Laufzeit für die Arbeit interessant wird. Im
Rangvergleich über dieselben 34 Datensätze liegt TabFM bei 1,79 und TabICL
bei 2,74 — eine Differenz von 0,94 bei einer kritischen Differenz von 1,05.
**Der Unterschied ist also nicht belegt**, während TabFM 38-mal so lange
rechnet. Umgekehrt ist TabPFN (1,56) von TabICL belegbar verschieden
(Differenz 1,18 > 1,05). Wer also einen Grund braucht, nicht das teuerste
Modell zu nehmen, findet ihn hier.

Drei Dinge zum Lesen dieser Tabelle:

- Der TabFM-Wert umfasst **33** Datensätze, nicht 34. S5E3 war bereits am
  14.11. auf einer T4 durchgelaufen und wurde am 15.11. übersprungen, weil
  die Ergebniszeile schon `status=ok` hatte. Die 729 s dieser Zeile stammen
  von einer anderen Karte und dürfen nicht mit den L4-Zeiten verrechnet
  werden.
- Der langsamste Datensatz (4.376 s) ist S4E3. Der hat sieben Zielspalten, es
  werden also 7 × 5 = 35 Modelle gerechnet statt 5. Bei TabICL ist derselbe
  Datensatz der langsamste (101,2 s), aus demselben Grund.
- Wald und Boosting liefen unter `py3.13.18`, die drei Fundamentmodelle unter
  `py3.13.16`. `scikit-learn` (1.6.1) und `xgboost` (3.4.1) sind in beiden
  Laufzeiten die festgenagelten Versionen, die **Werte** sind also
  vergleichbar; die **Zeiten** über diese Grenze hinweg nicht, und
  `aggregate_ranks.py` warnt von sich aus davor.

---

## Wie die Hochrechnung geht

### Die Eingangsgrößen

34 Datensätze mit bekannter Zeilenzahl, zusammen 29.836.916 Zeilen.

| | Zeilen |
|---|---|
| Median | 594.194 |
| kleinster (S5E3) | 2.190 |
| größter (S4E7) | 11.504.798 |

Genau **einer** liegt unter 10.000. Die Deckelung wirft also bei 32 von 33
Datensätzen Zeilen weg; genutzt werden 322.190 von 29.671.882 Zeilen, das
sind **1,1 %**.

### TabFM

Gerechnet wird mit dem Median, 594.194 Zeilen, und mit dem gemessenen
Medianwert von 486 s bei 10.000 Zeilen.

Ein Fold sieht 4/5 der Zeilen als Kontext und 1/5 als Testzeilen. Die
Folgenlänge ist die Summe:

    Positionen je Fold = Kontextzeilen + Testzeilen

| | Kontext | Test | Positionen | Faktor zu 10.000 | quadratisch |
|---|---|---|---|---|---|
| jetzt | 8.000 | 2.000 | 10.000 | 1 | 1 |
| alle Zeilen, `max_num_rows=10000` | 10.000 | 118.839 | 128.839 | 12,9 | **166×** |
| alle Zeilen, ohne Deckel | 475.355 | 118.839 | 594.194 | 59,4 | **3.531×** |

Daraus:

    mit Deckel:   486 s × 166   =  22,4 h je Datensatz  →  34 Datensätze ≈ 32 Tage
    ohne Deckel:  486 s × 3.531 = 476,6 h je Datensatz  →  34 Datensätze ≈ 675 Tage

Eine Colab-Sitzung endet nach etwa 12 Stunden. Schon im günstigen Fall passt
also kein einzelner Datensatz in eine Sitzung.

### Wald und Boosting

Hier gibt es keine quadratische Komponente. Zwei Schranken, gerechnet je
Datensatz aus der gemessenen Trainingszeit bei 10.000 Zeilen:

    linear     Zeit × (n / 10.000)                        — für Boosting etwa richtig
    n log n    zusätzlich × log2(n) / log2(10.000)        — für den Wald realistischer,
                                                            weil jeder Baum sortiert

| | Random Forest | XGBoost | zusammen |
|---|---|---|---|
| linear | 9,3 h | 1,4 h | **10,6 h** |
| n log n | 14,1 h | 2,2 h | **16,2 h** |

Das ist reine Trainingszeit. Einlesen, Vorverarbeitung und Vorhersage kommen
dazu, und der größte Datensatz ist 2,1 GB groß — bei dem ist der
Arbeitsspeicher das eigentliche Risiko, nicht die Zeit.

---

## Was davon Messung ist und was nicht

Das ist die Unterscheidung, auf die es in der Arbeit ankommt:

**Gemessen:**

- alle Zeiten der Tabelle „Was gemessen ist", auf einer L4 am 15.11.2026
- TabFM auf einer T4 am 14.11.2026: 2.190 Zeilen liefen durch (729 s); bei
  10.000 Zeilen forderte TabFM eine **einzelne** Zuteilung von 23,84 GiB auf
  einer Karte mit 14,56 GiB und brach ab. Beide Punkte stammen aus demselben
  Lauf, sind also vergleichbar: 10.000 / 2.190 = 4,57, und 4,57² = 20,9 trifft
  das Verhältnis der Speicherforderungen. Für den **Speicher** ist das
  quadratische Wachstum damit belegt.

**Aus dem Quelltext abgeleitet, nicht gemessen:**

- dass die **Rechenzeit** quadratisch wächst. Das folgt daraus, dass ein Fold
  eine einzige Folge ist und Aufmerksamkeit quadratisch kostet — für die Zeit
  haben wir aber kein vergleichbares Messpaar. Die 22,4 h je Datensatz sind
  deshalb eine Hochrechnung, keine Messung.
- dass TabDPT auf allen Zeilen in einen Speicherfehler läuft. Das steht so in
  der Doku der Autoren, ist von uns aber nicht ausprobiert.

**Das ist nachmessbar, und das Nötige ist eingebaut.** `--deckel` ersetzt die
feste Zahl 10.000; der Name der Variante folgt aus ihr, sodass solche Läufe
unter `n5000` und `n20000` landen und die Hauptauswertung nicht berühren
können.

Abschnitt 1 von `messungen.ipynb` misst S5E1 und S5E5 **zweimal in derselben
Sitzung**, mit 5.000 und mit 20.000 Zeilen. Viermal so viele Zeilen:

| | erwarteter Faktor |
|---|---|
| linear | **4×** |
| quadratisch | **16×** |

Beide Punkte werden neu gemessen, statt gegen den Lauf vom 15.11. zu
vergleichen. Das ist der Kern: Colab teilt bei jeder Sitzung eine andere
Karte zu, und ein Vergleich über zwei Sitzungen hinweg hätte genau den Fehler,
der in den Daten schon steckt — S5E3 wurde auf einer T4 gemessen, alles
andere auf einer L4.

Zwei weitere Voraussetzungen:

- **Rechenfähigkeit 8.0 oder mehr** (L4, A100). Auf einer T4 rechnet TabFM
  bfloat16 ohne passende Tensorkerne und ist um ein Vielfaches langsamer.
- **Dieselbe `modell_version` in beiden Zeilen.** Die Häppchengröße ist
  deshalb festgenagelt; wird bei 20.000 Zeilen der Speicher knapp, halbiert
  die Hauptschleife die Bündelgröße von selbst, und gemessen wäre die
  Bündelung statt der Folgenlänge. Die Auswertungszelle sagt es, wenn das
  passiert.

Solange diese Messung nicht vorliegt, bleiben die 22,4 h eine Hochrechnung
und müssen in der Arbeit als solche stehen.

---

## Die Lastmessung: wie hoch geht es wirklich?

Alles oben ist entweder Quelltext oder Hochrechnung. Die Frage, bei welcher
Zeilenzahl TabICL und TabPFN auf **unserer** Karte tatsächlich aufhören, ist
damit nicht beantwortet — eine Hochrechnung kennt die Karte nicht. Abschnitt
13 des Notebooks beantwortet sie durch Messen: 25.000 Zeilen, dann jede Stufe
das Doppelte, bis etwas bricht.

Verdoppeln statt Vervierfachen, weil die Decke so auf die Hälfte genau
bestimmt ist statt auf den Faktor vier. Jede Stufe schreibt ihre Zeile
sofort; ein Abbruch von Colab kostet höchstens die laufende Stufe.

### Zwei Decken, die man nicht verwechseln darf

| Decke | Erkennungszeichen | Was sie aussagt |
|---|---|---|
| Weigerung des Pakets | `TabPFNValidationError`, „pretraining limits" | TabPFN rechnet oberhalb seiner Vortrainingsgrenze **nicht**, auch wenn die Karte könnte. |
| Speicher der Karte | `torch.OutOfMemoryError` | Die echte Lastgrenze. |

Nur die zweite ist eine Aussage über die Hardware. Die erste ist eine
Entscheidung von Prior Labs, und `ignore_pretraining_limits=True` übergeht
sie — im Skript als `--tabpfn-ohne-grenzen`. Wer so rechnet, benutzt das
Modell **außerhalb seiner Spezifikation**; das gehört in die Arbeit, falls
solche Zahlen darin vorkommen. Damit es nicht untergeht, trägt jede so
entstandene Zeile `grenzenaus` in `modell_version`.

TabICL hat keine solche Weigerung. Es verkleinert bei Speichermangel von
selbst die Bündelgröße (8 → 4 → 2 → 1) und schreibt in jeden Versuch eine
Zeile; die gemeldete Decke ist die nach `batch1`, also die tiefste, die das
Modell hergibt.

### Warum S4E7 und was das einschränkt

S4E7 hat 11.504.798 Zeilen. Die Leiter geht dort nie die Zeilen aus, sie
endet nur, wenn das Modell endet — bei jedem anderen Datensatz wäre nicht
unterscheidbar, ob die Decke am Modell lag oder an der Tabelle. Bei 50.000
Zeilen hätten 30 von 34 Datensätzen genug Zeilen, bei 200.000 noch 24, bei
500.000 noch 21, bei 1.000.000 nur noch 4.

Der Preis: S4E7 hat bloß **10 Merkmale**. Aufmerksamkeit wächst mit Zeilen
*und* Spalten, die gefundene Zeilenzahl ist also die günstigste und nicht die
allgemeine. Abschnitt 2c von `messungen.ipynb` rechnet dieselbe Stufe deshalb auf S5E12 nach
(700.000 Zeilen, 24 Merkmale). Fällt sie dort um, gilt die Zahl nur für
schmale Tabellen, und genau so muss sie dann auch dastehen.

### Was eine Stufe tatsächlich rechnet

Der Deckel gilt für den ganzen Datensatz, danach wird fünffach gefaltet. Pro
Fold sieht das Modell also etwa 80 % des Deckels als Kontext und 20 % als
Testzeilen — und beides in **einer** Folge, denn ein Fold wird bei diesen
Modellen nicht gestückelt (siehe TabFM oben, für TabICL und TabPFN gilt
dasselbe). Die Spitze im Grafikspeicher, die jede Ergebniszeile in `hinweis`
nennt, bezieht sich auf diese Folge. Fünf Folds heißt außerdem: die Stufe
wird fünfmal gerechnet.

### Was die Messung an dieser Erwartung widerlegt hat

Vor dem Lauf stand hier, die Spitze im Grafikspeicher sei die Zahl, an der
sich quadratisches Wachstum zeige: Sie sei die Größe der
Aufmerksamkeitsmatrix und nichts sonst, während in der Zeit auch Laden und
Vorverarbeitung stecken und den Faktor nach unten drücken.

**Das war falsch, und zwar in der entscheidenden Hälfte.** Über vier Stufen
von 25.000 auf 200.000 Zeilen wächst der Speicher *sublinear* — bei TabICL
mit `n^0,59`, bei TabPFN mit `n^0,71`. Achtmal so viele Zeilen kosten nur
3,5-mal (TabICL) beziehungsweise 4,2-mal (TabPFN) so viel Speicher. Von
quadratisch ist das so weit entfernt wie möglich.

Der Grund: Beide Modelle stückeln. Sie halten nie die ganze
Aufmerksamkeitsmatrix im Speicher, sondern zahlen die quadratische Rechnung
in *Durchgängen* ab. Was wächst, ist deshalb die Zeit, nicht der Platz —
TabICL mit `n^1,26`, TabPFN mit `n^1,55`, und bei der jeweils obersten
Verdopplung schon mit `n^1,67` beziehungsweise `n^1,83`. Der Exponent steigt
also mit der Zeilenzahl: Je größer die Tabelle, desto näher am quadratischen
Verhalten.

Für **TabFM** gilt die alte Überlegung weiter, und das ist kein Widerspruch:
Dort ist ein Fold *eine* Folge, die Testzeilen werden nicht gestückelt (siehe
oben), und genau deshalb lief TabFM auf einer T4 bei 10.000 Zeilen in den
Speicherfehler, während TabICL und TabPFN dort zwanzigmal mehr Zeilen
verkraften. Die Lehre ist also nicht „Speicher wächst nicht quadratisch",
sondern: **Ob der Speicher oder die Zeit zur Grenze wird, entscheidet die
Implementierung, nicht die Architektur.** Das lässt sich nicht herleiten, nur
messen.

### Was beim ersten Versuch schiefging

Der erste Lauf am 05.12.2026 lieferte auf jeder Stufe nur „Keine
Ergebniszeile" — und das lag an zwei Fehlern, die sich gegenseitig verdeckt
haben.

Der erste: `read_token()` beendet das Programm mit `sys.exit`, und das löst
ein `SystemExit` aus. Das ist keine `Exception`, also fängt es das
`except Exception` um den Download nicht. War das Kaggle-Token in der
Colab-Laufzeit nicht gesetzt — nach einem Neustart ist es das nicht —, starb
der ganze Lauf beim ersten fehlenden Datensatz, ohne eine Zeile zu schreiben.

Der zweite: Die Leiter startet `run_models.py` über `subprocess`, und das
schreibt auf Dateideskriptor 1. Umgebogen hat der Jupyter-Kern nur
`sys.stdout`; Deskriptor 1 zeigt weiter auf das Server-Log von Colab. Die
Fehlermeldung war also vorhanden, nur nicht sichtbar, und zu sehen war
ausschließlich die Folge: keine Ergebniszeile.

Beides ist behoben — `token_pruefen()` prüft vorab, und die Zelle liest die
Ausgabe über eine Pipe —, und beides ist eine Lehre fürs Protokoll: Eine
Messvorrichtung, die eine Fehlermeldung verschluckt, misst nicht, sie
schweigt nur lauter. Dieselbe Sorte Fehler wie der vergessene
`pip install tabdpt`, der 34 Fehlerzeilen und eine halbe Stunde Download
gekostet hat.

### Das Ergebnis vom 06.12.2026

Gerechnet auf S4E7, fünf Folds je Stufe, TabICL 2.2.1 und TabPFN 10.3.0
(`V3_5`).

| Zeilen | TabICL Zeit | ×  | TabICL GiB | TabPFN Zeit | × | TabPFN GiB |
|---|---|---|---|---|---|---|
| 25.000 | 50 s | | 4,42 | 106 s | | 2,60 |
| 50.000 | 85 s | 1,69 | 8,71 | 242 s | 2,29 | 4,37 |
| 100.000 | 216 s | 2,53 | 12,64 | 733 s | 3,03 | 7,91 |
| 200.000 | 685 s | 3,18 | 15,38 | 2.602 s | 3,55 | 11,01 |

Die Stufe **400.000** fehlt in der Tabelle, weil sie von Hand beendet wurde —
nicht, weil sie gescheitert ist. Dazu unten der eigene Abschnitt.

**Keine der beiden Decken wurde erreicht.** Weder ein `OutOfMemoryError` noch
ein `TabPFNValidationError` — alle acht Stufen haben gerechnet. Damit steht
zweierlei fest, und beides ist mehr, als die Dokumentation hergibt:

- **TabPFNs Vortrainingsgrenze liegt bei mindestens 160.000 Zeilen.** Bei
  fünf Folds sieht `fit()` 80 % der Stufe, bei 200.000 also 160.000 Zeilen,
  und `_validate_num_samples_and_features` hat nicht widersprochen. Die oft
  zitierten „10.000 Zeilen von TabPFN" sind damit für unseren Checkpoint um
  mehr als eine Größenordnung zu niedrig. Der Schalter
  `--tabpfn-ohne-grenzen` war nie nötig.
- **Die Grenze ist die Zeit, nicht die Karte.** Bei 200.000 Zeilen brauchte
  TabPFN 43 Minuten für einen Datensatz und hatte noch Speicher frei.

Die Hochrechnung auf S4E7 ganz (11.504.798 Zeilen, also 58-mal die oberste
Stufe) mit dem lokalen Exponenten `n^1,83`: in der Größenordnung von
**10.000 Stunden** für TabPFN. Das ist keine Frage der Karte mehr.

### Gerechnet wurde auf einer L4 — und das ändert mehr als die Zahlen

Aus dem Zellenprotokoll, jede Stufe gleich:

```
GPU: NVIDIA L4 | Rechenfaehigkeit 8.9 | 22.0 GiB
```

Das ist **nicht** die Karte der Hauptauswertung. Dort lief eine T4 mit 14,56
GiB, belegt durch deren eigene Fehlermeldung in der TabFM-Zeile von S4E7.
TabICLs 15,38 GiB bei 200.000 Zeilen wären auf ihr unmöglich gewesen. Die acht
Leiterzeilen gehören also zu einer anderen Karte als die 10.000er-Zeilen, mit
denen sie verglichen werden — und in keiner Ergebniszeile stand welche:
`umgebung` hält Ort, Python-, scikit-learn- und XGBoost-Version, aber nicht
die GPU.

Für die Metrikwerte ist das gleichgültig, die sind bei festem Startwert
kartenunabhängig; die AUC-Reihe weiter unten bleibt also gültig. Für jede
Zeit- und jede Speicherangabe ist es das nicht, und es ist dieselbe Falle, in
die die TabFM-Herleitung schon einmal getappt ist. Seit dem 07.12.2026 steht
die Karte neben der Spitze: `Grafikspeicher Spitze 15.38 GiB auf NVIDIA L4
22.03 GiB`. Für die acht Zeilen vom 06.12. ist sie aus dem Protokoll
nachgetragen: **NVIDIA L4, 22,0 GiB, Rechenfähigkeit 8.9.**

**Die Folge reicht weiter als die Lastmessung.** Eine L4 hat
Rechenfähigkeit 8.9, und damit ist die Bedingung erfüllt, an der TabDPT
bisher gescheitert ist: FlashAttention braucht `sm80` oder mehr, die T4 hat
7.5. Abschnitt 8 des Laufnotebooks ist auf dieser Laufzeit also lauffähig. Dass
TabICL anstelle von TabDPT in die Arbeit kommt, war eine Entscheidung *unter
der Annahme*, dass keine L4 zu bekommen ist — diese Annahme gilt nicht mehr
und die Entscheidung ist neu zu treffen. Begründung und Abwägung stehen in
`README.md` unter „TabICL wäre der Ausweg". Nicht übersehen: Colab teilt eine
L4 nicht zu, es *vergibt* sie, und wer darauf baut, baut auf eine Zuteilung,
die beim nächsten Start ausbleiben kann.

### Breite kostet weniger als befürchtet

Der Vorbehalt oben — S4E7 hat nur 10 Merkmale, die gefundene Zeilenzahl sei
die günstigste — ist durch 13c geprüft und fällt kleiner aus als erwartet.
Dieselbe Stufe von 100.000 Zeilen auf S5E12 mit 24 Merkmalen, also 2,4-mal so
breit:

| | Zeit | Speicher |
|---|---|---|
| TabICL | 216 → 255 s (×1,18) | 12,64 → 15,39 GiB (×1,22) |
| TabPFN | 733 → 778 s (×1,06) | 7,91 → 8,52 GiB (×1,08) |

2,4-mal so viele Spalten kosten also 6 bis 22 Prozent. Die Zeilenzahl ist
bei diesen beiden Modellen die Größe, auf die es ankommt — anders als die
Spaltenzahl, für die TabPFN mit 500 beziehungsweise 2.000 Merkmalen ohnehin
weit über unseren Datensätzen liegt. Der Vorbehalt bleibt bestehen, aber als
kleiner Posten, nicht als Einschränkung der ganzen Zahl.

### Was die Leiter nebenbei über die Deckelung sagt

Die interessanteste Zahl war nicht gesucht. Alle Stufen rechnen dieselbe
Metrik auf demselben Datensatz, die AUC-Werte sind also direkt vergleichbar —
bei TabICL sogar über die 10.000er-Zeile hinweg, weil dort dieselbe
Paketversion 2.2.1 lief.

| Zeilen | TabICL AUC | Streuung der Folds | TabPFN AUC | Streuung |
|---|---|---|---|---|
| 10.000 | 0,8524 | 0,0049 | 0,8694 ¹ | 0,0103 |
| 25.000 | 0,8566 | 0,0058 | 0,8709 | 0,0037 |
| 50.000 | **0,8616** | 0,0036 | 0,8761 | 0,0039 |
| 100.000 | 0,8609 | 0,0026 | **0,8765** | 0,0010 |
| 200.000 | 0,8586 | 0,0028 | 0,8758 | 0,0010 |

¹ TabPFN 10.0.0, alle anderen TabPFN-Zeilen 10.3.0 — dieser eine Punkt ist
nicht versionsrein.

**Zwanzigmal mehr Zeilen bringen TabICL +0,006 AUC** (10.000 → 50.000, danach
nichts mehr). Zum Vergleich: Der Abstand zu Random Forest (0,8419) und
XGBoost (0,8433) auf demselben Datensatz bei 10.000 Zeilen beträgt 0,009 bis
0,010. Der gesamte Gewinn aus zwanzigfacher Datenmenge ist also kleiner als
der Vorsprung, den TabICL bei 10.000 Zeilen schon hat.

Der Rückgang nach dem Höchstwert (TabICL −0,0029 von 50.000 auf 200.000) liegt
innerhalb der Fold-Streuung und ist **kein belegter Abfall**; belegt ist nur
das Plateau. Der Anstieg von 10.000 auf 50.000 ist dagegen etwa dreimal so
groß wie die zugehörige Streuung und damit reell.

Deutlich wird noch etwas anderes: **Die Streuung über die Folds schrumpft mit
der Zeilenzahl**, bei TabPFN von 0,0103 auf 0,0010. Die Deckelung kostet also
kaum Leistung, aber sie macht jede einzelne Messung ungenauer — und das ist
für eine Arbeit, die Modelle über Ränge vergleicht, der wichtigere Posten:
Bei 10.000 Zeilen hat TabPFN auf diesem Datensatz eine Fold-Spanne von 0,025,
und Unterschiede dieser Größe entscheiden über Rangplätze.

Alles hiervon gilt für **einen** Datensatz. S4E7 ist eine Versicherungs-
Zielgruppenaufgabe, bei der die AUC früh sättigt; dass andere Datensätze
anders reagieren, ist damit nicht ausgeschlossen, nur nicht geprüft.

### Die Stufe 400.000: abgebrochen, nicht gescheitert

Bei 400.000 Zeilen schrieb PyTorch für beide Modelle Zeilen dieser Art:

```
[W1206 19:18:41] CUDACachingAllocator.cpp:3934] memory allocation failed with
OOM on device 0 while trying to allocate 1639972864 bytes
(free: 116523008, total: 23659151360)
```

Das sieht wie das Ende aus, ist aber eine **Warnung** — `[W]`, nicht `[E]`.
Der Speicherverwalter von PyTorch hat einen Block von 1,53 GiB nicht
bekommen, räumt daraufhin seinen Vorrat leer und versucht es erneut. Erst
wenn auch das nicht reicht, wirft er einen `torch.OutOfMemoryError`, und der
erscheint als Python-Fehler und als Fehlerzeile in der Ergebnisdatei. Beides
ist nicht passiert.

Dass der Lauf weiterlief, ist belegbar: Der `KeyboardInterrupt` kam aus
`for zeile in lauf.stdout`, also aus dem Lesen von einem **lebenden**
Kindprozess. Wäre der gestorben, hätte die Schleife von selbst geendet.
TabICL rechnete bei der Unterbrechung schon 18 Minuten (19:18:41 bis
19:36:45), bei erwarteten rund 36.

Was die Stufe trotzdem hergibt, und das ist nicht wenig: **Bei 400.000 Zeilen
waren von 22,03 GiB nur noch 116 MB frei**, und der Verwalter lief fünfmal in
zwei Sekunden in dieselbe Wand. Die Decke für TabICL auf einer L4 liegt damit
eingeklemmt zwischen 200.000 Zeilen (15,38 GiB Spitze, reichlich Luft) und
400.000 (am Anschlag). Ob 400.000 durchgelaufen wäre, ist offen — aber selbst
wenn, wäre die Zeit dieser Stufe keine brauchbare Messung mehr, weil der
Verwalter seinen Vorrat laufend neu aufbauen muss.

Zwei Beobachtungen am Rand, beide ohne Erklärung:

- Beide Modelle wollten **genau dieselben** 1.639.972.864 Bytes. Bei zwei
  verschiedenen Architekturen ist das auffällig und einen Blick wert, bevor
  man die Zahl deutet.
- **TabICLs eigener Rückfall auf kleinere Bündel hat nicht gegriffen.** Er
  hängt an einer abgefangenen Ausnahme, und die kam nie — der Verwalter hat
  den Engpass vorher aufgelöst. Der Rückfall schützt also vor dem harten
  Speicherfehler, nicht vor dem Verwalter-Gedränge davor.

Die Leiterzelle warnt jetzt beim ersten Auftreten ausdrücklich, dass diese
Zeilen kein Abbruch sind und man nicht unterbrechen soll.

### Was noch offen ist

- **Die Stufe 400.000 ist nachzufahren**, diesmal ohne Unterbrechung — für
  **TabICL**, wo rund 36 Minuten zu erwarten sind. Für TabPFN nicht: Schon
  200.000 kosteten dort 43 Minuten, 400.000 lägen bei zweieinhalb Stunden und
  über dem Zeitbudget. Bei TabPFN ist 200.000 das praktische Ende, und das
  ist gemessen.
- **Die S5E12-Zeile von TabPFN trägt `grenzenaus`**, obwohl die Grenze nie
  erreicht wurde — 13c gibt den Schalter unbesehen mit. Der Lauf war damit
  sachlich in Ordnung, die Markierung aber irreführend. Wer die Zeile zitiert,
  rechnet sie besser ohne den Schalter nach (etwa 13 Minuten).
- **TabPFN 10.0.0 gegen 10.3.0.** Die 34 Zeilen der Hauptauswertung sind
  einheitlich 10.0.0, die Leiter lief unter 10.3.0. Ob die beiden Versionen
  denselben Wert liefern, ist mit einer Stufe `--deckel 10000` auf S4E7 in
  90 Sekunden zu prüfen: Kommt wieder 0,869368 heraus, sind sie
  austauschbar. Bis dahin sollte `tabpfn` in der Installationszelle
  festgenagelt werden, so wie scikit-learn und XGBoost es sind — sonst mischt
  schon ein einzelner nachgerechneter Datensatz zwei Versionen.

## Was daraus für die Arbeit folgt

Die Deckelung auf 10.000 Zeilen ist **keine technische Notwendigkeit**,
sondern eine methodische Entscheidung, und sie muss als solche begründet
werden: Alle Modelle sollen dieselbe Datenmenge sehen. Ohne Deckelung bekäme
jedes Modell eine andere Menge Kontext, und gemessen würde, wie viel ein
Modell verkraftet, statt wie gut es damit umgeht.

Die Variante `voll` für Wald und Boosting bleibt sinnvoll, aber als **eigene
Frage**: Sie zeigt, was die Deckelung diese beiden Modelle kostet. Sie taugt
nicht als Vergleich gegen die Fundamentmodelle, denn dann stünden 594.000
Zeilen gegen 10.000, und verglichen würden Datenmengen statt Verfahren.

Was in die Limitationen gehört:

- Genutzt werden 1,1 % der vorhandenen Zeilen.
- Ob die Rangfolge bei mehr Zeilen dieselbe bleibt, ist offen. Wald und
  Boosting profitieren erfahrungsgemäß stärker von mehr Daten als
  In-Context-Modelle, deren Kontext begrenzt ist — geprüft haben wir das
  nicht.
- Die TabFM-Gewichte stehen unter `tabfm-non-commercial-v1.0` und sind auf
  nicht-kommerzielle Nutzung ohne Produktionsbetrieb beschränkt. Für die
  Arbeit unproblematisch, für eine Weiterverwendung nicht.
