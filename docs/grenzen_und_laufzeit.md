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

1. **Bei den Fundamentmodellen müsste man eine Voreinstellung überschreiben.**
   TabPFN bricht oberhalb seiner Grenze mit einem Fehler ab, den man nur mit
   `ignore_pretraining_limits=True` wegschaltet; TabFM und TabDPT nehmen
   voreingestellt *alle* Zeilen als Kontext und laufen damit in einen
   Speicherfehler. In allen drei Fällen müsste man also etwas verstellen — und
   genau das untersucht die Arbeit nicht. Verglichen werden ungetunte
   Voreinstellungen.
2. **Bei TabFM käme die Rechenzeit obendrauf.** Hochgerechnet rund 22 Stunden
   je Datensatz, bei 34 Datensätzen etwa einen Monat. Eine Colab-Sitzung
   bricht nach etwa 12 Stunden ab, ein einzelner Datensatz passt also nicht
   einmal in eine Sitzung.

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
| **TabPFN-3.5** (unsere) | steht im Checkpoint | ebenso | ebenso |

Ab Version 3 liest TabPFN diese Werte aus der Gewichtsdatei statt aus dem
Paket. Im Quelltext steht das so:

> Note that for model versions after v2, the inference config is stored in
> the checkpoints itself and this function is not called.

`tabpfn/inference_config.py`, `InferenceConfig.get_default()`

Den Wert für 3.5 haben wir nicht ausgelesen — dafür bräuchte man die
Gewichtsdatei, und die liegt nur in Colab. Bekannt ist: **er ist mindestens
10.000**, denn unsere Läufe mit 10.000 Zeilen gehen ohne
`ignore_pretraining_limits` durch. Die oft zitierten „10.000 Zeilen von
TabPFN" sind der Wert von TabPFN-**2** und binden uns nicht.

Auslesen lässt sich der Wert auch ohne die Datei zu öffnen: Die Leiter in
Abschnitt 13 des Notebooks steigt, bis `TabPFNValidationError` kommt. Die
Stufe darunter ist dann die Grenze, auf den Stufenschritt genau. Das ist
zitierbar als Messung an unserem Checkpoint, nicht als Angabe aus der
Dokumentation.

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

33 Datensätze mit bekannter Zeilenzahl, zusammen 29.671.882 Zeilen.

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

Abschnitt 11 des Colab-Notebooks misst S5E1 und S5E5 **zweimal in derselben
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
Zeilen hätten 29 von 33 Datensätzen genug Zeilen, bei 200.000 noch 24, bei
500.000 noch 21, bei 1.000.000 nur noch 4.

Der Preis: S4E7 hat bloß **10 Merkmale**. Aufmerksamkeit wächst mit Zeilen
*und* Spalten, die gefundene Zeilenzahl ist also die günstigste und nicht die
allgemeine. Abschnitt 13c rechnet dieselbe Stufe deshalb auf S5E12 nach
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

### Warum der Speicher mehr sagt als die Zeit

In der gemessenen Zeit stecken Laden, Vorverarbeitung und Fold-Aufteilung mit,
und die wachsen linear. Sie drücken den Zeitfaktor nach unten und lassen
quadratisches Wachstum linearer aussehen, als es ist — bei 10.000 Zeilen war
dieser Anteil groß genug, dass TabICL zwischen 2.190 und 10.000 Zeilen nur den
Faktor 1,48 brauchte statt 4,57. Die Spitze im Grafikspeicher hat diesen
Anteil nicht: Sie ist die Größe der Aufmerksamkeitsmatrix und nichts sonst.
Deshalb steht sie in der Auswertung neben der Zeit, und deshalb ist sie die
Zahl, an der sich quadratisches Wachstum zeigt.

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

### Was dabei herauskommt, steht noch nicht hier

Die Leiter ist gebaut, trocken geprüft und einmal am echten Fehlerfall
nachgestellt, aber noch nicht erfolgreich gelaufen. Die Zahlen trägt der
nächste Colab-Lauf nach. Bis dahin gilt für die Arbeit weiter, was unten
steht.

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
