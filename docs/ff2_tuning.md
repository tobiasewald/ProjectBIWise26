# Hyperparameter-Tuning von Random Forest und XGBoost (FF2)

Entwurf für den Abschnitt "Model Implementation and Configuration". Gemessen
wird noch nichts, hier steht nur, wie gemessen werden soll.

## Aufbau

Die zweite Forschungsfrage vergleicht getunte Bäume mit den ungetunten
Ergebnissen aus Forschungsfrage 1. Damit dieser Vergleich trägt, müssen beide
Seiten auf denselben Daten und denselben Folds beruhen. Für die vier
ausgewählten Datensätze gilt deshalb unverändert, was auch für FF1 galt:
Obergrenze von 10.000 Zeilen, dieselbe fünffache Cross-Validation mit
demselben Startwert, dieselbe Kaggle-Metrik je Datensatz. Die ungetunten
Werte werden nicht neu erhoben, sondern aus der bestehenden Ergebnistabelle
übernommen.

Das Tuning findet **innerhalb** jedes der fünf äußeren Folds statt
(geschachtelte Cross-Validation):

```
für jeden der 5 äußeren Folds:
    Trainingsteil (4/5)  ->  Suche nach Hyperparametern
                             bewertet über eine innere 3-fache CV
    bester Satz          ->  auf dem ganzen Trainingsteil neu trainiert
    Testteil (1/5)       ->  einmal bewertet, dieser Wert zählt
```

Der Grund dafür ist der entscheidende Punkt des Abschnitts: Wird die Suche
einmal auf dem gesamten Datensatz durchgeführt und das Ergebnis anschließend
über alle Folds bewertet, haben die gewählten Hyperparameter die Testdaten
bereits gesehen. Der gemessene Gewinn fällt dann systematisch zu hoch aus,
und zwar genau bei der Frage, die hier gestellt wird — ob Tuning ausreicht,
um die Fundamentmodelle einzuholen. Die geschachtelte Variante kostet mehr
Rechenzeit, liefert aber eine Schätzung, die auf ungesehenen Daten beruht.

Aus den fünf äußeren Werten werden wie in FF1 Mittelwert und
Standardabweichung gebildet. Dadurch sind getunt und ungetunt Fold für Fold
vergleichbar.

## Suchverfahren

Gesucht wird mit einer Zufallssuche über einen festen Suchraum
(`RandomizedSearchCV` aus scikit-learn). Ein vollständiges Gitter scheidet
aus, weil der sinnvolle Raum von XGBoost bereits bei wenigen Werten je
Parameter mehrere tausend Kombinationen umfasst. Bei gleichem Budget deckt
eine Zufallssuche den Raum breiter ab, weil sie ihre Versuche nicht auf
wenige Werte je Achse verteilt (Bergstra & Bengio 2012).

Das Budget beträgt **50 Ziehungen je Modell, Datensatz und äußerem Fold** und
ist für Random Forest und XGBoost identisch. Das ist wichtig, weil sonst
nicht die Modelle verglichen würden, sondern der Aufwand. Bewertet wird jede
Ziehung mit derselben Metrik, mit der auch der Datensatz bewertet wird — bei
RMSE und RMSLE mit gedrehtem Vorzeichen, weil die Suche immer den größten
Wert sucht.

Der Startwert der Ziehung ist fest. In allen fünf äußeren Folds wird deshalb
dieselbe Menge von 50 Kandidaten geprüft; nur die Entscheidung, welcher davon
gewinnt, fällt je Fold neu. Das hält den Vergleich sauber: Unterschiede
zwischen den Folds stammen aus den Daten und nicht aus einer anderen
Ziehung.

Daraus ergeben sich 4 Datensätze × 2 Modelle × 5 äußere Folds × 50 Ziehungen ×
3 innere Folds = 6.000 Modellanpassungen, dazu 40 abschließende
Anpassungen auf dem jeweils ganzen Trainingsteil.

Gemessen auf s5e6 (Windows, 10.000 Zeilen): Random Forest 626 Sekunden,
XGBoost 945 Sekunden, zusammen rund 26 Minuten für einen Datensatz. Für alle
vier ist mit anderthalb bis drei Stunden zu rechnen. `--tuning-versuche` ist
der direkte Hebel, wenn das zu lang wird.

## Suchräume

| Random Forest | Bereich |
|---|---|
| n_estimators | 100 – 1000 |
| max_depth | ohne Begrenzung oder 5 – 50 |
| min_samples_split | 2 – 20 |
| min_samples_leaf | 1 – 20 |
| max_features | sqrt, log2, 0,3 – 1,0 |

| XGBoost | Bereich |
|---|---|
| n_estimators | 100 – 1500 |
| learning_rate | 0,01 – 0,3 (logarithmisch) |
| max_depth | 3 – 12 |
| min_child_weight | 1 – 20 |
| subsample | 0,5 – 1,0 |
| colsample_bytree | 0,5 – 1,0 |
| reg_lambda | 0,001 – 10 (logarithmisch) |
| reg_alpha | 0,001 – 10 (logarithmisch) |
| gamma | 0 – 5 |

Die Vorverarbeitung bleibt dieselbe wie in FF1 und wird nicht mitgetunt. Sonst
wären zwei Dinge gleichzeitig verändert und der gemessene Gewinn ließe sich
nicht mehr dem Tuning zuschreiben.

## Was aufgezeichnet wird

Die Ergebniszeilen stehen in derselben Datei und mit denselben Spalten wie
die ungetunten. Das Modell heißt `rf_tuned` bzw. `xgb_tuned`, und Budget und
innere Folds stehen in `modell_version` — Zeilen mit verschiedenem Budget
dürfen nicht gemischt werden.

Die **Tuningzeit** steckt in `sekunden_fit`, weil die Suche innerhalb von
`fit()` stattfindet. Sie gehört in den Laufzeitvergleich, weil der Vorteil
der Bäume in FF1 gerade ihre Geschwindigkeit war. Ein getunter Baum, der ein
Fundamentmodell einholt, hat dafür ein Vielfaches an Rechenzeit gebraucht;
ohne diese Zahl sieht das Tuning kostenlos aus.

Die **gewählten Hyperparameter** je äußerem Fold stehen in
`tuning_params.csv` neben der Ergebnisdatei. Weil in jedem Fold dieselben 50
Kandidaten zur Wahl stehen, bedeuten abweichende Entscheidungen echte
Unterschiede in den Daten: Wenn fünf Folds fünf weit auseinanderliegende
Konfigurationen wählen, ist der gemessene Gewinn eher Rauschen als Tuning,
und das gehört in die Diskussion.

## Finale Modelle

Als finale Konfiguration je Datensatz und Modell wird einmal auf allen
10.000 Zeilen gesucht. Das Ergebnis gehört als Tabelle in den Anhang: Das
ist es, was man nach dieser Untersuchung einsetzen würde.

Ursprünglich sollte hier die Konfiguration stehen, die in den meisten der
fünf Folds gewonnen hat. Darauf kann man sich nicht verlassen, denn wie
einig sich die Folds sind, hängt am Datensatz. Die beiden gemessenen Fälle
sind die beiden Extreme:

| Datensatz | Einigkeit der fünf Folds |
| --- | --- |
| s4e8 (Mushrooms, MCC 0,97) | alle fünf wählten **dieselbe** Konfiguration, bei beiden Modellen, in jedem Parameter |
| s5e6 (Fertilizers, MAP@3 0,28) | alle fünf wählten **verschiedene** Konfigurationen, bei beiden Modellen, in jedem Parameter |

Das ist selbst ein Ergebnis und gehört in die Diskussion. Wo ein Datensatz
klar trennbar ist, findet jede Aufteilung denselben Sieger. Wo kaum Signal
da ist, ist die Oberfläche flach: Viele Einstellungen sind ungefähr gleich
gut, und welche gewinnt, entscheidet die Aufteilung. Im zweiten Fall ist
der gemessene Gewinn durch Tuning belastbarer als die gewählten Parameter
— die Parametertabelle im Anhang ist dort nicht als „so muss man es
einstellen" zu lesen.

Weil der Startwert der Suche über alle Folds und Datensätze gleich ist,
sind auch die 50 Kandidaten überall dieselben. Taucht in zwei Tabellen
dieselbe Zeile auf, ist das kein Zufall, sondern derselbe Kandidat.

Ein darauf trainiertes Modell liefert jedoch **keine** Zahl für den
Ergebnisteil. Für ein Modell, das auf allen 10.000 Zeilen trainiert wurde,
gibt es keine ungesehenen Daten mehr; die Werte im Ergebnisteil stammen
ausschließlich aus der geschachtelten Cross-Validation. Die finale
Konfiguration dokumentiert die Parameterwahl, sie belegt keine Leistung.

## Aufruf

Jede Person tunt ihre eigenen Datensaetze. Der Aufruf ist fuer alle derselbe,
nur die Slugs hinter `--only` werden ausgetauscht:

```
python scripts/run_models.py --modelle rf_tuned xgb_tuned --only <eigene slugs>
```

Am Code ist dabei nichts anzupassen. Suchraum, Budget, Zahl der Folds und
Metrik stehen in `run_models.py` und sind fuer alle gleich - sonst waeren die
Ergebnisse untereinander nicht vergleichbar. Die Aufgabenart erkennt das
Skript am Datensatz selbst, die vier aus Forschungsfrage 2 decken binaere
Klassifikation (s4e8, MCC), Multiklasse (s5e6, MAP@3; s6e7, Balanced
Accuracy) und Regression (s5e4, RMSE) ab.

Wer das Budget aendert, muss das mit den anderen absprechen.

`--tuning-versuche` und `--tuning-innen` ändern das Budget. Beide stehen in
`modell_version`, ein Lauf mit anderem Budget überschreibt also nichts,
sondern ergibt eine eigene Zeilengruppe.

## Offen

1. Wird ein Fundamentmodell ebenfalls getunt? Vorschlag: nein. TabPFN hat
   kaum Stellschrauben, die die Vorhersage ändern, und die Forschungsfrage
   ist nach den Bäumen formuliert. Als Vergleichspunkt bleiben die
   ungetunten TFM-Werte aus FF1 stehen, was in der Arbeit so benannt werden
   muss.
2. Budget 50 Versuche — mehr geht, kostet aber linear Zeit.
3. Bleibt es bei den vier Datensätzen aus Tabelle 3?
