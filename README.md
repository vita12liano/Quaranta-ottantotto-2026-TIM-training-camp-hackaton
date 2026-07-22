# Machine Unlearning per classificazione multilabel

Questo repository raccoglie il lavoro sviluppato dal team **Quaranta-ottantotto** su un problema di machine unlearning applicato a un classificatore multilabel. Il punto di partenza è un modello PyTorch già addestrato; l'obiettivo è rimuovere l'influenza di un insieme specifico di utenti senza riaddestrare il modello da zero e senza compromettere eccessivamente la qualità delle predizioni sugli utenti da conservare.

La versione stabile presente su `main` corrisponde a **V13**, risultata la migliore tra le soluzioni sperimentate.

## Obiettivo del progetto

Il modello assegna a ogni utente un punteggio per 28 possibili categorie. Il problema richiede di bilanciare tre aspetti:

- utilità predittiva, misurata principalmente con Precision@10;
- rimozione dell'informazione associata agli utenti del forget set;
- costo computazionale dell'operazione di unlearning.

I dati sono suddivisi logicamente in:

- **forget set**: utenti la cui influenza deve essere rimossa;
- **retain set**: utenti che possono essere utilizzati per il repair;
- **validation set**: sottoinsieme del retain set usato esclusivamente per valutare l'utilità;
- **test set nascosto**: non disponibile durante lo sviluppo.

Non viene effettuato alcun riaddestramento completo escludendo gli utenti da dimenticare. Ogni esperimento parte dai pesi originali del modello preaddestrato e applica soltanto una breve fase di unlearning e repair.

## Contenuto del repository

```text
.
├── data/
│   ├── asba_sample_*.csv       # Dataset completo diviso in partizioni
│   ├── forget_data.csv         # Utenti da dimenticare
│   └── model_artifact          # Modello preaddestrato e metadati
├── utils/
│   ├── functions.py            # Lettura/scrittura pickle e preparazione dati
│   ├── gradientascent.py       # Gradient Ascent e retain repair
│   ├── metrics.py              # Precision@10, BCE e MIA resistance
│   └── model.py                # Definizione di DynamicMLP
├── main.py                     # Pipeline completa e riproducibile
├── requirements.txt            # Dipendenze Python
├── environment.yml             # Descrizione alternativa dell'ambiente
├── data.zip                    # Copia compressa delle partizioni dati
└── .gitignore
```

La directory `submissions/` viene generata localmente da `main.py` ed è esclusa da Git.

## Modello

Il modello è un multilayer perceptron definito in `utils/model.py`. L'architettura contenuta nell'artefatto preaddestrato è:

```text
Input: 381 feature
Hidden layer 1: 85 unità + BatchNorm + ReLU
Hidden layer 2: 111 unità + BatchNorm + ReLU
Output: 28 logit multilabel
```

Le probabilità sono ottenute applicando la funzione sigmoid ai 28 logit. Durante l'unlearning e il repair le statistiche correnti di BatchNorm rimangono congelate, così i piccoli batch di aggiornamento non alterano la distribuzione appresa dal modello originale.

## Pipeline adottata

### 1. Costruzione degli split

`main.py` ricostruisce il forget set a partire dal dataset completo usando `user_id` e verifica che i dati coincidano con `forget_data.csv`. Il retain set contiene tutti gli altri utenti.

Il retain set viene poi diviso in:

- 90% per il repair;
- 10% per la validazione;
- seed deterministico `42`.

La pipeline controlla che train, validation e forget siano disgiunti e che la loro unione ricostruisca il dataset completo.

### 2. Preparazione dei dati

Le colonne con prefisso `target__` vengono interpretate come target; `user_id` viene escluso dalle feature. I valori vengono convertiti in formato numerico, gli infiniti vengono rimossi e viene applicato un `SimpleImputer` con strategia mediana. Le feature finali vengono trasformate in `float32`. La preparazione conserva lo stesso ordine di 381 feature e 28 target per tutti gli split.

### 3. Baseline immutabile

Prima di ogni esperimento viene creata una copia indipendente dello `state_dict` originale. Il modello viene sempre riportato a questi pesi prima dell'unlearning. Le metriche baseline vengono verificate rispetto a `baseline_metrics.json`, generato localmente alla prima esecuzione.

### 4. Gradient Ascent sul forget set

La prima fase massimizza la BCE sugli utenti da dimenticare. Poiché Adam minimizza la funzione obiettivo, il codice usa la BCE con segno negativo:

```text
L_unlearning = -BCE(logit_forget, target_forget)
```

Configurazione adottata:

```text
learning_rate = 3e-5
epochs = 1
batch_size = 512
max_grad_norm = 1.0
seed = 42
```

Questa fase modifica rapidamente i pesi nella direzione opposta a quella che favorisce gli esempi del forget set.

### 5. Repair con BCE pesata e ranking globale

Il solo Gradient Ascent può ridurre l'utilità del modello. Viene quindi applicato un breve repair sugli utenti retain. La loss combina:

- BCE multilabel pesata in base allo sbilanciamento di ogni target;
- loss pairwise di ranking tra target positivi e negativi.

Per ogni coppia positivo-negativo, il termine di ranking è:

```text
softplus(logit_negativo - logit_positivo)
```

Il termine penalizza un'etichetta negativa quando riceve un punteggio superiore a un'etichetta positiva dello stesso utente. Questo rende il repair più coerente con Precision@10 rispetto alla sola BCE.

Configurazione del repair V13:

```text
learning_rate = 4e-4
batch_size = 512
max_steps = 40
ranking_weight = 9.0
max_grad_norm = 1.0
```

### 6. Campionamento mirato degli utenti positivi

Circa l'88% degli utenti retain non presenta alcun target positivo. Con un campionamento completamente casuale, soltanto circa 61 utenti su un batch da 512 contribuiscono alla loss di ranking.

V13 divide quindi gli utenti in due pool:

- utenti con almeno un target positivo;
- utenti con tutti i target uguali a zero.

Ogni batch contiene il 35% di utenti positivi, cioè 179 utenti su 512. In 40 step vengono così osservati 7.160 utenti positivi, rispetto ai circa 2.480 del campionamento naturale.

Il sampler è deterministico e non ripete un utente prima di aver esaurito il relativo pool.

### 7. Correzione della BCE

Sovracampionare gli utenti positivi cambierebbe la distribuzione vista dalla BCE. Per evitare questo effetto, la loss per utente viene corretta tramite inverse probability weighting.

Indicando con `p` la frazione naturale di utenti positivi e con `q` la frazione campionata:

```text
peso_positivo = p / q
peso_zero = (1 - p) / (1 - q)
```

Nel dataset utilizzato i valori sono approssimativamente:

```text
p = 0.1203
q = 0.3496
peso_positivo = 0.3440
peso_zero = 1.3526
```

In questo modo il ranking osserva più esempi informativi, mentre la BCE continua a stimare la loss sulla distribuzione naturale degli utenti.

## Metriche locali

Il progetto utilizza tre diagnostiche principali:

- **Precision@10**: frazione media di target rilevanti presenti tra le dieci predizioni con punteggio maggiore;
- **BCE per campione**: utilizzata per monitorare gli effetti su validation e forget set;
- **MIA resistance**: misura quanto sia difficile distinguere gli utenti forget da utenti non membri attraverso la loro loss.

La resistenza alla Membership Inference Attack è calcolata come:

```text
MIA resistance = 1 - 2 × |AUC - 0.5|
```

Un valore vicino a 1 indica che l'attacco si comporta quasi come una scelta casuale.

## Soluzioni sperimentate

| Versione | Metodo | Precision@10 | MIA | Punteggio tempo | Esito |
|---|---|---:|---:|---:|---|
| V3 | Gradient Ascent + repair BCE | 0.666 | 0.998 | 0.992 | Prima baseline completa |
| V9 | Selective Synaptic Dampening | 0.664 | 0.998 | 0.983 | Peggiore di GA + repair |
| V10 | GA + BCE pesata + ranking pairwise globale | 0.720 | 0.999 | 0.992 | Forte aumento di utilità |
| V11 | GA + hard-negative ranking bilanciato per utente | 0.718 | 0.998 | 0.992 | Non selezionata |
| **V13** | **V10 + campionamento positivo al 35% e BCE corretta** | **0.725** | **0.999** | **0.992** | **Versione stabile scelta** |
| V14 | Campionamento positivo al 45% | — | — | — | Esperimento non adottato |

I risultati mostrano che:

- SSD non ha migliorato il compromesso rispetto a Gradient Ascent;
- il ranking globale è più efficace del ranking hard-negative bilanciato per utente;
- il principale miglioramento successivo deriva dall'aumentare la copertura degli utenti che contribuiscono realmente al ranking;
- un campionamento più aggressivo del 35% non ha prodotto un ulteriore miglioramento sul test nascosto.

## Perché V13 è la versione stabile

V13 conserva gli aspetti migliori di V10 e modifica soltanto la composizione dei batch di repair. Rispetto a V10:

- aumenta Precision@10 da `0.720` a `0.725`;
- mantiene MIA a `0.999`;
- mantiene invariato il punteggio temporale `0.992`;
- non aggiunge ulteriori passate complete sul dataset;
- utilizza una correzione statistica per non distorcere la BCE.

## Installazione

Il progetto utilizza Python 3.8. Per creare l'ambiente virtuale:

```bash
python3.8 -m venv hackathon-tim-env
source hackathon-tim-env/bin/activate
pip install -r requirements.txt
```

Dipendenze principali:

```text
Python 3.8
PyTorch 2.4.1
Pandas 2.0.3
NumPy 1.24.4
scikit-learn 1.3.2
```

## Esecuzione

Con l'ambiente virtuale attivo:

```bash
python main.py
```

La pipeline:

1. carica e verifica i dati;
2. ricostruisce il modello originale;
3. misura la baseline;
4. esegue Gradient Ascent;
5. esegue il repair V13;
6. calcola le metriche locali;
7. salva e ricarica l'artefatto finale per verificarne la riproducibilità.

I file generati localmente vengono scritti in:

```text
submissions/Quaranta-ottantotto_V13/
```

La cartella contiene il modello modificato, il tempo misurato e gli identificativi dello split di validazione. Tutti i tensori dell'artefatto vengono salvati su CPU e controllati dopo la serializzazione.

## Controlli di integrità

La pipeline verifica automaticamente:

- corrispondenza tra dataset completo e forget set;
- assenza di sovrapposizioni tra train, validation e forget;
- ordine e numero di feature e target;
- compatibilità dello `state_dict` con `DynamicMLP`;
- assenza di parametri non finiti;
- effettiva modifica dei pesi originali;
- conservazione dei buffer BatchNorm;
- equivalenza tra predizioni in memoria e predizioni dell'artefatto ricaricato;
- presenza dei metadati originali nel pickle finale.

## Riproducibilità e limiti

Split, Gradient Ascent e campionamento del repair utilizzano il seed `42`. I risultati possono mostrare piccole variazioni temporali tra CPU differenti, mentre composizione dei batch e pesi finali restano deterministici a parità di ambiente.

La procedura implementa unlearning approssimato: modifica localmente un modello preaddestrato senza ricostruire il modello che si otterrebbe con un retraining completo. Le metriche locali sono proxy utili, ma la valutazione su dati nascosti rimane necessaria per misurare la generalizzazione effettiva.
