# Classificatore di sequenze con un Transformer encoder

Questo progetto contiene un Transformer encoder didattico scritto interamente
in C++. Il programma classifica sequenze ASCII di parentesi in due classi:
sequenza bilanciata oppure sequenza non bilanciata.

Ogni carattere viene convertito in un embedding apprendibile di dimensione 16.
Il programma include sia il forward pass sia un training supervisionato con
backpropagation.

L'esempio è pensato per capire i passaggi fondamentali del modello, non per sostituire framework come PyTorch o TensorFlow.

## Requisiti

- un compilatore C++17, con supporto a `std::filesystem` (Apple Clang oppure GCC 9+);
- `make` per i comandi di compilazione qui sotto;
- Python 3 soltanto per gli strumenti di generazione dei dataset, test e benchmark.

Non sono necessarie librerie esterne.

## Compilazione

Dalla cartella del progetto, sul MacBook Air M1:

```sh
make m1
```

Sul Raspberry Pi **1 Model B+ V1.2**, con Raspberry Pi OS a 32 bit, compilare
direttamente sul dispositivo:

```sh
make pi1 CXX=g++
```

Gli eseguibili risultanti sono rispettivamente
`build/m1-float/transformer_encoder` e `build/pi1-float/transformer_encoder`.
Per una compilazione senza istruzioni specifiche di una CPU usare `make`:
produce `build/portable-float/transformer_encoder`.

Tutti i profili abilitano `-O3`, ottimizzazione al collegamento (`-flto`) e
calcoli in `float`. Non viene usato `-ffast-math`. Per il confronto numerico
si può compilare con `make PROFILE=m1 PRECISION=double`.

Senza Makefile è possibile compilare con:

```sh
c++ -std=c++17 -O3 -DNDEBUG main.cpp -o transformer_encoder
```

Per dettagli, risultati misurati e limiti del Pi B+, vedere
[PERFORMANCE.md](PERFORMANCE.md).

## Esecuzione

Il programma ha due modalità separate: `train` per addestrare e salvare i pesi, `predict` per caricare i pesi e classificare senza fare training.

Gli esempi seguenti usano l'eseguibile M1. Sul Raspberry Pi sostituire
`build/m1-float/` con `build/pi1-float/`. Eseguire i comandi dalla cartella
del progetto: i percorsi dei dataset e dei modelli sono relativi ad essa.

### Training

Per addestrare il modello da zero:

```sh
./build/m1-float/transformer_encoder train
```

È possibile passare uno o più file di training. Il programma concatena tutti
gli esempi nell'ordine indicato:

```sh
./build/m1-float/transformer_encoder train \
  datasets/parentheses_training_set.txt \
  --validation datasets/parentheses_validation_set.txt
```

Se non vengono indicati file, viene usato
`datasets/parentheses_training_set.txt`.
Il numero di epoche predefinito è `1000`, ma si può modificare:

```sh
./build/m1-float/transformer_encoder train \
  datasets/parentheses_training_set.txt --epochs 3
```

È possibile interrompere automaticamente il training quando la loss media
dell'epoca scende sotto una soglia:

```sh
./build/m1-float/transformer_encoder train \
  datasets/parentheses_training_set.txt \
  --epochs 100 --loss-threshold 0.01
```

Per usare una validation loss e fermare il training dopo `5` epoche senza
miglioramenti:

```sh
./build/m1-float/transformer_encoder train \
  datasets/parentheses_training_set.txt \
  --validation datasets/parentheses_validation_set.txt \
  --epochs 100 --patience 5
```

Il learning rate predefinito è `0.003`. Si può modificarlo senza ricompilare il
programma:

```sh
./build/m1-float/transformer_encoder train \
  datasets/parentheses_training_set.txt \
  --validation datasets/parentheses_validation_set.txt \
  --epochs 100 \
  --patience 5 \
  --learning-rate 0.003
```

Valori più piccoli fanno aggiornamenti più prudenti ma possono richiedere più
epoche; valori più grandi fanno passi più ampi ma possono rendere la loss
instabile. Il valore deve essere positivo. Il learning rate non modifica la
velocità di esecuzione del programma.

Il training usa anche Momentum, con coefficiente predefinito `0.9`. Il valore
si può modificare con `--momentum X`; `--momentum 0` disabilita il Momentum e
torna alla SGD semplice:

```sh
./build/m1-float/transformer_encoder train \
  datasets/parentheses_training_set.txt \
  --validation datasets/parentheses_validation_set.txt \
  --epochs 100 \
  --learning-rate 0.003 \
  --momentum 0.9
```

Il coefficiente deve appartenere all'intervallo `[0, 1)`. I buffer Momentum
vengono salvati nei nuovi checkpoint V13, così `--resume` conserva anche lo
stato dell'ottimizzatore. I checkpoint V2/V3 vengono caricati con buffer
inizializzati a zero.

L'opzione `--validation` può essere ripetuta per concatenare più file di
validation. Dopo ogni epoca il programma calcola la validation loss senza
aggiornare i pesi, salva in memoria i pesi migliori e ripristina quelli alla
fine del training.

Per uno smoke test si può limitare il numero di esempi letti da ogni file:

```sh
./build/m1-float/transformer_encoder train \
  --limit 10 \
  --validation datasets/parentheses_validation_set.txt \
  --epochs 2 --patience 1
```

Il programma stamperà il numero effettivo di esempi caricati. `--limit 10`
legge i primi 10 esempi di ciascun file, senza creare dataset temporanei. La
loss e l'accuratezza ottenute in questo modo servono solo a verificare che il
codice funzioni, non a valutare la qualità del modello.

Attenzione: anche `train --limit` salva in `models/`, come un training completo.
Per prove che non tocchino i propri checkpoint usare `make test` o il benchmark,
che lavorano automaticamente in directory temporanee.

Per continuare un training precedente dall'ultima epoca completata:

```sh
./build/m1-float/transformer_encoder train \
  datasets/parentheses_training_set.txt \
  --validation datasets/parentheses_validation_set.txt \
  --epochs 1 --patience 5 --resume
```

`--resume` carica `models/transformer_model_latest.txt`. Al termine di ogni epoca il
programma salva sempre quel checkpoint; `models/transformer_model.txt` contiene invece
il modello con la validation loss migliore. I checkpoint includono anche
metadati: epoca completata, epoca migliore, training loss e validation loss.

`--curriculum-resume` resta disponibile nel codice per eventuali future fasi
curriculum, ma il repository corrente non include più dataset curriculum.
`--resume` è l'opzione da usare per continuare il training corrente.

`train` crea automaticamente `models/` se non esiste: non è necessario
committare un modello o una cartella vuota. Su macOS/Linux ogni checkpoint
viene scritto prima in un file `.tmp` e poi sostituisce il precedente tramite
rename, per non troncare il checkpoint valido durante la scrittura.

Il programma stampa l'inizio e la fine di ogni epoca, il tempo impiegato e la
loss. Alla fine salva il modello in `models/transformer_model.txt`:

```text
Inizio Epoca #1.
Fine Epoca #1. Tempo impiegato 00:42. Training loss: ...
...
Modello migliore salvato in models/transformer_model.txt
```

### Predict

Dopo aver eseguito il training, per usare il modello senza riaddestrarlo:

```sh
./build/m1-float/transformer_encoder predict
```

La modalità `predict` carica `models/transformer_model.txt`, esegue soltanto il forward pass e stampa le predizioni:

```text
Target: 0, predizione: 0
Target: 1, predizione: 1
Accuratezza: 4/4
```

I valori esatti della loss possono cambiare se si modificano le inizializzazioni o il dataset.

Per stampare soltanto il riepilogo, evitando una riga per parola:

```sh
./build/m1-float/transformer_encoder predict --quiet
```

## Cosa succede durante una run

Le modalità sono indipendenti e usano file diversi:

1. `train` legge uno o più file indicati sulla riga di comando, concatena i
   dataset, inizializza i pesi, addestra encoder e classificatore per `1000`
   epoche predefinite (oppure per il valore passato con `--epochs`) e salva il
   modello; se viene indicata una validation, usa anche `--patience` per
   l'early stopping. Con `--resume` carica l'ultimo checkpoint invece di
   inizializzare pesi nuovi;
2. `predict` legge `models/transformer_model.txt` e
   `datasets/parentheses_test_set.txt`, crea le rappresentazioni con il
   forward pass e classifica gli esempi.

Il comando:

```sh
./build/m1-float/transformer_encoder train
```

non esegue predizioni alla fine del training. Per classificarli bisogna eseguire separatamente:

```sh
./build/m1-float/transformer_encoder predict
```

Ogni nuova esecuzione di `train` riparte da pesi iniziali nuovi, a meno che non
si specifichi `--resume`. Il training salva l'ultima epoca in
`models/transformer_model_latest.txt` e il miglior modello secondo la
validation loss in `models/transformer_model.txt`. Una nuova esecuzione di
`predict`, invece, carica `models/transformer_model.txt` e non modifica i
pesi.

Se si esegue `predict` prima di `train`, il programma mostra un errore perché `models/transformer_model.txt` non esiste ancora. Il dataset di test è separato da quello di training, quindi l'accuratezza misura il comportamento su esempi non usati per aggiornare i pesi.

I comandi disponibili sono:

```text
programma train [dataset1 dataset2 ...] [--validation file] [--epochs N]
                 [--patience N] [--learning-rate X] [--momentum X]
                 [--loss-threshold X] [--limit N]
                 [--resume | --curriculum-resume]
programma predict [dataset] [--limit N] [--quiet]
```

Il file dei pesi è testuale e contiene la tabella degli embedding ASCII,
matrici, vettori `gamma`/`beta`, bias e parametri del classificatore.

## Formato e dataset correnti

I dataset hanno una prima riga con il numero di esempi. Ogni riga successiva
contiene una label e una sequenza di parentesi:

```text
label sequenza
```

La label `1` indica una sequenza bilanciata; la label `0` una sequenza non
bilanciata. Il modello usa un carattere ASCII come token e non applica padding
né batching.

Il training corrente usa:

- `datasets/parentheses_training_set.txt`: 20.000 esempi;
- `datasets/parentheses_validation_set.txt`: 4.000 esempi.

Il test standard è `datasets/parentheses_test_set.txt`.

### Benchmark eterogeneo

Per separare la qualità del modello dalla sola distribuzione casuale del
generatore è disponibile una suite di test con sette sottoinsiemi, tutti entro
il limite di 32 caratteri del training base:

```sh
python3 tools/generate_parentheses_benchmark.py
```

Lo script crea 4.000 esempi per ciascuna categoria:

- `parentheses_benchmark_iid_test_set.txt`: distribuzione casuale di riferimento;
- `parentheses_benchmark_deep_test_set.txt`: strutture profondamente annidate;
- `parentheses_benchmark_flat_test_set.txt`: strutture piatte o poco annidate;
- `parentheses_benchmark_mixed_test_set.txt`: strutture miste;
- `parentheses_benchmark_premature_error_test_set.txt`: chiusure premature;
- `parentheses_benchmark_unfinished_error_test_set.txt`: aperture non chiuse;
- `parentheses_benchmark_multiple_errors_test_set.txt`: più errori nella stessa sequenza.

Viene inoltre creato `parentheses_benchmark_all_test_set.txt`, con 28.000
esempi complessivi. Per misurare una categoria specifica:

```sh
./build/m1-float/transformer_encoder predict \
  datasets/parentheses_benchmark_deep_test_set.txt --quiet
```

Il test aggregato misura la prestazione media, mentre i singoli file mostrano
quali strutture o tipi di errore risultano più difficili.

Le varianti intermedie usate durante gli esperimenti non sono più mantenute in
`datasets/`: il repository conserva soltanto il training set corrente e i
benchmark necessari per le valutazioni.

Le varianti multi-errori, curriculum e di riequilibrio non sono più incluse nel
flusso corrente. Le decisioni prese durante quegli esperimenti restano
documentate in `desing_log.md`.

Le varianti di riequilibrio intermedie non sono più incluse nei dataset
versionati. La diagnostica corrente usa direttamente i benchmark strutturali.

Il training corrente usa invece il dataset base, che ha raggiunto il 100% sul
test standard.

Per analizzare più precisamente gli errori del modello senza modificare il
training si può usare:

```sh
python3 tools/analyze_parentheses_errors.py \
  ./build/m1-float/transformer_encoder \
  datasets/parentheses_benchmark_multiple_errors_test_set.txt \
  --errors-output /tmp/multiple_errors_errors.tsv
```

Lo strumento esegue `predict` e raggruppa i risultati per lunghezza, profondità
massima, classe reale/predetta e posizione della prima violazione (`early`,
`middle`, `late`, oppure `end`). Con `--errors-output` salva anche le singole
predizioni sbagliate in formato TSV. I dataset attuali non conservano l'origine
della sequenza né il numero esatto di mutazioni `k`; per analizzare anche quel
dato servirà in futuro un file di metadati generato insieme al dataset.

Le varianti scalate a 100.000 esempi sono state rimosse dopo il confronto
sperimentale: non fanno parte del flusso corrente.

## Cosa fa il programma

Il programma classifica sequenze di parentesi appartenenti a due classi:

- classe `0`: sequenza non bilanciata;
- classe `1`: sequenza bilanciata.

La tabella degli embedding ha forma `128 × 16`: una riga per ogni carattere
ASCII e sedici coordinate apprendibili per carattere. Gli embedding vengono
inizializzati casualmente con Xavier e aggiornati durante il training.

Il flusso del modello è:

```text
sequenza ASCII
    -> caratteri ASCII
    -> token [CLS] + character embedding 128 x 16
    -> positional encoding
    -> self-attention nel blocco encoder 1
    -> self-attention nel blocco encoder 2
    -> residual connection
    -> layer normalization affine
    -> rete feed-forward con ReLU
    -> residual connection
    -> layer normalization affine
    -> rappresentazione del token [CLS]
    -> classificatore lineare
    -> softmax
    -> cross-entropy
    -> backpropagation
```

## Componenti addestrabili

Il training aggiorna tutti i principali parametri del modello:

- tabella degli embedding ASCII `128 x 16`;
- embedding apprendibile del token speciale `[CLS]`;
- `Wq`, `Wk`, `Wv`: proiezioni di query, key e value;
- `W1`, `W2`: pesi della rete feed-forward;
- `gammaAttention`, `betaAttention`: parametri della prima layer normalization;
- `gammaOutput`, `betaOutput`: parametri della seconda layer normalization;
- pesi e bias del classificatore finale.

I pesi delle matrici vengono inizializzati con Xavier initialization. `gamma` parte da `1`, mentre `beta` parte da `0`.

## Self-attention

L'esempio usa due teste di attenzione, ciascuna con 8 dimensioni. La formula di
una singola testa è:

$$
Attention(Q,K,V) = softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Le proiezioni sono calcolate con:

```text
Q = input * Wq
K = input * Wk
V = input * Wv
```

Le due head vengono concatenate e trasformate da una proiezione finale `W_O`.

## Layer normalization

Per ogni token viene calcolata la normalizzazione delle sue feature. In seguito si applica la trasformazione affine:

$$
y_i = \gamma_i \hat{x}_i + \beta_i
$$

Durante il training anche `gamma` e `beta` ricevono gradienti e vengono aggiornati con la discesa del gradiente.

## Training

Per ogni parola il programma esegue:

1. conversione dei caratteri nelle righe della tabella di embedding;
2. calcolo del forward pass dell'encoder;
3. selezione della rappresentazione finale del token `[CLS]`;
4. calcolo dei logits del classificatore;
5. softmax e cross-entropy;
6. calcolo dei gradienti nel backward pass;
7. aggiornamento di encoder, classificatore e embedding dei caratteri usati.

La struttura `EncoderCache` conserva i valori intermedi del forward, come `Q`, `K`, `V`, le probabilità dell'attenzione e le attivazioni della rete feed-forward. Questi valori servono per calcolare i gradienti senza ripetere il forward.

I parametri principali del training sono definiti in `main`:

```cpp
const Scalar defaultLearningRate = Scalar(0.003);
const std::size_t defaultEpochs = 1000;
```

Il valore usato può essere quello predefinito oppure quello passato con
`--learning-rate X`. Il `learningRate` regola l'ampiezza degli aggiornamenti
dei pesi, non la velocità di esecuzione: aumentarlo non garantisce una
convergenza migliore o più rapida. Il
numero di epoche si passa alla riga di comando con `--epochs N`; se l'opzione
non viene specificata, viene usato `defaultEpochs`. Con
`--loss-threshold X` il training si interrompe dopo la prima epoca la cui loss
media è inferiore a `X`. Con `--patience N`, se è presente una validation, il
training si interrompe dopo `N` epoche consecutive senza miglioramenti della
validation loss.

## File del progetto

- `main.cpp`: interfaccia a riga di comando, dataset, ciclo di training e checkpoint;
- `transformer.h`: matrici contigue, embedding ASCII, encoder, backward pass e classificatore;
- `Makefile`: compilazione ottimizzata per M1, Pi 1 B+ e CPU generica;
- `tests/`: verifica dei gradienti, riuso dei buffer, CLI, resume e checkpoint;
- `tools/benchmark.py`: benchmark ripetibile in directory temporanee;
- `tools/generate_parentheses_benchmark.py`: generazione del benchmark
  eterogeneo;
- `tools/analyze_parentheses_errors.py`: analisi degli errori per struttura,
  lunghezza, profondità e posizione della prima violazione;
- `PERFORMANCE.md`: ottimizzazioni, compatibilità e risultati misurati;
- `theory.md`: spiegazione teorica di Xavier initialization, loss, cross-entropy, pooling, cache, layer normalization, `gamma` e `beta`;
- `datasets/parentheses_training_set.txt`: dataset corrente per il training;
- `datasets/parentheses_validation_set.txt`: dataset corrente per validation
  loss ed early stopping;
- `datasets/parentheses_test_set.txt`: test standard indipendente;
- `datasets/parentheses_benchmark_*_test_set.txt`: benchmark eterogeneo per
  struttura e tipo di errore;
- per gli smoke test si usa `--limit` sui dataset principali, senza creare dataset aggiuntivi;
- `models/transformer_model.txt`: miglior modello salvato da `train` e caricato da `predict`, con metadati della validation loss;
- `models/transformer_model_latest.txt`: pesi e stato Momentum dell'ultima epoca completata, usati da `train --resume`;
- `build/`: eseguibili generati, esclusi da Git.

## Limiti dell'esempio

Questo programma è intenzionalmente minimale:

- usa una sola testa di attenzione;
- usa pesi inizializzati casualmente ma con generatori deterministici;
- usa una tabella di embedding per i 128 caratteri ASCII;
- non usa un tokenizer linguistico: ogni carattere ASCII è un token;
- non crea automaticamente una separazione tra training, validation e test:
  i file di validation devono essere indicati esplicitamente con
  `--validation`;
- non implementa dropout, maschere di attenzione o batch training;
- usa matrici contigue in `float` e buffer riutilizzabili; l'attenzione richiede
  comunque memoria e calcoli quadratici nella lunghezza della parola;
- tiene i dataset in RAM; `--limit` permette di fare prove più piccole;
- il training è pensato per essere eseguito su PC, non direttamente su Arduino.

Per usare il modello su Arduino, un possibile passo successivo sarebbe addestrare i pesi sul PC, salvarli in un formato compatibile e implementare sull'Arduino soltanto il forward pass.

### Checkpoint, ultimo modello e modello migliore

Durante un training lungo è utile salvare il modello in punti intermedi. Un
**checkpoint** è una fotografia dei pesi e dello stato necessario per
continuare il lavoro.

Il progetto mantiene due checkpoint distinti:

- `transformer_model_latest.txt`: contiene i pesi dell'ultima epoca completata
  ed è quello caricato da `--resume`;
- `transformer_model.txt`: contiene i pesi dell'epoca con la validation loss più
  bassa ed è quello usato da `predict`.

Entrambi salvano anche alcuni metadati:

- numero dell'ultima epoca completata;
- numero dell'epoca migliore;
- training loss;
- validation loss, quando esiste.

Questo permette a una nuova run di riprendere il conteggio globale delle
epoche. Per esempio, dopo due epoche una run con `--resume --epochs 1` stampa
`Inizio Epoca #3` invece di ricominciare da `#1`.

Con un ottimizzatore dotato di momentum, nei checkpoint devono essere salvati
anche i buffer di momentum. Il formato V13 del progetto li salva; i vecchi
checkpoint V2/V3/V4/V5/V6/V7 vengono caricati con buffer inizializzati a zero quando la
dimensione dell'architettura è compatibile.

### Resume dal modello migliore e `patience`

È importante distinguere due obiettivi diversi:

- **continuare il percorso del training**: si riparte dall'ultimo modello,
  anche se non è il migliore;
- **esplorare nuovamente a partire dal punto migliore**: si riparte dal modello
  con validation loss minima, eventualmente con un nuovo learning rate o un
  nuovo ottimizzatore.

Il progetto attuale usa il primo comportamento: `--resume` carica
`transformer_model_latest.txt`. Questo conserva il percorso effettivamente
seguito, ma può significare ripartire da un modello già peggiorato dopo il
punto migliore. È ciò che può accadere quando la training loss continua a
muoversi ma la validation loss ha già raggiunto il suo minimo.

La `patience` non indica quante epoche devono trascorrere dall'inizio del
training. È un contatore di epoche consecutive senza un nuovo record di
validation loss. Se si riparte dal modello migliore e si azzera il contatore,
si concedono nuovamente `patience` epoche per cercare un miglioramento. Se il
training è deterministico e non si cambia nulla, è possibile ripetere lo
stesso percorso e fermarsi di nuovo dopo lo stesso numero di epoche.

Se invece si salva e si ripristina il contatore, si rischia di fermarsi
immediatamente: il modello aveva già consumato la propria pazienza prima del
resume. Per questo un resume dal modello migliore dovrebbe essere un'operazione
esplicita di nuova esplorazione, con un contatore azzerato e idealmente almeno
uno tra learning rate, scheduler o ottimizzatore diverso. Non basta cambiare
il file da caricare mantenendo ogni altra cosa identica.

###


Nel progetto la validation è opzionale. Si può passare uno o più file con
`--validation`; questi esempi vengono valutati dopo ogni epoca senza aggiornare
i pesi. Per esempio:

```text
programma train dataset1 dataset2 --validation validation.txt --epochs N --patience 5
```

L'opzione `--validation` può essere ripetuta per concatenare più file. Il
programma salva in memoria i pesi dell'epoca con la validation loss più bassa.
Se la validation loss non migliora per `patience` epoche consecutive, il
training termina e vengono ripristinati i pesi migliori.

`test_data.txt` viene usato da `predict` dopo il training e va considerato un
vero test set, a meno che non venga passato esplicitamente a `--validation`.
Non conviene usare ripetutamente il test set per decidere quante epoche
scegliere. Il progetto offre inoltre un criterio più semplice: si può
interrompere il training quando la loss media sul training set scende sotto una
soglia configurabile:

```text
programma train dataset1 dataset2 --epochs N --loss-threshold X
```

Per esempio, con `--loss-threshold 0.01` il programma completa l'epoca
corrente e non ne avvia altre se la sua loss media è inferiore a `0.01`. Questa
regola può evitare epoche inutili, ma guarda soltanto il training set: una loss
molto bassa può essere anche un segnale di overfitting. Quando disponibile,
l'early stopping basato sulla validation loss è quindi più affidabile.

Il numero massimo di epoche resta configurabile con `--epochs N` e funziona
come limite superiore: il training si ferma quando raggiunge `N` epoche oppure,
prima, quando viene rispettata la soglia della loss.

Con il dataset didattico piccolo si possono usare molte epoche. Con le oltre
700.000 parole Morph-it! positive e negative è più ragionevole iniziare da
`1` o poche epoche, osservare la loss e poi aumentare gradualmente se il
modello non ha ancora imparato. Anche una sola epoca sul dataset completo può
richiedere molto tempo con questa implementazione, perché gli esempi vengono
processati uno alla volta e senza batch.
