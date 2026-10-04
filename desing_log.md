# Diario delle decisioni di design

Questo file registra non solo le decisioni tecniche, ma anche le intuizioni che
le hanno motivate. Un'idea può essere utile per progettare un esperimento anche
quando non rappresenta esattamente il funzionamento teorico del modello.

## 2026-10-04 — Diagnostica strutturale degli errori

Prima di introdurre una modifica architetturale o una nuova forma di
supervisione, è stato aggiunto `tools/analyze_parentheses_errors.py`. Lo script
riutilizza l'output dettagliato di `predict` e misura gli errori separandoli per
lunghezza, profondità massima, classe reale/predetta e posizione della prima
violazione. In questo modo possiamo distinguere un problema di capacità del
modello da una distribuzione poco rappresentata nel dataset.

Sul modello addestrato con il dataset mirato a `k=2`, il benchmark dedicato agli
errori multipli ha dato:

```text
accuratezza complessiva: 3631/4000 = 90,78%
veri positivi:           1934
veri negativi:           1697
falsi positivi:           303
falsi negativi:            66
```

La scomposizione delle sequenze negative mostra che il problema non è uniforme:

```text
prima violazione early:   376/388 = 96,91%
prima violazione middle:  543/757 = 71,73%
prima violazione late:     77/154 = 50,00%
sbilanciamento solo alla fine: 701/701 = 100%
```

Quindi il modello gestisce bene una violazione evidente all'inizio e il caso in
cui l'errore si manifesta soltanto nel bilancio finale, ma fatica a conservare
la memoria della validità durante la parte centrale o finale di sequenze con
più modifiche. Questo risultato giustifica una successiva analisi più mirata,
ma non prova ancora che serva una nuova architettura: prima possiamo controllare
gli esempi sbagliati salvati dal tool e verificare se esiste un pattern concreto.

Il numero esatto di mutazioni `k` non è ricostruibile dai file di dataset
attuali, perché contengono soltanto `sequenza label`. Perciò questa diagnostica
usa proprietà osservabili della sequenza; un futuro generatore potrà affiancare
un file di metadati con `k`, posizione delle mutazioni e sequenza positiva di
origine.

## 2026-10-04 — Ripristino della configurazione base come modello corrente

Il dataset mirato agli errori con `k=2` era utile per l'analisi, ma non era il
modello migliore complessivo: il suo test standard era `3933/4000`. Per il
checkpoint da conservare nel repository è stata quindi ripristinata la
configurazione base, generata deterministicamente da
`tools/generate_parentheses_dataset.py`:

- `parentheses_training_set.txt`: 20.000 esempi;
- `parentheses_validation_set.txt`: 4.000 esempi;
- `parentheses_test_set.txt`: 4.000 esempi.

Il nuovo training da zero ha raggiunto la validation loss minima all'epoca 100:

```text
training loss:   3,06739 × 10⁻⁶
validation loss: 2,84231 × 10⁻⁶
test standard:   4000/4000
```

Questa è ora la configurazione canonica. Le varianti multi-errori restano
documentate come esperimenti storici, ma non fanno parte del flusso corrente.

## 2026-10-04 — Aumento delle sequenze profonde

La distribuzione del training set `parentheses_multierror_curriculum_training_set.txt`
conteneva solo il 9,12% di positivi profondi, mentre il benchmark `deep` è
composto interamente da strutture profonde. È stato quindi aggiunto
`tools/augment_parentheses_deep_dataset.py`, che crea una variante del training
set con positivi profondi fino al 50% dei positivi e aggiunge un negativo
corrispondente per ogni nuovo positivo.

La stessa operazione viene applicata alla validation, evitando duplicati già
presenti nel training aumentato. Il test originale e il benchmark restano
inalterati per mantenere una valutazione indipendente.

La fase successiva conserva questa variante da 36.352 esempi, aggiunge esempi
flat fino a portare la quota di positivi profondi a circa un terzo e rigenera i
negativi con una distribuzione uniforme del numero di modifiche per ogni
lunghezza, nei limiti degli esempi disponibili per ciascuna lunghezza. Il
relativo strumento è `tools/rebalance_parentheses_dataset.py`.

La variante successiva mantiene gli stessi positivi, ma rigenera i negativi
stratificando la posizione della prima violazione: inizio, parte centrale,
fine, oppure squilibrio che emerge soltanto alla fine. Le categorie impossibili
per una certa lunghezza vengono escluse automaticamente. Lo strumento è
`tools/rebalance_parentheses_violation_dataset.py`.

L'esperimento successivo combina esplicitamente il numero di modifiche `k` con
la posizione della prima violazione. La distribuzione viene costruita per ogni
lunghezza, con copertura prioritaria del caso `k=2`, che è quello usato dal
benchmark degli errori multipli. Lo strumento è
`tools/rebalance_parentheses_matrix_dataset.py`.

Poiché l'esperimento a 100.000 esempi non ha migliorato le prestazioni, è stata
creata una variante più mirata: il dataset stratificato precedente viene
mantenuto e ampliato con un blocco di negativi ottenuti da esattamente due
modifiche. Le quattro posizioni della prima violazione ricevono la stessa
quantità di esempi nel blocco aggiunto. Lo strumento è
`tools/augment_parentheses_exact_two.py`.

Per verificare se le celle diventano più apprendibili aumentando i dati, la
stessa distribuzione viene inoltre scalata a 100.000 esempi di training e
20.000 di validation, mantenendo circa un terzo di positivi profondi.

## 2026-10-03 — Prima fase di curriculum learning

### Decisione

È stata creata una nuova fase di dataset per le parentesi bilanciate, con
sequenze da 1 a 32 coppie e lunghezza massima di 64 caratteri:

- `datasets/parentheses_curriculum_training_set.txt`: 20.000 esempi;
- `datasets/parentheses_curriculum_validation_set.txt`: 4.000 esempi;
- `datasets/parentheses_curriculum_test_set.txt`: 4.000 esempi.

I dataset mantengono anche le sequenze corte, invece di contenere soltanto
quelle lunghe, per ridurre il rischio che il modello perda la capacità già
acquisita.

### Resume dedicato alla nuova fase

È stata aggiunta l'opzione `--curriculum-resume`. Essa carica i pesi di
`models/transformer_model.txt`, cioè del modello migliore della fase
precedente, ma non riutilizza la validation loss, il contatore di patience o i
buffer Momentum di quella fase. Il conteggio globale delle epoche viene letto
dal checkpoint più recente soltanto per rendere il log leggibile. La modalità
`--resume` normale resta invariata per le interruzioni all'interno della stessa
fase.

Per misurare la generalizzazione oltre la fase curriculum è stato previsto un
nuovo test OOD con sequenze tra 33 e 64 coppie, quindi oltre il massimo di 32
coppie visto durante il training curriculum.

### Risultati della curva OOD

Il modello ha ottenuto:

```text
66–128 caratteri:   3203/4000 = 80,1%
130–256 caratteri:  2218/4000 = 55,45%
258–512 caratteri:  2000/4000 = 50%
```

Il risultato mostra che la generalizzazione non rimane costante: oltre la
lunghezza vista durante il curriculum il modello degrada rapidamente, fino a
raggiungere il comportamento casuale sulla fascia più lunga.

## 2026-10-03 — Embedding di dimensione 3

### Decisione

Ogni token viene rappresentato da un embedding di **3 dimensioni**. Nel
classificatore di caratteri attuale questo significa:

```text
vocabolario ASCII:       128 token
tabella embedding:       128 × 3
model dimension:          3
tipo numerico predefinito: float32
```

La dimensione del modello è uguale alla dimensione dell'embedding perché
l'embedding costituisce direttamente l'input dell'encoder, senza una proiezione
iniziale aggiuntiva. La Feed-Forward Network rimane invece più larga
(`feedForwardSize = 20`), perché la sua dimensione interna è indipendente dalla
dimensione dell'embedding.

### Intuizione che guida la scelta

L'idea iniziale è immaginare le tre coordinate come tre ruoli possibili:

1. una dimensione per identificare il token;
2. una dimensione per esprimere la posizione del token;
3. una dimensione per esprimere la relazione del token con un altro token.

Questa interpretazione rende l'esperimento concreto e facile da visualizzare.

### Nota teorica

Questa assegnazione non è però un vincolo imposto all'architettura e non è
garantito che le coordinate assumano davvero questi significati. Le dimensioni
degli embedding sono coordinate latenti: il training può usare ogni coordinata
per più caratteristiche contemporaneamente e distribuire una stessa
caratteristica su più coordinate.

In particolare, la posizione non viene normalmente memorizzata in una
dimensione riservata dell'embedding. Nel progetto il positional encoding viene
sommato al vettore del token, modificando tutte le coordinate. Anche la
self-attention può trasformare tutte le coordinate per incorporare il contesto.

Quindi l'interpretazione a tre ruoli è una **metafora progettuale**, non una
descrizione letterale di ciò che il modello impara.

### Perché tre dimensioni

- È abbastanza piccolo da rendere visibile la struttura dei vettori.
- Riduce il numero di parametri e il costo del training rispetto alla precedente
  dimensione 10.
- Permette di verificare se il problema è risolvibile con una rappresentazione
  molto compatta.
- È coerente con l'idea di partire da un esperimento controllato e aumentare la
  capacità soltanto se i risultati lo richiedono.

Il compromesso è una capacità rappresentativa più limitata. Se la validation
loss rimanesse alta, le alternative da confrontare sarebbero dimensioni come
`4`, `8` o `16`, mantenendo invariati dataset e procedura di training.

### Precisione numerica

Ogni coordinata dell'embedding è, nella compilazione predefinita, un numero
IEEE 754 a 32 bit (`float`). Il progetto conserva comunque una modalità
`double` a 64 bit per i test numerici e i gradient check; questa modalità non
modifica la scelta concettuale delle tre dimensioni.

### Compatibilità dei checkpoint

I checkpoint precedenti usavano embedding di dimensione 10. Un modello con
embedding di dimensione 3 non può riutilizzare direttamente quei pesi, perché
anche le matrici dell'encoder e del classificatore hanno forme diverse.

Per rendere esplicito il cambio di architettura, i nuovi checkpoint usano il
formato `V5`. I vecchi formati restano riconosciuti dal loader quando le loro
dimensioni sono compatibili, ma i checkpoint con dimensione 10 non possono
essere usati per un `--resume` del nuovo modello a 3 dimensioni.

## Decisioni da verificare sperimentalmente

- [ ] Confrontare `d_model = 3` con `4`, `8` e `16`.
- [ ] Verificare se la riduzione della dimensione peggiora la validation loss.
- [ ] Valutare la stabilità del risultato con più inizializzazioni casuali.
- [ ] Osservare le rappresentazioni solo come analisi esplorativa, senza
      attribuire automaticamente un significato umano alle singole coordinate.

## 2026-10-03 — Esperimento con embedding di dimensione 8

La dimensione dell'embedding viene aumentata da 3 a 8, lasciando invariati
dataset, blocchi Transformer, dimensione della Feed-Forward Network, learning
rate, Momentum e procedura di training.

L'obiettivo è misurare se il modello a 3 dimensioni fosse semplicemente troppo
stretto per rappresentare la regola delle parentesi bilanciate. Questo è un
esperimento controllato: se il risultato cambia, la differenza può essere
attribuita principalmente alla capacità della rappresentazione.

I checkpoint della nuova architettura usano il formato `V6`. I checkpoint V5
precedenti hanno embedding di dimensione 3 e non possono essere usati con
`--resume`.

## 2026-10-03 — Secondo blocco Transformer

Il modello ora contiene due blocchi encoder consecutivi. Tutti gli altri
elementi dell'esperimento restano invariati: embedding di dimensione 8, mean
pooling, dataset, Feed-Forward Network, learning rate e Momentum.

La motivazione è verificare se un solo blocco fosse insufficiente per comporre
le informazioni necessarie a riconoscere la struttura gerarchica delle
parentesi. L'ipotesi didattica è che il primo blocco possa costruire
rappresentazioni intermedie e il secondo combinarle in una decisione globale.

Il mean pooling non è stato ancora modificato: se due blocchi non fossero
sufficienti, il pooling sarà la prossima variabile da esaminare. I checkpoint
di questa architettura usano il formato `V7` e non sono compatibili con quelli
V6 a blocco singolo.

## 2026-10-03 — Token speciale `[CLS]`

Il pooling medio viene sostituito da un token speciale `[CLS]`. Il token viene
aggiunto all'inizio di ogni sequenza, attraversa entrambi i blocchi Transformer
e il classificatore usa soltanto la sua rappresentazione finale.

La motivazione è evitare che un'informazione localizzata, come una violazione
della regola delle parentesi, venga diluita dalla media di tutte le posizioni.
`[CLS]` fornisce al modello una posizione dedicata nella quale imparare a
raccogliere le informazioni rilevanti per la classificazione.

Il token `[CLS]` ha un embedding apprendibile e un buffer Momentum propri. Il
mean pooling resta documentato come baseline, ma non viene più usato dal
percorso principale del programma.

### Motivazione mantenuta

Anche se gli esperimenti disponibili non dimostrano che `[CLS]` sia sempre
superiore al mean pooling, il token viene mantenuto per una ragione concettuale:
una singola parentesi fuori posto può invalidare l'intera sequenza. Un token
dedicato può quindi raccogliere una decisione globale sulla validità della
sequenza, invece di affidare il risultato alla media delle rappresentazioni.

I checkpoint della nuova architettura usano il formato `V8`; non sono
compatibili con i checkpoint V7 privi del token `[CLS]`.

## 2026-10-03 — Esperimento con embedding di dimensione 16

La dimensione dell'embedding e del modello viene aumentata da 8 a 16,
lasciando invariati i due blocchi Transformer, la Feed-Forward Network, il
token `[CLS]`, il dataset e la procedura di training.

L'obiettivo è verificare se il modello precedente fosse semplicemente troppo
stretto per apprendere la proprietà globale delle parentesi bilanciate. Il
numero di dimensioni raddoppia, ma non viene modificato nessun altro elemento
dell'esperimento.

I checkpoint di questa configurazione usano il formato `V9`; non sono
compatibili con i checkpoint V8 a embedding di dimensione 8.

### Risultato osservato

Con il training sul dataset delle parentesi bilanciate, l'epoca migliore è
stata la 7. La validation loss è scesa a circa `0,620` e il modello migliore
ha raggiunto circa il `63,5%` sul test, rispetto a circa il `50%` della
configurazione precedente con embedding di dimensione 8.

Il training è proseguito fino all'epoca 17, ma le epoche successive non hanno
migliorato la validation loss; il checkpoint migliore resta quindi quello
dell'epoca 7.

## 2026-10-03 — Feed-Forward Network di dimensione 64

La dimensione interna della Feed-Forward Network viene aumentata da 20 a 64,
lasciando `d_model = 16`, i due blocchi Transformer, il token `[CLS]`, il
dataset e la procedura di training invariati.

La scelta porta la dimensione interna a `4 × d_model`, un rapporto comune nei
Transformer, e verifica se la rete feed-forward fosse il collo di bottiglia
della configurazione precedente.

I checkpoint di questa configurazione usano il formato `V10`; non sono
compatibili con i checkpoint V9.

### Risultato osservato

La migliore validation loss è stata `0,678134`, ottenuta all'epoca 2. Il
risultato è peggiore della configurazione precedente con `feedForwardSize = 20`,
che aveva raggiunto `0,620309` alla settima epoca.

L'aumento della Feed-Forward Network da 20 a 64 non ha quindi migliorato
questo esperimento; la configurazione precedente viene mantenuta come
riferimento migliore.

## 2026-10-03 — Terzo blocco Transformer

La configurazione torna alla migliore precedente (`d_model = 16` e
`feedForwardSize = 20`) e viene aggiunto un terzo blocco encoder. Il token
`[CLS]`, il dataset, il learning rate, il Momentum e la procedura di training
restano invariati.

L'obiettivo è verificare se la profondità, più che la larghezza della rete
feed-forward, aiuti il modello a comporre la struttura gerarchica delle
parentesi bilanciate.

I checkpoint di questa configurazione usano il formato `V11`; non sono
compatibili con i checkpoint V10.

### Risultato osservato

La migliore validation loss è stata `0,692112` all'epoca 4, cioè praticamente
il baseline casuale `ln(2) ≈ 0,693147`. L'aggiunta del terzo blocco non ha quindi
migliorato il riferimento a due blocchi, che resta a `0,620309`.

La profondità maggiore viene considerata non utile per questa configurazione.

## 2026-10-03 — Multi-head attention con due head

La configurazione torna a due blocchi encoder e introduce due head di
attenzione, mantenendo `d_model = 16`, `feedForwardSize = 20`, `[CLS]`, dataset
e procedura di training invariati.

Ogni head lavora su 8 dimensioni. Le uscite delle due head vengono concatenate
e passate attraverso la proiezione `W_O`, ottenendo nuovamente un vettore di 16
dimensioni. Questo è il primo esperimento del progetto con multi-head attention.

I checkpoint di questa configurazione usano il formato `V12`; non sono
compatibili con i checkpoint V11.

### Risultato osservato

La migliore validation loss è stata `0,682376` all'epoca 2. Il risultato è
peggiore del riferimento con una sola head, che aveva raggiunto `0,620309`.

In questo esperimento la multi-head attention con due head non ha quindi
portato benefici misurabili. La configurazione con una sola head resta il
riferimento empirico migliore, mentre la multi-head viene mantenuta come
variante architetturale documentata.

## 2026-10-03 — Ripristino della singola head

Poiché la multi-head attention con due head ha prodotto `0,682376`, peggiore
del riferimento `0,620309`, la configurazione principale torna a una sola head.
Restano invariati `d_model = 16`, i due blocchi, `feedForwardSize = 20` e
`[CLS]`. I checkpoint di questa configurazione usano il formato `V13`.

## 2026-10-03 — Sweep del learning rate

Sulla configurazione a una head sono stati confrontati quattro learning rate,
lasciando invariati dataset, inizializzazione, architettura e Momentum:

```text
learning rate   migliore validation loss   accuratezza test
0,001           0,00849398                 100%
0,003           0,0000128397               100%
0,01            0,620309                  63,5%
0,03            0,691121                  51,5%
```

Il learning rate è risultato determinante. Il valore `0,003` è stato scelto
come nuovo default perché ha prodotto la validation loss migliore tra i valori
provati. Il checkpoint migliore viene comunque selezionato dalla validation
loss, non dall'ultima epoca.

### Risultato della run completa

Con 100 epoche e learning rate `0,003`, la run ha raggiunto una training loss
di `3,06739 × 10⁻⁶` e una validation loss di `2,84231 × 10⁻⁶`. Il checkpoint
migliore ha ottenuto `4000/4000` sul test set.

## 2026-10-03 — Dataset per le parentesi bilanciate

### Decisione

Per il primo esperimento vengono creati tre dataset dedicati, senza sovrascrivere
i dataset italiani del classificatore precedente:

```text
datasets/parentheses_training_set.txt    20.000 esempi
datasets/parentheses_validation_set.txt   4.000 esempi
datasets/parentheses_test_set.txt         4.000 esempi
```

Ogni file contiene metà sequenze valide e metà non valide. Le sequenze hanno
lunghezza variabile e al massimo 16 coppie, cioè 32 caratteri.

### Motivazione della quantità

Il problema ha un alfabeto molto piccolo e una regola precisa, quindi non
richiede centinaia di migliaia di esempi come il dataset di parole italiane.
20.000 esempi di training permettono di osservare il comportamento del modello
su molte strutture diverse; 4.000 esempi per validation e test sono sufficienti
per ottenere una misura abbastanza stabile in questo primo esperimento.

Il rapporto 50/50 evita che l'accuracy sia falsata da una classe più frequente.

## 2026-10-03 — Test OOD per le parentesi bilanciate

Viene aggiunto `datasets/parentheses_ood_test_set.txt`, un test **Out-Of-
Distribution**. Le sequenze contengono da 17 a 32 coppie, mentre il training
usa al massimo 16 coppie. Il file include strutture profondamente annidate,
strutture piatte e strutture miste, con 2.000 esempi validi e 2.000 invalidi.

Il modello migliore della configurazione a una head raggiunge `3185/4000`, cioè
circa `79,6%`, sul test OOD. Il risultato è inferiore al `100%` ottenuto sul
test standard e mostra che il modello ha imparato la regola sul dominio visto,
ma generalizza meno bene a sequenze più lunghe.

### Costruzione degli esempi

- gli esempi positivi sono sequenze di parentesi bilanciate generate casualmente;
- gli esempi negativi derivano da una sequenza positiva cambiando una sola
  parentesi;
- i negativi vengono verificati per assicurarsi che siano realmente invalidi;
- non vengono riutilizzate stringhe identiche tra i tre split.

La modifica di una sola parentesi produce negativi più istruttivi delle stringhe
casuali: il modello deve imparare la regola di bilanciamento, non soltanto
riconoscere sequenze molto diverse dai positivi.

Questa prima divisione usa intervalli di lunghezza simili nei tre split. In un
esperimento successivo sarà utile creare anche un test fuori distribuzione, con
sequenze più lunghe di quelle viste durante il training, per misurare la
generalizzazione algoritmica.

## 2026-10-03 — Relative position bias

### Decisione

Ogni blocco encoder ora usa una tabella apprendibile di bias scalari per la
distanza relativa tra posizione interrogante e posizione osservata. Il bias
viene aggiunto allo score Q-K prima della softmax:

```text
score(i, j) = Q_i · K_j / sqrt(d_model) + b(j - i)
```

Il raggio è limitato a 64 posizioni: distanze superiori vengono raggruppate
nel bucket più lontano positivo o negativo. Il positional encoding sinusoidale
assoluto resta presente; il relative bias è quindi un'informazione aggiuntiva,
non una sostituzione.

### Motivazione

La stessa relazione, per esempio "il token osservato è cinque posizioni dopo
quello interrogante", può essere riconosciuta in punti diversi della sequenza.
Questo potrebbe aiutare la generalizzazione a lunghezze nuove. Non ci si
aspetta però che il bias risolva da solo il conteggio illimitato delle
parentesi: non contiene una memoria esplicita del bilanciamento.

L'introduzione del nuovo parametro rende necessario il formato checkpoint
`V14`. I checkpoint precedenti vengono caricati con relative bias inizializzati
a zero e possono quindi essere usati come punto di partenza per il
riaddestramento.

### Risultato dell'esperimento

Il modello con relative position bias è stato addestrato da zero sul dataset
con sequenze fino a 32 caratteri. Il test standard è rimasto perfetto
(`4000/4000`), ma la generalizzazione OOD è risultata:

```text
34–64 caratteri:    2999/4000 = 74,98%
66–128 caratteri:   1977/4000 = 49,43%
130–256 caratteri:  1972/4000 = 49,30%
258–512 caratteri:  2000/4000 = 50%
```

Il confronto diretto con la baseline è possibile soltanto sulla prima fascia:
il vecchio modello senza relative position bias, addestrato anch'esso fino a
32 caratteri, aveva ottenuto `3185/4000 = 79,6%`. Il nuovo modello ha quindi
ottenuto un risultato inferiore, `2999/4000 = 74,98%`.

I risultati sulle fasce più lunghe non sono invece un confronto perfettamente
controllato: la baseline usata per quei valori era stata addestrata con il
curriculum fino a 64 caratteri, mentre questo modello è stato addestrato solo
fino a 32. Per isolare l'effetto del relative position bias occorre addestrare
un secondo modello con bias relativo sullo stesso dataset curriculum e usare
la stessa inizializzazione e procedura. Per ora il nuovo esperimento non mostra
un vantaggio, ma non permette ancora di attribuire tutto il peggioramento al
bias relativo.

## 2026-10-04 — Benchmark eterogeneo entro 32 caratteri

È stata creata una suite di test con sette categorie, ciascuna composta da
4.000 esempi bilanciati, più un file aggregato da 28.000 esempi. Le categorie
separano la distribuzione IID, la forma delle strutture e il tipo di errore:

```text
IID                         4.000 esempi
annidamento profondo        4.000 esempi
strutture piatte            4.000 esempi
strutture miste             4.000 esempi
chiusura prematura          4.000 esempi
apertura non chiusa         4.000 esempi
più errori                  4.000 esempi
aggregato                  28.000 esempi
```

Tutti i sotto-test restano entro 32 caratteri. In questo modo l'esperimento
misura la sensibilità alla struttura e al tipo di errore senza introdurre
contemporaneamente una nuova lunghezza. L'accuratezza aggregata non sostituisce
le misure per categoria, perché una media può nascondere un fallimento
specifico.

## 2026-10-04 — Dataset con numero variabile di errori

Il benchmark ha mostrato che il modello sbaglia soprattutto quando una
sequenza contiene più errori, mentre il training originale produce negativi
modificando una sola parentesi. Sono stati quindi creati tre nuovi split:

```text
parentheses_multierror_training_set.txt    20.000 esempi
parentheses_multierror_validation_set.txt   4.000 esempi
parentheses_multierror_test_set.txt         4.000 esempi
```

Per ogni negativo vengono modificate da 1 a `max(1, floor(L/4))` posizioni,
dove `L` è la lunghezza della sequenza positiva. Il candidato viene scartato se
rimane bilanciato. Con il limite attuale di 32 caratteri, il numero massimo di
modifiche è 8. Il valore indica il numero di caratteri mutati, non
necessariamente il numero minimo di violazioni logiche della sequenza.

## 2026-10-04 — Rimozione del Relative Position Bias dal percorso principale

Il Relative Position Bias resta documentato come esperimento, ma viene rimosso
dall'architettura attiva perché non ha mostrato un miglioramento e ha reso
instabile la seconda fase di curriculum. Il percorso principale torna quindi
alla baseline con positional encoding sinusoidale assoluto e checkpoint `V13`.

Il loader continua a riconoscere i checkpoint `V14` e ne ignora i parametri di
relative bias, così i file prodotti dall'esperimento restano leggibili. I nuovi
checkpoint vengono però salvati senza quei parametri.

### Risultato della baseline

La baseline senza Relative Position Bias ha ottenuto:

```text
test standard:             4000/4000  = 100%
test OOD 34–64 caratteri:  3185/4000 = 79,6%
benchmark aggregato:      27338/28000 = 97,64%
```

Nel benchmark aggregato sono stati commessi 662 errori. Per capire se questi
errori dipendono soprattutto dalla struttura o dal tipo di errore è necessario
valutare separatamente i sette sotto-test.

### Scomposizione del benchmark dopo il curriculum

Il modello dopo il curriculum ha ottenuto:

```text
IID                         4000/4000 = 100%
annidamento profondo        4000/4000 = 100%
strutture piatte            4000/4000 = 100%
strutture miste             4000/4000 = 100%
chiusura prematura          4000/4000 = 100%
apertura non chiusa         4000/4000 = 100%
più errori                  3338/4000 = 83,45%
```

Tutti i 662 errori del benchmark aggregato provengono quindi dalle sequenze
con più errori. Il curriculum non ha modificato il risultato aggregato perché
ha migliorato o mantenuto perfette le sei categorie già corrette, lasciando
invariata la settima.

Nota: dopo il curriculum, `parentheses_ood_test_set.txt` (17–32 coppie) non è
più veramente OOD, perché la fase curriculum arriva a 32 coppie. Il test OOD
principale post-curriculum è `parentheses_ood_long_test_set.txt` (33–64
coppie).

### Generalizzazione sulla lunghezza dopo il curriculum

Le misure sulle fasce realmente fuori distribuzione sono rimaste:

```text
66–128 caratteri:   3203/4000 = 80,1%
130–256 caratteri:  2218/4000 = 55,45%
258–512 caratteri:  2000/4000 = 50%
```

Il curriculum ha quindi esteso la zona appresa fino a 64 caratteri, ma non ha
eliminato il degrado su lunghezze maggiori. Questo conferma che il curriculum
sposta la soglia di generalizzazione più di quanto non insegni una regola
indipendente dalla lunghezza.

## 2026-10-04 — Risultato del training multi-errori

Il modello addestrato direttamente sul dataset multi-errori ha ottenuto:

```text
test multi-errori:       3862/4000  = 96,55%
test standard:           3997/4000  = 99,925%
benchmark aggregato:    27427/28000 = 97,95%
```

Rispetto al modello precedente, il test multi-errori è migliorato da `93,4%`
a `96,55%` e il benchmark aggregato è migliorato da `97,64%` a `97,95%`. Il
test standard ha però perso tre esempi, mostrando un piccolo compromesso tra
la nuova distribuzione di errori e quella originale.

È stata quindi creata una seconda fase curriculum multi-errori con la stessa
regola di mutazione, ma sequenze fino a 64 caratteri. La fase può essere
avviata usando `--curriculum-resume`, ampliando la lunghezza senza abbandonare
la varietà di errori appresa nella fase corrente.

La fase si è fermata all'epoca 50 con:

```text
training loss:   0,119519
validation loss: 0,0859736
```
