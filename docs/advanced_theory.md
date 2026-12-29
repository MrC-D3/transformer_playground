# Teoria essenziale del Transformer

Questa guida descrive i concetti approfonditi nel [core Optimized](../optimized/transformer.hpp),
che elabora sequenze generiche di identificativi numerici con embedding, più
blocchi encoder e multi-head attention. La [demo numerica](../optimized/demo.cpp)
mostra forward e backward. Il [caso di studio Parentheses](../examples/parentheses/README.md)
applica questi concetti alla classificazione delle sequenze.

## 1. AI e reti neurali

**AI** è il campo generale. Il **machine learning** impara da esempi invece di
seguire soltanto regole scritte a mano; il **deep learning** usa reti neurali
con più strati. Un Transformer è una particolare architettura di rete neurale.
Un LLM è un grande modello linguistico, spesso basato su Transformer: non tutti
i sistemi AI sono Transformer e non tutti i Transformer sono LLM.

Una rete neurale trasforma numeri usando parametri appresi. In un neurone
tradizionale:

```text
uscita = attivazione(peso1*x1 + peso2*x2 + ... + bias)
```

Nel Transformer le stesse operazioni sono raggruppate in prodotti tra matrici.
Le coordinate dei vettori sono attivazioni, ma in genere non corrispondono a
concetti leggibili uno per uno: il loro significato è distribuito e appreso.

### Perché il Transformer ha questi componenti?

Il Transformer non nacque componendo ingredienti a caso. Nel 2017, il problema
concreto era la traduzione automatica: le reti ricorrenti (RNN) erano efficaci,
ma elaboravano la sequenza un passo alla volta. Questo rendeva difficile
parallelizzare il training sulle GPU. L'attenzione era già usata per collegare
parole distanti, di solito insieme a una RNN. La proposta nuova fu provare a
sostituire la ricorrenza con la **self-attention**, che mette direttamente in
relazione tutte le posizioni. L'idea era già oggetto di esperimenti: il
Transformer fu il risultato di una collaborazione e di molte prove, non di
un'unica intuizione improvvisa.

Ogni componente risponde a una necessità del disegno:

- **Q, K e V** organizzano l'attenzione in due passaggi: Query e Key calcolano
  quanto due posizioni sono compatibili; Value contiene l'informazione da
  combinare secondo quei punteggi.
- **Positional encoding**: la self-attention non impone da sola un ordine alle
  posizioni, quindi occorre fornire la posizione dei token.
- **Più head**: permettono di calcolare in parallelo più attenzioni apprese,
  invece di comprimere ogni relazione in un unico insieme di pesi.
- **Feed-forward network**: dopo aver raccolto contesto dagli altri token,
  trasforma separatamente la rappresentazione di ciascuna posizione.
- **Residual connection e LayerNorm**: tecniche già note, riprese per rendere
  più pratico addestrare molti strati.

La novità decisiva fu la combinazione: attenzione al posto della ricorrenza
per collegare le posizioni, più gli altri componenti necessari per trattare
ordine, trasformazione locale e addestramento profondo. Il titolo *Attention Is
All You Need* è una provocazione: l'attenzione sostituiva RNN e convoluzioni
come meccanismo di relazione tra posizioni, ma il Transformer include anche
FFN, residual connection, normalizzazione ed embedding. Inoltre, il training
è parallelizzabile sulle posizioni, mentre la generazione autoregressiva resta
sequenziale un token alla volta.

Fonti: [paper originale](https://arxiv.org/abs/1706.03762),
[spiegazione pubblicata da Google nel 2017](https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/)
e [ricostruzione del lavoro del gruppo con testimonianze degli autori](https://www.wired.com/story/eight-google-employees-invented-modern-ai-transformers-paper/).

## 2. Token, embedding e posizione

Un Transformer riceve una matrice: una riga per token, una colonna per ogni
coordinata della sua rappresentazione. Nel testo un token può essere una
parola, un pezzo di parola, un segno o un carattere. Nell'API del core, i token
sono ID numerici, definiti dall'applicazione.

Una tabella di embedding associa a ogni ID un vettore apprendibile. Con un
vocabolario di `V` ID e dimensione `D`, contiene `V` vettori e ha forma `V × D`.
Due occorrenze dello stesso ID condividono l'embedding iniziale. La dimensione
del vocabolario si configura quando si crea `TokenEmbedding`.

Le colonne sono coordinate comuni a tutti i token. Nei dati grezzi possono
significare, per esempio, altezza e peso; negli embedding sono di solito
coordinate latenti senza un significato umano isolato. La dimensione
dell'embedding non è il numero di bit necessario a codificare l'ID. Gli ID
numerici impongono un ordine arbitrario; gli embedding imparano una geometria
utile al compito. Anche i vettori hanno distanze, ma queste possono essere
apprese anziché imposte dalla numerazione.

Per distinguere l'ordine dei token si aggiunge informazione posizionale:

```text
input = embedding(token) + posizione
```

### Positional encoding sinusoidale

La formula canonica usa coppie di seno e coseno, una frequenza diversa per
coppia:

```text
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

Le frequenze diverse rappresentano variazioni su scale diverse. Il segnale è
deterministico e non aggiunge parametri apprendibili.

Il codice conserva una variante semplificata per compatibilità con i checkpoint:

```text
angle = pos / 10000^(dimensione / d_model)
dimensione pari    -> sin(angle)
dimensione dispari -> cos(angle + π/2) = -sin(angle)
```

Ogni dimensione calcola la propria frequenza; non forma le coppie seno/coseno
della formula canonica. Per passare alla formula standard occorre riaddestrare.

## 3. Self-attention e Q, K, V

La self-attention permette a ciascun token di raccogliere informazione dagli
altri. Dalla matrice corrente `X` si calcolano tre proiezioni con pesi appresi:

```text
Q = X W_Q     query: che informazione cerco?
K = X W_K     key: che informazione segnalo?
V = X W_V     value: che contenuto offro se selezionato?
```

Query, key e value non sono proprietà scritte a mano né intrinseche al
carattere: sono viste numeriche apprese della sua rappresentazione corrente.
Il value porta il contenuto; lo score Q-K determina quanto ne viene raccolto.

Per la query del token `i` e la key del token `j`:

```text
score(i,j) = Q_i · K_j / sqrt(d_k)
attenzione = softmax(score)
output_i = somma_j attenzione(i,j) * V_j
```

La softmax esponenzia i punteggi e li normalizza affinché siano positivi e
sommino a 1. Per esempio `[2,1,0]` diventa circa `[0.665,0.245,0.090]`.
Il punteggio maggiore riceve più peso, ma gli altri possono contribuire.
Sottrarre il massimo prima dell'esponenziale evita overflow senza cambiare il
risultato.

## 4. Una head e multi-head attention

Una **head** è l'insieme completo di proiezioni Q, K e V e dell'attenzione che
ne deriva. Ogni head elabora tutti i token; non corrisponde a una posizione.
Head diverse usano proiezioni diverse e possono imparare relazioni differenti,
senza che il programma assegni loro in anticipo un ruolo specifico.

Una proiezione è una trasformazione lineare appresa, simile a una vista di un
oggetto: lo stesso input viene rappresentato da un certo punto di vista.
In multi-head attention, le viste vengono concatenate e ricombinate:

```text
output = Concat(head_1, ..., head_h) W_O
```

Nel checkpoint del caso di studio Parentheses `d_model=16`. Con due head, ciascuna lavora su 8 dimensioni e la
concatenazione torna a 16; con una head, essa usa 16 dimensioni. In generale
`d_model = head_count × head_dimension` è una scelta comune, non una legge
matematica. Qui mantiene semplice la concatenazione e compatibile il risultato
con le residual connection.

**GQA** condivide K/V tra gruppi di query head; **MQA** condivide una sola
coppia K/V fra tutte. Riducono memoria e calcoli, soprattutto nella generazione.

## 5. Blocchi Transformer

Un blocco encoder tipico combina attenzione, residual connection, LayerNorm e
rete feed-forward:

```text
x -> self-attention -> somma con x -> LayerNorm
  -> feed-forward   -> somma con input -> LayerNorm
```

La residual connection somma una trasformazione al suo input. Aiuta a
conservare l'informazione e a propagare i gradienti; le due forme devono
coincidere.

LayerNorm normalizza le feature di ogni token dopo le trasformazioni, non
l'embedding memorizzato nella tabella. La forma completa è:

```text
x_hat = (x - media) / sqrt(varianza + epsilon)
y     = gamma * x_hat + beta
```

`gamma` e `beta` sono parametri apprendibili per feature: regolano scala e
spostamento dopo la normalizzazione.

La **Feed-Forward Network (FFN)** agisce separatamente su ogni token:

```text
FFN(x) = Linear_2(ReLU(Linear_1(x)))
```

La prima trasformazione espande lo spazio, ReLU introduce non linearità,
la seconda riporta la dimensione a `d_model`. Le unità intermedie sono
combinazioni apprese; non si può dire che ReLU sappia autonomamente cosa sia
irrilevante. L'attenzione mescola informazione fra token, la FFN la rielabora
localmente.

I modelli impilano più blocchi con pesi distinti. Il core Optimized mette a disposizione uno stack di due blocchi con dimensioni
e numero di head configurabili. Il checkpoint del caso di studio Parentheses
usa `d_model=16`, FFN interna da 20 e due head da 8.

## 6. Encoder, decoder e modelli noti

Il Transformer originale univa encoder e decoder; oggi esistono varianti:

- **encoder-only**: rappresentazioni bidirezionali e comprensione;
- **decoder-only**: generazione autoregressiva con maschera causale;
- **encoder-decoder**: trasforma una sequenza in un'altra.

Un decoder-only può ricevere un prompt: aggiunge token uno alla volta e, a ogni
passo, prevede il successivo senza guardare il futuro.

**BERT** è encoder-only. Nel pretraining maschera parole e le ricostruisce dal
contesto; per il sentiment può usare una classification head su `[CLS]`.
**T5** è encoder-decoder e formula compiti diversi come testo in ingresso e
testo in uscita; nel pretraining ricostruisce intervalli mascherati.

## 7. Pooling e classificazione

L'encoder restituisce un vettore per token. Per classificare l'intera sequenza
serve un solo vettore.

- **Mean pooling**: media i vettori di tutti i token. È semplice, ma può diluire
  un segnale concentrato in poche posizioni.
- **`[CLS]`**: token apprendibile aggiunto all'inizio. L'attenzione raccoglie in
  esso informazioni utili alla classificazione; richiede che il training impari
  a usarlo.

Il modulo di classificazione avanzato supporta entrambe le forme di pooling.
Il core dispone di un prefisso apprendibile, che il caso di studio usa come
`[CLS]`. L'interfaccia `forwardWithPrefixToken` inserisce tale rappresentazione
prima della sequenza; per preservare la compatibilità, i checkpoint mantengono
i nomi storici delle sezioni `CLASSIFICATION_TOKEN` e
`MOMENTUM_CLASSIFICATION_TOKEN`.

Un classificatore lineare produce un **logit** per classe. I logits sono
punteggi non normalizzati; `argmax` sceglie la classe.
Softmax li trasforma in probabilità, utile per la cross-entropy e
l'interpretazione, ma non necessaria per trovare il massimo.

## 8. Training: loss, gradiente e ottimizzatori

Il forward pass calcola `input -> encoder -> pooling -> logits`. La **loss**
misura la discrepanza con la label. Per la cross-entropy, se `p_y` è la
probabilità assegnata alla classe corretta, `loss = -log(p_y)`: penalizza
fortemente una previsione sbagliata e sicura. La loss non è l'accuratezza.

La **backpropagation** applica la regola della catena per calcolare come ogni
peso ha contribuito alla loss. Il gradiente indica la direzione di aumento più
rapido; il training aggiorna i pesi nel verso opposto:

```text
w_nuovo = w_vecchio - learning_rate * gradiente
```

Il learning rate controlla la dimensione del passo: troppo alto può rendere
instabile il training, troppo basso rallentarlo.

### SGD e Momentum

SGD (*stochastic gradient descent*) aggiorna i pesi usando il gradiente del
singolo esempio. Momentum smussa i gradienti mantenendo una media mobile:

```text
v_t = beta*v_(t-1) + (1-beta)*g_t
w_t = w_(t-1) - learning_rate*v_t
```

Se i gradienti concordano, il movimento si accumula; se oscillano, si smorzano.
Momentum richiede un buffer per peso, da salvare nel checkpoint. Nel progetto
il default è `beta=0.9`; con `--momentum 0` si usa SGD semplice.

### Adam, AdamW e altre varianti

**Adam** mantiene una media dei gradienti (`m`) e una dei gradienti al quadrato
(`v`), adattando il passo per ciascun peso. Richiede due buffer per peso e
correzioni di bias; è spesso robusto ma va comunque regolato.

**AdamW** separa il weight decay dall'aggiornamento adattivo, evitando di
confonderlo con una penalità L2. È un riferimento comune nell'addestramento di
Transformer. **Adafactor** riduce memoria, **Lion** usa una direzione basata sul
segno, **Sophia** usa informazione approssimata sulla curvatura. Nessun
ottimizzatore è migliore in ogni compito; il confronto dipende da dati e tuning.

### Inizializzazione Xavier

I pesi iniziali casuali evitano che le unità imparino tutte la stessa cosa.
Xavier/Glorot sceglie una scala in base a `fan_in` e `fan_out`, per mantenere
attivazioni e gradienti in un intervallo utile. Per la distribuzione uniforme:

```text
W ~ U(-sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out)))
```

Per reti con ReLU è comune anche l'inizializzazione He. L'inizializzazione
stabilisce il punto di partenza, non sostituisce l'apprendimento.

## 9. Epoche, validation e generalizzazione

Un'**epoca** è un passaggio completo sul training set. Non esiste un numero
universale di epoche: il modello può non aver ancora imparato oppure iniziare a
memorizzare i dati. Separare i dati in:

- training: aggiorna i pesi;
- validation: sceglie checkpoint e iperparametri;
- test: valuta il modello selezionato una volta concluso il lavoro.

L'early stopping salva il checkpoint con validation loss minore e si ferma
dopo un numero (`patience`) di epoche senza miglioramenti. Il test non va usato
per scegliere il modello. OOD (*Out Of Distribution*) indica dati con una
distribuzione diversa dal training, per esempio strutture o lunghezze diverse.

Uno **sweep** prova valori di un iperparametro mantenendo fisse le altre
condizioni; si sceglie con validation, poi si valuta sul test. Per conclusioni
robuste servono più seed e confronti a budget simile.

Il **curriculum learning** presenta prima esempi semplici e poi difficili.
Una nuova fase può ripartire dai pesi migliori precedenti azzerando storico
validation e Momentum. Cambiando distribuzione, le loss di fasi diverse non
sono direttamente confrontabili.

### Generalizzare la lunghezza e memoria ricorrente

La generalizzazione a lunghezze superiori a quelle viste nel training va
verificata sperimentalmente. Aumentare la lunghezza di training può spostare il
limite senza insegnare una regola valida per ogni lunghezza. Il
[caso di studio Parentheses](../examples/parentheses/docs/desing_log.md) illustra
il problema su sequenze fino a 32 token, nelle quali occorre ricordare sia il
bilanciamento corrente sia l'eventuale invalidità di un prefisso.

Una RNN aggiorna uno stato a ogni token (`h_t = f(x_t,h_(t-1))`); GRU e LSTM
aggiungono porte per controllare cosa conservare. È naturale per un contatore,
ma è un'architettura diversa dal Transformer. L'attenzione standard confronta
molte coppie di token con costo quadratico; la ricorrenza trasmette uno stato
con costo lineare, ma deve conservarlo attraverso i passaggi.

## 10. Forward cache e parametri LayerNorm

Il backward riusa attivazioni intermedie del forward (`Q`, `K`, `V`, probabilità
di attenzione e valori FFN). La cache non contiene parametri apprendibili: è
temporanea e serve alla regola della catena.

Per LayerNorm, `gamma` scala ogni feature e `beta` la sposta:

```text
y_i = gamma_i * x_hat_i + beta_i
```

Sono vettori, di norma inizializzati a 1 e 0. La parte è affine, non solo
lineare, perché può aggiungere uno spostamento.

## Alternative

### Altri positional encoding

- **Appreso assoluto**: un vettore addestrabile per ciascuna posizione.
- **Relative position bias**: aggiunge allo score di attenzione un bias appreso
  in funzione della distanza `j-i`.
- **RoPE**: ruota Q e K in base alla posizione, facendo dipendere il loro
  prodotto dalla relazione posizionale.
- **ALiBi**: applica allo score una penalità che cresce con la distanza.
- **Bias relativo T5**: usa distanze discrete raggruppate in bucket.

Il relative position bias è stato provato nel caso di studio Parentheses e
poi rimosso dopo i risultati negativi. Un encoding relativo può rendere più riutilizzabili le
relazioni a distanze simili, ma non dà al modello un contatore illimitato.

Si può anche normalizzare una distanza rispetto alla lunghezza totale `L`:
`(j-i)/(L-1)`. Così estremi di sequenze da 10 e 100 token distano entrambi 1,
ma la distanza fra vicini cambia da `1/9` a `1/99`. È un compromesso fra
relazioni globali e locali, non una soluzione universale.

## Riferimenti

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Loshchilov & Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101).
- Liu et al., [Sophia](https://arxiv.org/abs/2305.14342).
- [Fantastic Pretraining Optimizers and Where to Find Them](https://arxiv.org/abs/2509.02046).
