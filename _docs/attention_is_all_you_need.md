# Attention Is All You Need — traduzione italiana

## Abstract

I principali modelli per la trasformazione di sequenze si basano su reti
neurali ricorrenti o convoluzionali complesse, dotate di encoder e decoder. I
modelli con le prestazioni migliori collegano inoltre encoder e decoder
mediante un meccanismo di attenzione. Proponiamo una nuova architettura di rete,
semplice e basata esclusivamente su meccanismi di attenzione: il Transformer,
che elimina del tutto ricorrenza e convoluzioni.

Gli esperimenti su due compiti di traduzione automatica mostrano che questi
modelli sono migliori per qualità, più parallelizzabili e richiedono molto meno
tempo di addestramento. Sul compito WMT 2014 inglese-tedesco il nostro modello
ottiene 28,4 BLEU, superando di oltre 2 punti anche i migliori risultati
precedenti, inclusi gli ensemble.

Sul compito WMT 2014 inglese-francese il modello stabilisce il nuovo record
BLEU per un singolo modello: 41,8, dopo 3,5 giorni di addestramento su otto GPU,
una frazione del costo dei migliori modelli precedenti. Mostriamo inoltre che
il Transformer si generalizza ad altri compiti applicandolo con successo al
parsing delle costituenti dell'inglese, sia con molti dati sia con pochi.

## 1. Introduzione

Le reti neurali ricorrenti — in particolare le reti LSTM (*long short-term
memory*) e quelle ricorrenti con gate — sono da tempo approcci allo stato
dell'arte per la modellazione di sequenze e per compiti di trasformazione,
come la modellazione linguistica e la traduzione automatica. Molti
lavori successivi hanno continuato a migliorare i modelli linguistici
ricorrenti e le architetture encoder-decoder.

Nei modelli ricorrenti il calcolo procede normalmente lungo le posizioni dei
simboli di input e output. A ogni posizione corrisponde un passo temporale:
viene prodotto uno stato nascosto $h_t$, funzione dello stato precedente
$h_{t-1}$ e dell'input corrente. Questa natura intrinsecamente sequenziale
impedisce di parallelizzare i calcoli all'interno di un esempio di training.
Il limite diventa importante con sequenze lunghe, quando i vincoli di memoria
impediscono di compensare elaborando più esempi in parallelo.

Lavori recenti hanno migliorato l'efficienza con tecniche di fattorizzazione
[21] e calcolo condizionale [32], ottenendo anche, in quest'ultimo caso,
migliori prestazioni. Rimane però il vincolo fondamentale del calcolo
sequenziale.

I meccanismi di attenzione sono diventati importanti nei modelli di
trasformazione di sequenze: consentono di modellare dipendenze senza che la
distanza tra le posizioni sia un ostacolo [2, 19]. Nella maggior parte dei
casi, però, vengono usati insieme a una rete ricorrente.

In questo lavoro proponiamo il Transformer: un'architettura che rinuncia alla
ricorrenza e si affida interamente all'attenzione per modellare le dipendenze
globali tra input e output. Il Transformer permette un livello molto maggiore
di parallelizzazione e può raggiungere risultati allo stato dell'arte nella
traduzione dopo appena dodici ore di addestramento su otto GPU P100.

## 2. Contesto

Ridurre il calcolo sequenziale è anche l'obiettivo alla base di Extended Neural
GPU [16], ByteNet [18] e ConvS2S [9]. Questi modelli usano reti convoluzionali
come elemento di base e calcolano in parallelo le rappresentazioni nascoste di
tutte le posizioni. Tuttavia, il numero di operazioni necessario per mettere
in relazione due posizioni arbitrarie cresce con la loro distanza: linearmente
in ConvS2S e logaritmicamente in ByteNet.

Questo rende più difficile imparare dipendenze tra posizioni lontane [12]. Nel
Transformer il numero di passaggi necessari è costante, ma il calcolo
dell'attenzione tende a mediare le informazioni e può ridurre la risoluzione
effettiva. La multi-head attention serve anche a contrastare questo effetto.

La **self-attention**, detta anche *intra-attention*, è un meccanismo che mette
in relazione posizioni diverse della stessa sequenza per calcolarne una nuova
rappresentazione. Era già stata usata con successo in compiti come la
comprensione del testo, la sintesi astrattiva, l'implicazione testuale e la
creazione di rappresentazioni di frasi indipendenti dal compito [4, 27, 28,
22]. Le *end-to-end memory networks* usano una forma ricorrente di attenzione,
anziché una ricorrenza allineata alle posizioni, e hanno ottenuto buoni
risultati nella risposta a domande in linguaggio semplice e nella modellazione
linguistica [34].

Per quanto ne sappiamo, il Transformer è il primo modello di trasformazione di
sequenze a basarsi interamente sulla self-attention per calcolare le
rappresentazioni di input e output, senza RNN o convoluzioni allineate alla
sequenza. Descriviamo l'architettura e motiviamo l'uso della self-attention
confrontandola con altri modelli [17, 18, 9].

## 3. Architettura del modello

La maggior parte dei modelli competitivi per trasformare sequenze usa
un'architettura encoder-decoder [5, 2, 35]. L'encoder trasforma la sequenza
di input di rappresentazioni simboliche $(x_1, ..., x_n)$ in una sequenza di
rappresentazioni continue $z=(z_1, ..., z_n)$. A partire da $z$, il decoder
genera una sequenza di simboli $(y_1, ..., y_m)$, un elemento alla volta.
Durante ogni passo il decoder è **autoregressivo**: usa come input aggiuntivo
i simboli già generati.

Il Transformer conserva la struttura generale encoder-decoder, ma usa pile di
self-attention e strati fully connected applicati posizione per posizione sia
nell'encoder sia nel decoder.

### 3.1 Pile di encoder e decoder

**Encoder.** L'encoder è composto da $N=6$ strati identici. Ogni strato contiene
due sotto-strati: un meccanismo di self-attention multi-head e una semplice
rete feed-forward fully connected, applicata separatamente a ogni posizione.
Attorno a ciascun sotto-strato usiamo una connessione residuale [11], seguita
da LayerNorm [1]. L'uscita di un sotto-strato è quindi:

```text
LayerNorm(x + Sublayer(x))
```

dove `Sublayer(x)` indica la trasformazione effettuata dal sotto-strato. Per
permettere la somma residuale, tutti i sotto-strati e gli embedding producono
vettori della stessa dimensione, $d_{model}=512$.

**Decoder.** Anche il decoder è composto da una pila di $N=6$ strati identici.
Oltre ai due sotto-strati dell'encoder, ogni strato del decoder ne contiene un
terzo: una multi-head attention sull'uscita dell'encoder. Anche qui ogni
sotto-strato è circondato da una connessione residuale e seguito da LayerNorm.

Nel sotto-strato di self-attention del decoder applichiamo una maschera che
impedisce a una posizione di guardare quelle successive. Insieme allo
spostamento degli embedding di output di una posizione, ciò garantisce che la
predizione in posizione $i$ dipenda soltanto dagli output già noti, cioè dalle
posizioni precedenti.

### 3.2 Attenzione

Un meccanismo di attenzione riceve una query e un insieme di coppie key-value,
tutte rappresentate da vettori, e restituisce un vettore. L'uscita è una somma
pesata dei value; il peso assegnato a ciascuno dipende da una funzione di
compatibilità tra query e key.

#### 3.2.1 Scaled Dot-Product Attention

Nel meccanismo che chiamiamo **attenzione a prodotto scalare scalato** (*Scaled
Dot-Product Attention*), le query e le key hanno dimensione $d_k$, mentre i
value hanno dimensione $d_v$. Calcoliamo i prodotti scalari fra ogni query e
tutte le key, dividiamo ciascun risultato per $\sqrt{d_k}$ e applichiamo la
softmax per ottenere i pesi dei value.

In pratica raggruppiamo in matrici le query ($Q$), le key ($K$) e i value ($V$)
e calcoliamo tutte le query insieme:

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

I due meccanismi di attenzione più comuni sono l'attenzione additiva [2] e
quella a prodotto scalare, detta anche moltiplicativa. Il nostro algoritmo è
come il prodotto scalare standard, con l'aggiunta del fattore di scala
$1/\sqrt{d_k}$. L'attenzione a prodotto scalare è molto più veloce e richiede
meno memoria nella pratica, perché si implementa con prodotti fra matrici,
operazione altamente ottimizzata.

Per dimensioni $d_k$ grandi, l'attenzione additiva può superare il prodotto
scalare non scalato [3]. Riteniamo che ciò accada perché i prodotti scalari
diventano grandi e spingono la softmax in regioni dove i gradienti sono molto
piccoli. Se le componenti di $q$ e $k$ hanno media zero e varianza uno, il
prodotto $q\cdot k=\sum_{i=1}^{d_k}q_i k_i$ ha media zero e varianza $d_k$.
Dividere per $\sqrt{d_k}$ contrasta questo effetto.

#### 3.2.2 Attenzione multi-head

Invece di eseguire una sola attenzione con query, key e value della dimensione
completa $d_{model}$, proiettiamo linearmente Q, K e V in $h$ rappresentazioni
diverse, usando proiezioni apprendibili distinte. Ogni terna di proiezioni
esegue un'attenzione in parallelo. Le uscite vengono concatenate e proiettate
una seconda volta:

$$\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(head_1, ..., head_h)W^O$$

$$head_i=\mathrm{Attention}(QW_i^Q,KW_i^K,VW_i^V)$$

La multi-head attention permette al modello di considerare insieme
informazioni provenienti da sottospazi di rappresentazione e posizioni
differenti. Con una sola head, la media delle informazioni può impedirlo.
Le matrici apprese hanno dimensioni $W_i^Q\in\mathbb{R}^{d_{model}\times d_k}$,
$W_i^K\in\mathbb{R}^{d_{model}\times d_k}$,
$W_i^V\in\mathbb{R}^{d_{model}\times d_v}$ e
$W^O\in\mathbb{R}^{hd_v\times d_{model}}$.

Usiamo $h=8$ head parallele, ciascuna con $d_k=d_v=d_{model}/h=64$. Poiché
ogni head ha dimensioni ridotte, il costo computazionale totale è simile a
quello di una singola head con dimensione completa.

#### 3.2.3 Applicazioni dell'attenzione nel modello

Il Transformer usa la multi-head attention in tre modi:

1. **Attenzione encoder-decoder.** Le query provengono dallo strato precedente
   del decoder, mentre key e value provengono dall'uscita dell'encoder. Ogni
   posizione nel decoder può così prestare attenzione a tutte le posizioni
   della sequenza di input. È simile ai meccanismi encoder-decoder dei modelli
   sequence-to-sequence [38, 2, 9].
2. **Self-attention dell'encoder.** Query, key e value provengono tutte dallo
   stesso punto: l'uscita dello strato precedente dell'encoder. Ogni posizione
   può prestare attenzione a tutte le posizioni dello strato precedente.
3. **Self-attention del decoder.** Ogni posizione può prestare attenzione alle
   posizioni precedenti e a sé stessa. La maschera descritta sopra blocca
   l'informazione proveniente dalle posizioni future.

### 3.3 Reti feed-forward applicate posizione per posizione

Oltre ai sotto-strati di attenzione, ogni strato dell'encoder e del decoder
contiene una rete feed-forward fully connected. La rete è applicata a ogni
posizione separatamente, usando gli stessi parametri per tutte le posizioni.
È composta da due trasformazioni lineari con una ReLU in mezzo:

$$\mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2$$

I parametri sono condivisi tra posizioni diverse, ma ogni strato usa parametri
distinti. È equivalente a due convoluzioni con kernel di dimensione 1.
L'input e l'output hanno dimensione $d_{model}=512$; lo strato interno ha
dimensione $d_{ff}=2048$.

### 3.4 Embedding e softmax

Come negli altri modelli di trasformazione di sequenze, usiamo embedding
appresi per convertire i token di input e output in vettori di dimensione
$d_{model}$. Una trasformazione lineare appresa e la softmax convertono
l'uscita del decoder nelle probabilità dei token successivi. Condividiamo la
stessa matrice di pesi tra gli embedding di input, quelli di output e la
proiezione che precede la softmax, come in [30]. Moltiplichiamo inoltre i pesi
degli embedding per $\sqrt{d_{model}}$.

### 3.5 Codifica posizionale

Poiché il modello non contiene ricorrenza né convoluzioni, dobbiamo fornire
informazioni sulla posizione relativa o assoluta dei token affinché possa
utilizzare l'ordine della sequenza. Aggiungiamo quindi le codifiche posizionali
agli embedding di input, all'inizio delle pile encoder e decoder. Hanno la
stessa dimensione $d_{model}$ degli embedding, così da poter essere sommate.

Esistono diversi tipi di codifica posizionale, appresi o fissi [9]. In questo
lavoro usiamo funzioni seno e coseno con frequenze differenti:

$$PE_{(pos,2i)}=\sin\left(pos/10000^{2i/d_{model}}\right)$$

$$PE_{(pos,2i+1)}=\cos\left(pos/10000^{2i/d_{model}}\right)$$

Qui `pos` è la posizione e `i` la dimensione. Ogni dimensione della codifica
corrisponde a una sinusoide; le lunghezze d'onda seguono una progressione
geometrica da $2\pi$ a $10000\cdot2\pi$. Abbiamo scelto questa funzione
ipotizzando che avrebbe aiutato il modello a prestare attenzione alle
posizioni relative: per ogni offset fisso $k$, $PE_{pos+k}$ può essere
rappresentato come trasformazione lineare di $PE_{pos}$.

Abbiamo anche provato embedding posizionali appresi [9], ottenendo risultati
quasi identici (tabella 3, riga E). Abbiamo scelto la versione sinusoidale
perché potrebbe permettere di generalizzare a lunghezze di sequenza maggiori
di quelle osservate durante il training.

## 4. Perché la self-attention

Confrontiamo la self-attention con gli strati ricorrenti e convoluzionali usati
per trasformare una sequenza di rappresentazioni simboliche di lunghezza
variabile $(x_1,...,x_n)$ in una sequenza $(z_1,...,z_n)$, dove
$x_i,z_i\in\mathbb{R}^d$. Consideriamo tre criteri: il costo computazionale
totale per strato; la quantità di calcolo parallelizzabile, misurata dal
numero minimo di operazioni sequenziali; e la lunghezza del percorso tra
posizioni distanti. Percorsi più brevi facilitano l'apprendimento delle
dipendenze a lungo raggio [12].

| Tipo di strato | Costo per strato | Operazioni sequenziali minime | Lunghezza massima del percorso |
|---|---:|---:|---:|
| Self-attention | $O(n^2 d)$ | $O(1)$ | $O(1)$ |
| Ricorrente | $O(n d^2)$ | $O(n)$ | $O(n)$ |
| Convoluzionale | $O(k n d^2)$ | $O(1)$ | $O(\log_k n)$ |
| Self-attention ristretta | $O(r n d)$ | $O(1)$ | $O(n/r)$ |

Qui $n$ è la lunghezza della sequenza, $d$ la dimensione della
rappresentazione, $k$ la larghezza del kernel convoluzionale e $r$ la
dimensione dell'intorno considerato dall'attenzione ristretta.

La self-attention collega tutte le posizioni con un numero costante di
operazioni sequenziali; uno strato ricorrente ne richiede $O(n)$. In termini
di costo, la self-attention è più veloce della ricorrenza quando $n<d$, cosa
che spesso accade con le rappresentazioni di frasi suddivise in word-piece o
byte-pair.

Per sequenze molto lunghe si potrebbe limitare l'attenzione a un intorno di
dimensione $r$ attorno a ogni posizione. Il costo migliorerebbe, ma la
lunghezza massima del percorso diventerebbe $O(n/r)$. Una convoluzione singola
con kernel $k<n$ non collega tutte le coppie di posizioni. Servono $O(n/k)$
strati con kernel contigui o $O(\log_k n)$ strati con convoluzioni dilatate
[18]. In genere le convoluzioni costano un fattore $k$ in più delle RNN.

Le convoluzioni separabili riducono notevolmente il costo, fino a
$O(knd+nd^2)$ [6]. Anche con $k=n$, il loro costo equivale però alla
combinazione di uno strato di self-attention e di uno strato feed-forward
posizionale, cioè l'approccio del Transformer.

La self-attention potrebbe inoltre rendere i modelli più interpretabili.
Esaminando le distribuzioni di attenzione, osserviamo che le singole head
imparano compiti diversi e spesso mostrano comportamenti legati alla struttura
sintattica e semantica delle frasi (vedi le visualizzazioni nel paper
originale).

## 5. Training

### 5.1 Dati di training e batching

Per inglese-tedesco abbiamo usato il dataset standard WMT 2014, composto da
circa 4,5 milioni di coppie di frasi. Le frasi sono state codificate con
byte-pair encoding [3], con un vocabolario condiviso di circa 37.000 token.
Per inglese-francese abbiamo usato il dataset WMT 2014, molto più grande,
composto da 36 milioni di frasi, suddivise in un vocabolario word-piece di
32.000 token. Le coppie di frasi venivano raggruppate in batch approssimando
la lunghezza.

Ogni batch conteneva circa 25.000 token sorgente e 25.000 token destinazione.

### 5.2 Hardware e tempi

Abbiamo addestrato i modelli su una macchina con otto GPU NVIDIA P100. Con gli
iperparametri descritti, ogni passo del modello base richiedeva circa 0,4
secondi. I modelli base sono stati addestrati per 100.000 passi, cioè circa
12 ore. Per i modelli grandi ogni passo durava 1,0 secondo; il training è
durato 300.000 passi (3,5 giorni).

### 5.3 Ottimizzatore

Abbiamo usato Adam [20] con $\beta_1=0.9$, $\beta_2=0.98$ ed
$\epsilon=10^{-9}$. Il learning rate variava durante il training secondo la
formula:

$$lrate=d_{model}^{-0.5}\cdot\min(step\_num^{-0.5},\;step\_num\cdot warmup\_steps^{-1.5})$$

Il learning rate cresce linearmente durante i primi `warmup_steps` passi e poi
decresce in proporzione alla radice quadrata inversa del numero di passi.
Abbiamo usato `warmup_steps = 4000`.

### 5.4 Regolarizzazione

Abbiamo usato tre forme di regolarizzazione.

**Dropout residuale.** Applichiamo dropout [33] all'uscita di ogni sotto-strato,
prima di sommarla all'input e applicare la normalizzazione. Applichiamo inoltre
dropout alla somma di embedding e codifica posizionale, sia nell'encoder sia
nel decoder. Per il modello base usiamo un tasso $P_{drop}=0.1$.

**Label smoothing.** Durante il training usiamo label smoothing con valore
$\epsilon_{ls}=0.1$ [36]. Questo peggiora la perplexity, perché il modello
impara a essere meno sicuro, ma migliora accuratezza e punteggio BLEU.

## 6. Risultati

### 6.1 Traduzione automatica

Il Transformer supera i precedenti risultati allo stato dell'arte sui test
WMT 2014 inglese-tedesco e inglese-francese, con un costo di training molto
inferiore. La tabella riporta i punteggi BLEU e il costo stimato in FLOP.

| Modello | BLEU EN-DE | BLEU EN-FR | Costo EN-DE | Costo EN-FR |
|---|---:|---:|---:|---:|
| ByteNet [18] | 23,75 | — | — | — |
| Deep-Att + PosUnk [39] | — | 39,2 | — | $1,0\cdot10^{20}$ |
| GNMT + RL [38] | 24,6 | 39,92 | $2,3\cdot10^{19}$ | $1,4\cdot10^{20}$ |
| ConvS2S [9] | 25,16 | 40,46 | $9,6\cdot10^{18}$ | $1,5\cdot10^{20}$ |
| MoE [32] | 26,03 | 40,56 | $2,0\cdot10^{19}$ | $1,2\cdot10^{20}$ |
| Deep-Att + PosUnk, ensemble [39] | — | 40,4 | — | $8,0\cdot10^{20}$ |
| GNMT + RL, ensemble [38] | 26,30 | 41,16 | $1,8\cdot10^{20}$ | $1,1\cdot10^{21}$ |
| ConvS2S, ensemble [9] | 26,36 | 41,29 | $7,7\cdot10^{19}$ | $1,2\cdot10^{21}$ |
| Transformer base | 27,3 | 38,1 | $3,3\cdot10^{18}$ | — |
| Transformer grande | 28,4 | 41,8 | $2,3\cdot10^{19}$ | — |

Sul compito inglese-tedesco, il Transformer grande supera di oltre 2 punti
BLEU i migliori modelli riportati in precedenza, inclusi gli ensemble, con
un risultato di 28,4. Il training richiede 3,5 giorni su otto GPU P100. Anche
il modello base supera i modelli e gli ensemble precedenti, a una frazione del
loro costo.

Sul compito inglese-francese, il modello grande ottiene 41,0 BLEU, superando i
precedenti modelli singoli con meno di un quarto del costo di training del
precedente record. Per questo esperimento il dropout è 0,1 anziché 0,3.

Per i modelli base abbiamo mediato gli ultimi cinque checkpoint, salvati a
intervalli di dieci minuti; per quelli grandi, gli ultimi venti. In inferenza
abbiamo usato beam search con ampiezza 4 e penalità di lunghezza $\alpha=0.6$
[38], scegliendo questi iperparametri sul validation set. La lunghezza massima
dell'output era quella dell'input più 50 token, con interruzione anticipata
quando possibile. Il costo in FLOP è stato stimato moltiplicando tempo di
training, numero di GPU e capacità effettiva stimata in precisione singola.

### 6.2 Variazioni del modello

Per valutare l'importanza dei componenti abbiamo modificato il modello base e
misurato l'effetto sul validation set inglese-tedesco `newstest2013`. La tabella
riporta i confronti principali; i valori non indicati restano quelli del
modello base. La perplexity è calcolata per word-piece secondo il BPE adottato
e non va confrontata con una perplexity per parola.

| Variante | Modifica | Perplexity | BLEU | Parametri (milioni) |
|---|---|---:|---:|---:|
| Base | 6 strati, $d_{model}=512$, FFN 2048, 8 head | 4,92 | 25,8 | 65 |
| A | 1 head | 5,29 | 24,9 | — |
| A | 4 head | 5,00 | 25,5 | — |
| A | 16 head | 4,91 | 25,8 | — |
| A | 32 head | 5,01 | 25,4 | — |
| B | $d_k=16$ | 5,16 | 25,1 | 58 |
| B | $d_k=32$ | 5,01 | 25,4 | 60 |
| C | 2 strati | 6,11 | 23,7 | 36 |
| C | 4 strati | 5,19 | 25,3 | 50 |
| C | 8 strati | 4,88 | 25,5 | 80 |
| C | $d_{model}=256$ | 5,75 | 24,5 | 28 |
| C | $d_{model}=1024$ | 4,66 | 26,0 | 168 |
| C | FFN interna 1024 | 5,12 | 25,4 | 53 |
| C | FFN interna 4096 | 4,75 | 26,2 | 90 |
| E | embedding posizionali appresi invece delle sinusoidi | 4,92 | 25,7 | — |

Nella variante A cambiamo il numero di head e le dimensioni di key e value,
mantenendo costante il costo di calcolo. Una sola head è inferiore di 0,9
BLEU alla configurazione migliore; anche troppe head peggiorano la qualità.
Ridurre la dimensione delle key danneggia le prestazioni, segno che calcolare
la compatibilità non è banale e potrebbe beneficiare di funzioni più
sofisticate del prodotto scalare. Come previsto, modelli più grandi sono
migliori e il dropout aiuta molto a prevenire l'overfitting. Gli embedding
posizionali appresi producono risultati quasi identici a quelli sinusoidali.

### 6.3 Parsing delle costituenti dell'inglese

Per verificare la generalizzazione ad altri compiti, applichiamo il Transformer
al parsing delle costituenti. Il compito presenta difficoltà specifiche:
l'output è soggetto a forti vincoli strutturali ed è molto più lungo
dell'input. Inoltre, le reti sequence-to-sequence ricorrenti non avevano
raggiunto risultati allo stato dell'arte in contesti con pochi dati [37].

Addestriamo un Transformer a quattro strati, con $d_{model}=1024$, sulla parte
del Wall Street Journal del Penn Treebank (circa 40.000 frasi). Proviamo anche
un'impostazione semi-supervisionata con corpora più grandi, ad alta affidabilità
e BerkeleyParser, per circa 17 milioni di frasi. Usiamo un vocabolario da
16.000 token nel solo WSJ e da 32.000 token nell'impostazione
semi-supervisionata.

Selezioniamo dropout, learning rate e ampiezza del beam sul development set;
gli altri parametri restano quelli del modello base inglese-tedesco. In
inferenza permettiamo un output fino a input + 300 token, con beam di ampiezza
21 e $\alpha=0.3$.

| Parser | Tipo di training | F1 su WSJ 23 |
|---|---|---:|
| Vinyals e Kaiser et al. (2014) [37] | Solo WSJ, discriminativo | 88,3 |
| Petrov et al. (2006) [29] | Solo WSJ, discriminativo | 90,4 |
| Zhu et al. (2013) [40] | Solo WSJ, discriminativo | 90,4 |
| Dyer et al. (2016) [8] | Solo WSJ, discriminativo | 91,7 |
| Transformer (4 strati) | Solo WSJ, discriminativo | 91,3 |
| Zhu et al. (2013) [40] | Semi-supervisionato | 91,3 |
| Huang e Harper (2009) [14] | Semi-supervisionato | 91,3 |
| McClosky et al. (2006) [26] | Semi-supervisionato | 92,1 |
| Vinyals e Kaiser et al. (2014) [37] | Semi-supervisionato | 92,1 |
| Transformer (4 strati) | Semi-supervisionato | 92,7 |
| Luong et al. (2015) [23] | Multi-task | 93,0 |
| Dyer et al. (2016) [8] | Generativo | 93,3 |

I risultati mostrano che, pur senza ottimizzazioni specifiche per il parsing,
il Transformer supera tutti gli approcci pubblicati in precedenza tranne la
Recurrent Neural Network Grammar [8]. Anche usando solo le 40.000 frasi di
training del WSJ, supera BerkeleyParser [29].

## 7. Conclusione

Presentiamo il Transformer, il primo modello di trasformazione di sequenze
basato interamente sull'attenzione, che sostituisce gli strati ricorrenti
comunemente usati nelle architetture encoder-decoder con self-attention
multi-head.

Nei compiti di traduzione, il Transformer si addestra molto più rapidamente
dei modelli basati su strati ricorrenti o convoluzionali. Sia per
inglese-tedesco sia per inglese-francese otteniamo nuovi risultati allo stato
dell'arte; nel primo compito il nostro modello migliore supera persino tutti
gli ensemble precedenti.

Guardiamo con interesse al futuro dei modelli basati sull'attenzione. Vogliamo
applicare il Transformer a input e output diversi dal testo e studiare
meccanismi di attenzione locali e ristretti, più efficienti per input e output
molto grandi, come immagini, audio e video. Rendere la generazione meno
sequenziale è un altro obiettivo.

Il codice usato per addestrare e valutare i modelli è disponibile in
[Tensor2Tensor](https://github.com/tensorflow/tensor2tensor).

## Bibliografia

I titoli restano in inglese per poter rintracciare le pubblicazioni. I numeri
corrispondono alle citazioni nel testo.

1. Jimmy Lei Ba, Jamie Ryan Kiros e Geoffrey E. Hinton. *Layer normalization*. 2016.
2. Dzmitry Bahdanau, Kyunghyun Cho e Yoshua Bengio. *Neural machine translation by jointly learning to align and translate*. 2014.
3. Denny Britz, Anna Goldie, Minh-Thang Luong e Quoc V. Le. *Massive exploration of neural machine translation architectures*. 2017.
4. Jianpeng Cheng, Li Dong e Mirella Lapata. *Long short-term memory-networks for machine reading*. 2016.
5. Kyunghyun Cho, Bart van Merriënboer, Çağlar Gülçehre, Fethi Bougares, Holger Schwenk e Yoshua Bengio. *Learning phrase representations using RNN encoder-decoder for statistical machine translation*. 2014.
6. François Chollet. *Xception: Deep learning with depthwise separable convolutions*. 2016.
7. Junyoung Chung, Çağlar Gülçehre, Kyunghyun Cho e Yoshua Bengio. *Empirical evaluation of gated recurrent neural networks on sequence modeling*. 2014.
8. Chris Dyer, Adhiguna Kuncoro, Miguel Ballesteros e Noah A. Smith. *Recurrent neural network grammars*. 2016.
9. Jonas Gehring, Michael Auli, David Grangier, Denis Yarats e Yann N. Dauphin. *Convolutional sequence to sequence learning*. 2017.
10. Alex Graves. *Generating sequences with recurrent neural networks*. 2013.
11. Kaiming He, Xiangyu Zhang, Shaoqing Ren e Jian Sun. *Deep residual learning for image recognition*. 2016.
12. Sepp Hochreiter, Yoshua Bengio, Paolo Frasconi e Jürgen Schmidhuber. *Gradient flow in recurrent nets: the difficulty of learning long-term dependencies*. 2001.
13. Sepp Hochreiter e Jürgen Schmidhuber. *Long short-term memory*. 1997.
14. Zhongqiang Huang e Mary Harper. *Self-training PCFG grammars with latent annotations across languages*. 2009.
15. Rafal Jozefowicz, Oriol Vinyals, Mike Schuster, Noam Shazeer e Yonghui Wu. *Exploring the limits of language modeling*. 2016.
16. Łukasz Kaiser e Samy Bengio. *Can active memory replace attention?* 2016.
17. Łukasz Kaiser e Ilya Sutskever. *Neural GPUs learn algorithms*. 2016.
18. Nal Kalchbrenner, Lasse Espeholt, Karen Simonyan, Aaron van den Oord, Alex Graves e Koray Kavukcuoglu. *Neural machine translation in linear time*. 2017.
19. Yoon Kim, Carl Denton, Luong Hoang e Alexander M. Rush. *Structured attention networks*. 2017.
20. Diederik Kingma e Jimmy Ba. *Adam: A method for stochastic optimization*. 2015.
21. Oleksii Kuchaiev e Boris Ginsburg. *Factorization tricks for LSTM networks*. 2017.
22. Zhouhan Lin, Minwei Feng, Cicero Nogueira dos Santos, Mo Yu, Bing Xiang, Bowen Zhou e Yoshua Bengio. *A structured self-attentive sentence embedding*. 2017.
23. Minh-Thang Luong, Quoc V. Le, Ilya Sutskever, Oriol Vinyals e Łukasz Kaiser. *Multi-task sequence to sequence learning*. 2015.
24. Minh-Thang Luong, Hieu Pham e Christopher D. Manning. *Effective approaches to attention-based neural machine translation*. 2015.
25. Mitchell P. Marcus, Mary Ann Marcinkiewicz e Beatrice Santorini. *Building a large annotated corpus of English: the Penn Treebank*. 1993.
26. David McClosky, Eugene Charniak e Mark Johnson. *Effective self-training for parsing*. 2006.
27. Ankur Parikh, Oscar Täckström, Dipanjan Das e Jakob Uszkoreit. *A decomposable attention model*. 2016.
28. Romain Paulus, Caiming Xiong e Richard Socher. *A deep reinforced model for abstractive summarization*. 2017.
29. Slav Petrov, Leon Barrett, Romain Thibaux e Dan Klein. *Learning accurate, compact, and interpretable tree annotation*. 2006.
30. Ofir Press e Lior Wolf. *Using the output embedding to improve language models*. 2016.
31. Rico Sennrich, Barry Haddow e Alexandra Birch. *Neural machine translation of rare words with subword units*. 2015.
32. Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton e Jeff Dean. *Outrageously large neural networks: the sparsely-gated mixture-of-experts layer*. 2017.
33. Nitish Srivastava, Geoffrey E. Hinton, Alex Krizhevsky, Ilya Sutskever e Ruslan Salakhutdinov. *Dropout: a simple way to prevent neural networks from overfitting*. 2014.
34. Sainbayar Sukhbaatar, Arthur Szlam, Jason Weston e Rob Fergus. *End-to-end memory networks*. 2015.
35. Ilya Sutskever, Oriol Vinyals e Quoc V. Le. *Sequence to sequence learning with neural networks*. 2014.
36. Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jonathon Shlens e Zbigniew Wojna. *Rethinking the inception architecture for computer vision*. 2015.
37. Oriol Vinyals, Łukasz Kaiser, Terry Koo, Slav Petrov, Ilya Sutskever e Geoffrey Hinton. *Grammar as a foreign language*. 2015.
38. Yonghui Wu et al. *Google's neural machine translation system: bridging the gap between human and machine translation*. 2016.
39. Jie Zhou, Ying Cao, Xuguang Wang, Peng Li e Wei Xu. *Deep recurrent models with fast-forward connections for neural machine translation*. 2016.
40. Muhua Zhu, Yue Zhang, Wenliang Chen, Min Zhang e Jingbo Zhu. *Fast and accurate shift-reduce constituent parsing*. 2013.
