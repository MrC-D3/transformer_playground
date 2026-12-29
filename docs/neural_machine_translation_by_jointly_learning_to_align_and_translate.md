# Neural Machine Translation by Jointly Learning to Align and Translate

## Traduzione italiana

**Autori:** Dzmitry Bahdanau, Kyunghyun Cho e Yoshua Bengio

**Versione tradotta:** arXiv:1409.0473v7, 19 maggio 2016; pubblicato come paper a ICLR 2015.

**Fonte:** [arXiv:1409.0473](https://arxiv.org/abs/1409.0473).

Formule, nomi dei modelli e risultati numerici sono mantenuti. Le figure sono descritte tramite le didascalie; gli esempi inglese-francese sono lasciati nella lingua originale perché mostrano le traduzioni del sistema.

## Abstract

La traduzione automatica neurale è un approccio alla traduzione automatica proposto di recente. A differenza della traduzione automatica statistica tradizionale, mira a costruire un’unica rete neurale che possa essere ottimizzata congiuntamente per massimizzare la qualità della traduzione. I modelli neurali proposti finora appartengono spesso alla famiglia encoder-decoder: un encoder codifica la frase sorgente in un vettore di lunghezza fissa, dal quale un decoder genera la traduzione.

Ipotizziamo che l’uso di un vettore a lunghezza fissa costituisca un collo di bottiglia per migliorare l’architettura encoder-decoder di base. Proponiamo di estenderla permettendo al modello di cercare automaticamente, in modo morbido (*soft*), le parti della frase sorgente rilevanti per prevedere ciascuna parola obiettivo, senza doverle delimitare esplicitamente in segmenti rigidi. Con questo approccio otteniamo, nella traduzione dall’inglese al francese, prestazioni paragonabili a quelle del sistema phrase-based allora allo stato dell’arte. Un’analisi qualitativa mostra inoltre che gli allineamenti morbidi scoperti dal modello sono coerenti con l’intuizione linguistica.

## 1. Introduzione

La traduzione automatica neurale è un approccio emergente, proposto da Kalchbrenner e Blunsom (2013), Sutskever et al. (2014) e Cho et al. (2014b). Un sistema phrase-based tradizionale, invece, è composto da numerosi sottocomponenti piccoli, ottimizzati separatamente. La traduzione neurale cerca di costruire e addestrare un’unica grande rete che legga una frase e produca una traduzione corretta.

La maggior parte dei modelli neurali proposti appartiene alla famiglia encoder-decoder oppure confronta le rappresentazioni prodotte da encoder specifici per ciascuna lingua. L’encoder legge la frase sorgente e la codifica in un vettore di lunghezza fissa; il decoder genera poi la traduzione a partire da quel vettore. Encoder e decoder, per una determinata coppia di lingue, vengono addestrati insieme per massimizzare la probabilità della traduzione corretta data la frase sorgente.

Un possibile problema è che la rete debba comprimere in un singolo vettore a lunghezza fissa tutte le informazioni necessarie della frase sorgente. Questo può rendere difficile gestire frasi lunghe, in particolare quelle più lunghe degli esempi di training. Cho et al. (2014b) avevano osservato che le prestazioni dell’encoder-decoder di base peggiorano rapidamente all’aumentare della lunghezza dell’input.

Per affrontare il problema, introduciamo un’estensione che apprende congiuntamente ad allineare e tradurre. Ogni volta che il modello genera una parola della traduzione, cerca in modo morbido le posizioni della frase sorgente che contengono l’informazione più pertinente. Predice quindi la parola obiettivo usando i vettori di contesto associati a quelle posizioni e tutte le parole obiettivo generate in precedenza.

La differenza fondamentale rispetto all’encoder-decoder di base è che il nuovo modello non codifica l’intera frase in un solo vettore fisso. La codifica produce una sequenza di vettori e, mentre genera la traduzione, il decoder ne seleziona dinamicamente alcuni. In questo modo non deve comprimere tutta l’informazione della frase sorgente, qualunque sia la sua lunghezza, in una rappresentazione fissa. Mostriamo che ciò aiuta il modello a gestire meglio le frasi lunghe.

L’approccio migliora sensibilmente la qualità della traduzione rispetto all’encoder-decoder di base. Il vantaggio è più evidente sulle frasi lunghe, ma si osserva a tutte le lunghezze. Nel compito inglese-francese, un singolo modello raggiunge prestazioni paragonabili o vicine a quelle del sistema phrase-based convenzionale. L’analisi qualitativa mostra inoltre allineamenti morbidi linguisticamente plausibili tra le parole sorgente e quelle tradotte.

## 2. Contesto: traduzione automatica neurale

Da un punto di vista probabilistico, tradurre equivale a trovare la frase obiettivo $y$ che massimizza la probabilità condizionata data la frase sorgente $x$:

\[
\hat y=\arg\max_y p(y\mid x).
\]

Nella traduzione neurale si adatta un modello parametrico per massimizzare la probabilità condizionata delle coppie di frasi in un corpus parallelo. Dopo aver appreso la distribuzione condizionata, si genera la traduzione cercando la frase con probabilità più alta.

I modelli neurali di traduzione diretta usano tipicamente due componenti: un encoder che codifica la frase sorgente $x$ e un decoder che genera la frase obiettivo $y$. Per esempio, due RNN possono codificare una frase sorgente di lunghezza variabile in un vettore fisso e decodificare quel vettore in una frase obiettivo di lunghezza variabile.

Benché fosse un approccio recente, la traduzione neurale aveva già mostrato risultati promettenti. Sutskever et al. (2014) avevano riportato prestazioni vicine a quelle del sistema phrase-based convenzionale in un compito inglese-francese, usando RNN con unità LSTM. L’aggiunta di componenti neurali ai sistemi esistenti, per esempio per assegnare punteggi alle coppie di frasi o riordinare traduzioni candidate, aveva già permesso di superare le prestazioni precedenti.

### 2.1 Encoder-decoder ricorrente

Descriviamo brevemente la struttura encoder-decoder su cui si basa la nuova architettura. L’encoder legge la frase d’ingresso, una sequenza di vettori $x=(x_1,\ldots,x_{T_x})$, e la trasforma in un vettore $c$. Una formulazione comune usa una RNN:

\[
h_t=f(x_t,h_{t-1}), \qquad c=q(\{h_1,\ldots,h_{T_x}\}),
\]

dove $h_t\in\mathbb{R}^n$ è lo stato nascosto al passo $t$, mentre $f$ e $q$ sono funzioni non lineari. Per esempio, Sutskever et al. usano una LSTM per $f$ e scelgono come $c$ l’ultimo stato nascosto $h_{T_x}$.

Il decoder viene addestrato a prevedere la parola successiva $y_t$ dato il vettore di contesto $c$ e tutte le parole già generate. La probabilità della traduzione si fattorizza quindi come:

\[
p(y)=\prod_{t=1}^{T_y}p(y_t\mid y_1,\ldots,y_{t-1},c),
\]

e, con una RNN, ogni probabilità condizionata è modellata da

\[
p(y_t\mid y_1,\ldots,y_{t-1},c)=g(y_{t-1},s_t,c),
\]

dove $s_t$ è lo stato nascosto del decoder e $g$ è una funzione non lineare, eventualmente composta da più strati, che restituisce la distribuzione della prossima parola. Sono possibili anche architetture diverse, per esempio ibride tra RNN e reti neurali deconvoluzionali.

## 3. Apprendere ad allineare e tradurre

La nuova architettura usa un’RNN bidirezionale come encoder (§3.2) e un decoder che, durante la traduzione, simula una ricerca nella frase sorgente (§3.1).

### 3.1 Decoder: descrizione generale

Definiamo la probabilità condizionata della parola obiettivo $y_i$ come

\[
p(y_i\mid y_1,\ldots,y_{i-1},x)=g(y_{i-1},s_i,c_i),
\]

dove $s_i$ è lo stato nascosto del decoder al passo $i$:

\[
s_i=f(s_{i-1},y_{i-1},c_i).
\]

A differenza dell’encoder-decoder di base, qui ogni parola obiettivo $y_i$ è associata a un vettore di contesto distinto $c_i$.

Il vettore $c_i$ dipende da una sequenza di annotazioni $(h_1,\ldots,h_{T_x})$ prodotte dall’encoder. Ogni annotazione $h_j$ contiene informazioni sull’intera frase sorgente, con particolare attenzione alle parole vicine alla posizione $j$. Il contesto è una somma pesata delle annotazioni:

\[
c_i=\sum_{j=1}^{T_x}\alpha_{ij}h_j. \tag{5}
\]

Il peso dell’annotazione $h_j$ è

\[
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k=1}^{T_x}\exp(e_{ik})}, \tag{6}
\]

dove

\[
e_{ij}=a(s_{i-1},h_j)
\]

è il modello di allineamento: assegna un punteggio a quanto bene le informazioni attorno alla posizione sorgente $j$ corrispondono a ciò che serve per produrre la parola obiettivo alla posizione $i$. Il punteggio dipende dallo stato del decoder $s_{i-1}$, cioè quello precedente alla generazione di $y_i$, e dall’annotazione sorgente $h_j$.

Il modello di allineamento $a$ è parametrizzato da una rete neurale feed-forward e addestrato insieme agli altri componenti. L’allineamento non è trattato come variabile latente: il modello calcola direttamente un allineamento morbido, attraverso cui può essere retropropagato il gradiente della funzione di costo. Lo stesso gradiente addestra quindi sia il modello di allineamento sia l’intero modello di traduzione.

La somma pesata può essere interpretata come l’annotazione attesa rispetto ai possibili allineamenti. Se $\alpha_{ij}$ è la probabilità che la parola obiettivo $y_i$ sia allineata alla parola sorgente $x_j$, allora $c_i$ è la media pesata delle annotazioni sorgente secondo quelle probabilità.

Il peso $\alpha_{ij}$, o il punteggio associato $e_{ij}$, misura quanto l’annotazione $h_j$ sia importante, dato lo stato precedente $s_{i-1}$, per calcolare il nuovo stato e generare $y_i$. Intuitivamente, il decoder dispone così di un meccanismo di **attenzione**: decide a quali parti della frase sorgente prestare attenzione. L’encoder non deve più comprimere tutta la frase in un vettore fisso; l’informazione può restare distribuita nelle annotazioni ed essere recuperata selettivamente dal decoder.

**Figura 1.** Schema del modello mentre genera la parola obiettivo $y_t$. I pesi $\alpha_{t,j}$ collegano lo stato del decoder alle annotazioni $h_j$ delle parole sorgente; la loro combinazione forma il contesto usato per predire la parola successiva.

### 3.2 Encoder: RNN bidirezionale per annotare la sequenza

Una RNN ordinaria legge la sequenza dall’inizio alla fine. In questo caso, però, vogliamo che l’annotazione di ogni parola riassuma sia le parole precedenti sia quelle successive. Usiamo quindi una RNN bidirezionale (BiRNN), già impiegata con successo nel riconoscimento vocale.

Una BiRNN contiene una RNN in avanti, che legge da $x_1$ a $x_{T_x}$ e produce gli stati $\overrightarrow h_1,\ldots,\overrightarrow h_{T_x}$, e una RNN all’indietro, che legge da $x_{T_x}$ a $x_1$ e produce $\overleftarrow h_1,\ldots,\overleftarrow h_{T_x}$. L’annotazione della parola sorgente $x_j$ è la concatenazione dei due stati:

\[
h_j=\begin{bmatrix}\overrightarrow h_j\\\overleftarrow h_j\end{bmatrix}.
\]

In questo modo $h_j$ contiene una sintesi sia del contesto precedente sia di quello successivo. Poiché le RNN tendono a rappresentare meglio gli input più recenti, l’annotazione si concentra soprattutto sulle parole vicine a $x_j$. La sequenza di annotazioni viene poi usata dal modello di allineamento e dal decoder per calcolare ciascun contesto $c_i$.

## 4. Impostazione degli esperimenti

Valutiamo l’approccio nella traduzione dall’inglese al francese, usando i corpora paralleli del WMT 2014 forniti da ACL. Come confronto includiamo l’encoder-decoder ricorrente proposto da Cho et al. (2014a), addestrato con la stessa procedura e sugli stessi dati.

### 4.1 Dataset

WMT 2014 comprende corpora inglese-francese paralleli: Europarl (61 milioni di parole), News Commentary (5,5 milioni), Nazioni Unite (421 milioni) e due corpora raccolti dal web (90 e 272,5 milioni), per un totale di 850 milioni di parole. Seguendo Cho et al. (2014a), il corpus combinato viene ridotto a 348 milioni di parole con il metodo di selezione dei dati di Axelrod et al. (2011). Non viene usato altro testo monolingue, anche se un corpus monolingue più ampio avrebbe potuto essere impiegato per pre-addestrare l’encoder.

News-test-2012 e news-test-2013 vengono concatenati per formare il set di sviluppo. La valutazione usa news-test-2014, composto da 3.003 frasi non presenti nei dati di training. Dopo la tokenizzazione standard, per ogni lingua si mantiene una lista di 30.000 parole più frequenti; le parole fuori dalla lista vengono sostituite dal token speciale `[UNK]`. Non si applicano altre trasformazioni particolari, come conversione in minuscolo o stemming.

### 4.2 Modelli

Si addestrano due famiglie: l’RNN Encoder-Decoder di Cho et al. (RNNencdec) e il modello proposto (RNNsearch). Ciascun modello viene addestrato due volte: una con frasi lunghe al massimo 30 parole e una con frasi lunghe al massimo 50 parole; i modelli sono denominati rispettivamente RNNencdec-30/RNNsearch-30 e RNNencdec-50/RNNsearch-50.

L’encoder e il decoder di RNNencdec hanno ciascuno 1.000 unità nascoste. L’encoder di RNNsearch usa due RNN, in avanti e all’indietro, ciascuna con 1.000 unità; il decoder ne ha altre 1.000. Entrambi usano una rete multilivello con un singolo strato nascosto maxout per calcolare la probabilità condizionata di ogni parola obiettivo.

L’addestramento usa SGD a mini-batch insieme ad Adadelta; ogni aggiornamento è calcolato su 80 frasi. Ciascun modello viene addestrato per circa cinque giorni. Una volta addestrato, il modello usa beam search per trovare una traduzione che approssimi la massimizzazione della probabilità condizionata.

## 5. Risultati

### 5.1 Risultati quantitativi

La tabella riporta i punteggi BLEU sul test set. “Tutte” include tutte le frasi; “senza UNK” considera solo le frasi e le traduzioni di riferimento prive di parole sconosciute. Per quest’ultima valutazione si impedisce ai modelli di generare `[UNK]`.

| Modello | BLEU, tutte le frasi | BLEU, senza UNK |
|---|---:|---:|
| RNNencdec-30 | 13,93 | 21,50 |
| RNNsearch-30 | 24,19 | 31,44 |
| RNNencdec-50 | 17,82 | 26,75 |
| RNNsearch-50 | 26,71 | 34,16 |
| RNNsearch-50* | 28,45 | 36,15 |
| Moses, phrase-based | 33,30 | 35,63 |

RNNsearch supera RNNencdec in tutti i confronti. Se si considerano solo le frasi senza parole sconosciute, RNNsearch raggiunge o supera il sistema phrase-based Moses. È un risultato importante anche perché Moses usa, oltre ai corpora paralleli, un corpus monolingue separato da 418 milioni di parole. RNNsearch-50* è stato addestrato più a lungo, fino a quando le prestazioni sul set di sviluppo hanno smesso di migliorare.

Una delle motivazioni dell’approccio era il vettore di contesto a lunghezza fissa dell’encoder-decoder. I risultati mostrano che le prestazioni di RNNencdec calano nettamente con l’aumentare della lunghezza delle frasi. RNNsearch-30 e RNNsearch-50 sono molto più robuste; in particolare RNNsearch-50 non mostra un peggioramento anche per frasi di almeno 50 parole. RNNsearch-30 supera persino RNNencdec-50.

**Figura 2.** Punteggio BLEU delle traduzioni in funzione della lunghezza della frase, sul test completo, che include parole sconosciute per i modelli. Il calo all’aumentare della lunghezza è marcato per RNNencdec e molto più contenuto per RNNsearch.

### 5.2 Analisi qualitativa

#### 5.2.1 Allineamento

Il modello permette di ispezionare intuitivamente gli allineamenti morbidi tra le parole della traduzione e quelle della frase sorgente visualizzando i pesi $\alpha_{ij}$. Ogni riga della matrice mostra quali annotazioni sorgente hanno contribuito alla generazione di una parola obiettivo. Gli allineamenti inglese-francese sono in larga parte monotoni, con pesi elevati lungo la diagonale, ma si osservano anche riordinamenti non monotoni. Per esempio, aggettivi e nomi hanno spesso ordini diversi nelle due lingue. Nel sintagma *European Economic Area* il modello allinea correttamente *zone* ad *Area*, saltando *European* e *Economic*, e poi torna indietro per completare la traduzione francese.

Il vantaggio dell’allineamento morbido rispetto a quello rigido emerge anche nel caso di *the man* tradotto come *l’homme*. Un allineamento rigido potrebbe associare *the* a *l’* e *man* a *homme*, ma per scegliere la forma francese corretta dell’articolo bisogna considerare anche la parola che segue *the*. L’allineamento morbido consente al modello di guardare contemporaneamente entrambe le parole e di produrre correttamente *l’*. Gestisce inoltre naturalmente frasi sorgente e obiettivo con lunghezze diverse, senza dover associare alcune parole a un elemento NULL.

**Figura 3.** Quattro esempi di allineamento prodotti da RNNsearch-50. Gli assi rappresentano le parole inglesi sorgente e quelle francesi generate; la tonalità di ciascun elemento indica il peso $\alpha_{ij}$ dell’annotazione sorgente nella predizione della parola obiettivo.

#### 5.2.2 Frasi lunghe

RNNsearch traduce le frasi lunghe meglio del modello convenzionale, probabilmente perché non deve comprimere perfettamente tutta la frase in un vettore fisso, ma soltanto codificare accuratamente le parti rilevanti per la parola che sta generando.

Nel paper, la frase “An admitting privilege is the right of a doctor to admit a patient to a hospital or a medical centre to carry out a diagnosis or a procedure, based on his status as a health care worker at a hospital” viene tradotta male da RNNencdec-50 dopo la parte “a medical centre”: il modello perde il significato di “based on his status as a health care worker at a hospital” e lo sostituisce con “based on his state of health”. RNNsearch-50 conserva invece il senso completo, senza omettere dettagli.

Un secondo esempio riguarda una frase sulle iniziative Disney per estendere la durata delle proprie serie e costruire nuovi rapporti con il pubblico tramite piattaforme digitali. RNNencdec-50 devia dal significato dopo circa 30 parole e commette errori basilari, fra cui la mancanza della virgoletta di chiusura. RNNsearch-50 produce una traduzione francese corretta. Gli esempi qualitativi, insieme ai risultati numerici, confermano che RNNsearch gestisce le frasi lunghe in modo più affidabile.

## 6. Lavori correlati

### 6.1 Apprendere ad allineare

Graves (2013) aveva proposto un approccio simile per allineare simboli d’uscita e d’ingresso nel compito di generazione della scrittura a mano. Usava una miscela di kernel gaussiani per assegnare pesi alle annotazioni; posizione, ampiezza e coefficiente di ciascun kernel venivano predetti da un modello di allineamento. L’allineamento era vincolato a muoversi monotonamente in avanti. Nella traduzione automatica, dove spesso servono riordinamenti anche a lunga distanza, tale vincolo è limitante.

Il nostro metodo calcola invece il peso di ogni parola sorgente per ogni parola obiettivo. Questo comporta più calcolo, ma non è un problema grave per la traduzione, in cui la maggior parte delle frasi contiene 15–40 parole; potrebbe limitare l’applicabilità ad altri compiti.

### 6.2 Reti neurali per la traduzione automatica

Da quando Bengio et al. (2003) introdussero un language model neurale che calcola la probabilità di una parola date quelle precedenti, le reti neurali sono state usate ampiamente nella traduzione. Il loro ruolo era però spesso limitato a fornire una feature aggiuntiva a un sistema statistico esistente o a riordinare traduzioni candidate. Per esempio, reti feed-forward assegnavano punteggi a coppie di frasi, mentre i language model neurali ricalcolavano i punteggi di una lista di traduzioni generate da un altro sistema.

Questi approcci miglioravano i sistemi esistenti, ma qui perseguiamo un obiettivo più ambizioso: progettare un sistema di traduzione completamente nuovo basato su reti neurali. Il modello lavora autonomamente e genera direttamente la traduzione dalla frase sorgente, invece di essere un componente aggiuntivo di un sistema tradizionale.

## 7. Conclusione

L’approccio encoder-decoder convenzionale codifica l’intera frase in un vettore a lunghezza fissa, dal quale viene decodificata la traduzione. Sulla base di studi precedenti, ipotizziamo che questo vettore di contesto fisso renda difficile tradurre frasi lunghe.

Proponiamo un’architettura che estende l’encoder-decoder permettendo al modello di cercare in modo morbido, per ogni parola generata, le parole sorgente pertinenti o le loro annotazioni calcolate dall’encoder. Il modello non deve più comprimere la frase intera in un vettore fisso e può concentrarsi sull’informazione utile alla parola successiva. Questo migliora notevolmente la capacità di tradurre frasi lunghe. Tutti i componenti, incluso il meccanismo di allineamento, vengono addestrati congiuntamente per aumentare la probabilità delle traduzioni corrette.

Sul compito inglese-francese, RNNsearch supera nettamente l’encoder-decoder convenzionale a tutte le lunghezze ed è più robusto alla lunghezza della frase sorgente. L’analisi qualitativa mostra che il modello allinea correttamente ogni parola obiettivo alle parole o annotazioni sorgente pertinenti. Inoltre raggiunge prestazioni paragonabili al sistema statistico phrase-based allora allo stato dell’arte, un risultato notevole per una famiglia di modelli proposta da poco.

Una sfida futura è gestire meglio le parole rare o fuori vocabolario, condizione necessaria per un impiego più ampio e per eguagliare i sistemi di traduzione migliori in tutti i contesti.

## Ringraziamenti

Gli autori ringraziano gli sviluppatori di Theano. Riconoscono il sostegno alla ricerca e alle risorse di calcolo di NSERC, Calcul Québec, Compute Canada, Canada Research Chairs e CIFAR. Bahdanau ringrazia Planet Intelligent Systems GmbH. Ringraziano inoltre Felix Hill, Bart van Merriënboer, Jean Pouget-Abadie, Coline Devin e Tae-Ho Kim.

## Appendice A. Architettura del modello

### A.1 Scelte architetturali

La struttura proposta nella sezione 3 è un quadro generale: si possono scegliere liberamente, per esempio, le funzioni di attivazione delle RNN e il modello di allineamento. Qui sono descritte le scelte usate negli esperimenti.

#### A.1.1 Rete neurale ricorrente

Come unità ricorrente si usa l’unità nascosta con gate proposta da Cho et al. (2014a), alternativa alle unità semplici basate su tanh elemento per elemento. È simile a una LSTM per la capacità di modellare dipendenze a lungo termine: nel grafo computazionale esistono percorsi in cui il prodotto delle derivate è vicino a 1, così il gradiente può propagarsi all’indietro attenuando il problema del gradiente evanescente. Si potrebbero usare anche unità LSTM.

Per un decoder con $n$ unità nascoste, il nuovo stato è

\[
s_i=(1-z_i)\circ s_{i-1}+z_i\circ\tilde{s}_i,
\]

dove $\circ$ è il prodotto elemento per elemento e $z_i$ è il gate di aggiornamento. Lo stato proposto è

\[
\tilde{s}_i=\tanh\left(We(y_{i-1})+U[r_i\circ s_{i-1}]+Cc_i\right),
\]

dove $e(y_{i-1})\in\mathbb{R}^m$ è l’embedding della parola precedente e $r_i$ è il gate di reset. Se la parola è rappresentata con un vettore one-hot, il suo embedding corrisponde a una colonna della matrice di embedding $E\in\mathbb{R}^{m\times K}$. Per semplicità, le equazioni omettono quando possibile i termini di bias.

I gate di aggiornamento decidono quanto ciascuna unità nascosta debba conservare l’attivazione precedente; i gate di reset controllano quali informazioni dello stato precedente usare. Sono calcolati così:

\[
z_i=\sigma(W_z e(y_{i-1})+U_zs_{i-1}+C_zc_i),
\]
\[
r_i=\sigma(W_r e(y_{i-1})+U_rs_{i-1}+C_rc_i),
\]

dove $\sigma$ è la sigmoide logistica.

La probabilità d’uscita del decoder è calcolata con una funzione multilivello: si usa un singolo strato nascosto di unità maxout e una softmax per normalizzare le probabilità delle parole.

#### A.1.2 Modello di allineamento

Il modello di allineamento deve essere valutato $T_xT_y$ volte per ogni coppia di frasi. Per contenere il costo si usa un percettrone multistrato a singolo strato:

\[
a(s_{i-1},h_j)=v_a^\top\tanh(W_as_{i-1}+U_ah_j),
\]

dove $W_a\in\mathbb{R}^{n'\times n}$, $U_a\in\mathbb{R}^{n'\times 2n}$ e $v_a\in\mathbb{R}^{n'}$. Poiché $U_ah_j$ non dipende da $i$, può essere precalcolato per ridurre il costo computazionale.

### A.2 Descrizione dettagliata

#### A.2.1 Encoder

L’input è una frase sorgente di vettori one-hot $x=(x_1,\ldots,x_{T_x})$, con $x_i\in\mathbb{R}^{K_x}$; l’output è la frase tradotta $y=(y_1,\ldots,y_{T_y})$, con $y_i\in\mathbb{R}^{K_y}$. $K_x$ e $K_y$ sono le dimensioni dei vocabolari sorgente e obiettivo.

Gli stati in avanti della BiRNN sono calcolati con l’unità gated appena descritta, applicata alla parola $x_i$ e allo stato precedente. Gli stati all’indietro si calcolano analogamente, leggendo la frase in ordine inverso. La matrice di embedding delle parole $E\in\mathbb{R}^{m\times K_x}$ è condivisa fra RNN in avanti e all’indietro; le matrici dei pesi ricorrenti non sono condivise. L’annotazione $h_i$ è la concatenazione dei due stati direzionali, di dimensione $2n$.

#### A.2.2 Decoder

Dato lo stato del decoder $s_{i-1}$, il contesto $c_i$ e l’ultima parola generata $y_{i-1}$, il decoder aggiorna il proprio stato con la stessa unità gated:

\[
s_i=(1-z_i)\circ s_{i-1}+z_i\circ\tilde{s}_i,
\]
\[
\tilde{s}_i=\tanh(WEy_{i-1}+U[r_i\circ s_{i-1}]+Cc_i),
\]
\[
z_i=\sigma(W_zEy_{i-1}+U_zs_{i-1}+C_zc_i),\qquad
r_i=\sigma(W_rEy_{i-1}+U_rs_{i-1}+C_rc_i).
\]

L’embedding $E$ appartiene al vocabolario obiettivo. Le matrici $C,C_z,C_r$ combinano il contesto, mentre $W$ e le matrici associate agli stati e agli embedding apprendono le trasformazioni del decoder. Lo stato iniziale è ottenuto dall’ultimo stato dell’encoder che legge all’indietro:

\[
s_0=\tanh(W_s\overleftarrow h_1).
\]

A ogni passo il contesto viene ricalcolato:

\[
c_i=\sum_{j=1}^{T_x}\alpha_{ij}h_j,
\quad \alpha_{ij}=\frac{\exp(e_{ij})}{\sum_k\exp(e_{ik})},
\quad e_{ij}=v_a^\top\tanh(W_as_{i-1}+U_ah_j).
\]

Se il contesto viene fissato all’ultimo stato dell’encoder in avanti, il modello si riduce all’RNN Encoder-Decoder di Cho et al. La distribuzione della parola obiettivo è prodotta da un livello di uscita profondo: una trasformazione combina stato del decoder, parola precedente e contesto; uno strato maxout genera le attivazioni finali, poi una softmax produce la probabilità sulle parole del vocabolario.

#### A.2.3 Dimensioni del modello

In tutti i modelli, lo strato nascosto ha dimensione $n=1000$, gli embedding delle parole dimensione $m=620$, lo strato nascosto maxout dimensione $l=500$ e il modello di allineamento usa $n'=1000$ unità nascoste.

## Appendice B. Procedura di training

### B.1 Inizializzazione dei parametri

Le matrici ricorrenti $U,U_z,U_r$ e le corrispondenti matrici dell’encoder bidirezionale sono inizializzate con matrici ortogonali casuali. Gli elementi di $W_a$ e $U_a$ sono estratti da una distribuzione gaussiana con media 0 e varianza $0,001^2$. Gli elementi di $v_a$ e i vettori di bias sono inizializzati a zero. Le altre matrici dei pesi sono inizializzate con una gaussiana di media 0 e varianza $0,01^2$.

### B.2 Addestramento

Si usa la discesa stocastica del gradiente (SGD). Adadelta adatta automaticamente il learning rate di ciascun parametro, con $\epsilon=10^{-6}$ e $\rho=0,95$. La norma L2 del gradiente della funzione di costo viene limitata esplicitamente a 1 quando supera tale soglia. Ogni aggiornamento SGD usa un mini-batch di 80 frasi.

Il tempo richiesto da un aggiornamento è proporzionale alla lunghezza della frase più lunga del mini-batch. Per ridurre il calcolo sprecato, ogni 20 aggiornamenti si prelevano 1.600 coppie di frasi, le si ordina per lunghezza e le si divide in 20 mini-batch. I dati vengono mescolati una volta prima del training e poi attraversati secondo questa procedura.

Una tabella del paper riporta aggiornamenti, epoche, ore di training, GPU e negative log-likelihood (NLL) per i modelli RNNenc e RNNsearch. Un aggiornamento corrisponde a una modifica dei parametri usando un mini-batch; un’epoca è un passaggio sull’intero training set. La NLL è la media dei logaritmi delle probabilità condizionate delle frasi, sul training o sul development set. Le frasi hanno lunghezze diverse.

| Modello | Aggiornamenti ($\times10^5$) | Epoche | Ore | GPU | NLL training | NLL sviluppo |
|---|---:|---:|---:|---|---:|---:|
| RNNenc-30 | 8,46 | 6,4 | 109 | TITAN Black | 28,1 | 53,0 |
| RNNenc-50 | 6,00 | 4,5 | 108 | Quadro K-6000 | 44,0 | 43,6 |
| RNNsearch-30 | 4,71 | 3,6 | 113 | TITAN Black | 26,7 | 47,2 |
| RNNsearch-50 | 2,88 | 2,2 | 111 | Quadro K-6000 | 40,7 | 38,1 |
| RNNsearch-50* | 6,67 | 5,0 | 252 | Quadro K-6000 | 36,7 | 35,2 |

## Appendice C. Traduzioni di frasi lunghe

Il paper confronta, su tre frasi lunghe del test set, la traduzione di riferimento con quelle prodotte da RNNenc-50, RNNsearch-50 e Google Translate. Conserviamo le frasi originali e le traduzioni francesi, che sono i dati messi a confronto; aggiungiamo una resa italiana della frase sorgente per agevolarne la lettura.

### Esempio 1

**Sorgente:** “An admitting privilege is the right of a doctor to admit a patient to a hospital or a medical centre to carry out a diagnosis or a procedure, based on his status as a health care worker at a hospital.”

**Resa italiana:** Il privilegio di ammissione è il diritto di un medico di ricoverare un paziente in un ospedale o in un centro medico per effettuare una diagnosi o una procedura, in virtù del suo status di operatore sanitario presso un ospedale.

**Riferimento (francese):** Le privilège d’admission est le droit d’un médecin, en vertu de son statut de membre soignant d’un hôpital, d’admettre un patient dans un hôpital ou un centre médical afin d’y délivrer un diagnostic ou un traitement.

**RNNenc-50:** Un privilège d’admission est le droit d’un médecin de reconnaître un patient à l’hôpital ou un centre médical d’un diagnostic ou de prendre un diagnostic en fonction de son état de santé.

**RNNsearch-50:** Un privilège d’admission est le droit d’un médecin d’admettre un patient à un hôpital ou un centre médical pour effectuer un diagnostic ou une procédure, selon son statut de travailleur des soins de santé à l’hôpital.

**Google Translate:** Un privilège admettre est le droit d’un médecin d’admettre un patient dans un hôpital ou un centre médical pour effectuer un diagnostic ou une procédure, fondée sur sa situation en tant que travailleur de soins de santé dans un hôpital.

### Esempio 2

**Sorgente:** “This kind of experience is part of Disney’s efforts to ‘extend the lifetime of its series and build new relationships with audiences via digital platforms that are becoming ever more important,’ he added.”

**Resa italiana:** “Questo tipo di esperienza fa parte degli sforzi di Disney per ‘prolungare la vita delle sue serie e costruire nuovi rapporti con il pubblico tramite piattaforme digitali sempre più importanti’, ha aggiunto.”

**Riferimento (francese):** Ce type d’expérience entre dans le cadre des efforts de Disney pour “étendre la durée de vie de ses séries et construire de nouvelles relations avec son public grâce à des plateformes numériques qui sont de plus en plus importantes”, a-t-il ajouté.

**RNNenc-50:** Ce type d’expérience fait partie des initiatives du Disney pour “prolonger la durée de vie de ses nouvelles et de développer des liens avec les lecteurs numériques qui deviennent plus complexes.

**RNNsearch-50:** Ce genre d’expérience fait partie des efforts de Disney pour “prolonger la durée de vie de ses séries et créer de nouvelles relations avec des publics via des plateformes numériques de plus en plus importantes”, a-t-il ajouté.

**Google Translate:** Ce genre d’expérience fait partie des efforts de Disney à “étendre la durée de vie de sa série et construire de nouvelles relations avec le public par le biais des plates-formes numériques qui deviennent de plus en plus important”, a-t-il ajouté.

### Esempio 3

**Sorgente:** “In a press conference on Thursday, Mr Blair stated that there was nothing in this video that might constitute a ‘reasonable motive’ that could lead to criminal charges being brought against the mayor.”

**Resa italiana:** Durante una conferenza stampa giovedì, il signor Blair ha dichiarato che nel video non c’era nulla che potesse costituire un “motivo ragionevole” per avviare un procedimento penale contro il sindaco.

**Riferimento (francese):** En conférence de presse, jeudi, M. Blair a affirmé qu’il n’y avait rien dans cette vidéo qui puisse constituer des “motifs raisonnables” pouvant mener au dépôt d’une accusation criminelle contre le maire.

**RNNenc-50:** Lors de la conférence de presse de jeudi, M. Blair a dit qu’il n’y avait rien dans cette vidéo qui pourrait constituer une “motivation raisonnable” pouvant entraîner des accusations criminelles portées contre le maire.

**RNNsearch-50:** Lors d’une conférence de presse jeudi, M. Blair a déclaré qu’il n’y avait rien dans cette vidéo qui pourrait constituer un “motif raisonnable” qui pourrait conduire à des accusations criminelles contre le maire.

**Google Translate:** Lors d’une conférence de presse jeudi, M. Blair a déclaré qu’il n’y avait rien dans cette vidéo qui pourrait constituer un “motif raisonnable” qui pourrait mener à des accusations criminelles portées contre le maire.

La tabella originale mostra che RNNsearch-50 conserva più fedelmente il significato delle frasi lunghe; RNNenc-50 tende invece a deviare dopo aver generato una sequenza considerevole di parole.

## Bibliografia

I riferimenti bibliografici sono lasciati in inglese per preservare titoli, nomi e dati editoriali. L’elenco completo è nel [PDF originale](https://arxiv.org/pdf/1409.0473).
