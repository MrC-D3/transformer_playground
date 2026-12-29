# Recurrent Neural Network Grammars

## Traduzione italiana

**Autori:** Chris Dyer, Adhiguna Kuncoro, Miguel Ballesteros e Noah A. Smith

**Pubblicazione:** Proceedings of NAACL-HLT 2016, pp. 199–209, San Diego, 12–17 giugno 2016.

**Fonte:** [ACL Anthology, N16-1024](https://aclanthology.org/N16-1024/).

**Licenza:** Creative Commons Attribution 4.0 International (CC BY 4.0). Questa è una traduzione italiana del paper; formule e risultati sono mantenuti, mentre il testo è stato tradotto. La bibliografia è lasciata in inglese per preservare i riferimenti.

## Abstract

Introduciamo le grammatiche neurali ricorrenti (*Recurrent Neural Network Grammars*, RNNG), modelli probabilistici delle frasi dotati di una struttura esplicita di costituenti. Presentiamo procedure d’inferenza efficienti che ne consentono l’uso sia per il parsing sia per la modellazione del linguaggio. Gli esperimenti mostrano che il modello ottiene risultati di parsing in inglese migliori di quelli di qualsiasi singolo modello generativo supervisionato pubblicato in precedenza, e risultati di modellazione del linguaggio migliori di quelli delle reti neurali ricorrenti sequenziali allo stato dell’arte, in inglese e in cinese.

## 1. Introduzione

Le reti neurali ricorrenti sequenziali (RNN) sono modelli sorprendentemente efficaci del linguaggio naturale. Negli ultimi anni, le RNN hanno permesso di migliorare in modo sostanziale risultati consolidati nella modellazione del linguaggio; sono state inoltre usate in compiti condizionati, come la traduzione automatica, la generazione di didascalie per immagini e la generazione di dialoghi.

Nonostante questi risultati, un modello puramente sequenziale non sembra, a priori, la scelta più naturale per il linguaggio: le relazioni tra le parole sono organizzate in larga parte da strutture annidate e latenti, non soltanto dall’ordine superficiale delle parole.

Introduciamo le RNNG, un nuovo modello probabilistico generativo di frasi che rappresenta esplicitamente le relazioni gerarchiche e annidate tra parole e sintagmi. Il modello segue un processo sintattico ricorsivo simile alla generazione di una grammatica context-free, ma le decisioni sono parametrizzate da RNN che tengono conto dell’intera storia della derivazione sintattica. In questo modo si allentano notevolmente le assunzioni d’indipendenza delle grammatiche context-free tradizionali.

Il lavoro si basa su una variante top-down del parsing a transizioni. Presentiamo due versioni dell’algoritmo: una per il parsing, che trasforma una frase osservata in un albero, e una per la generazione. Diversi modelli neurali precedenti per la generazione sintattica usavano operazioni di parsing shift-reduce o left-corner, prevalentemente bottom-up. Queste costruzioni facilitano l’inferenza, ma limitano l’uso dell’informazione grammaticale top-down, utile per la generazione. Le RNNG mantengono la comodità algoritmica dei parser a transizioni, aggiungendo informazione sintattica dall’alto verso il basso, dalla radice alle parole.

Lo stesso insieme di transizioni permette anche un modello discriminativo: le sequenze di azioni sono condizionate dall’intera frase d’ingresso e dalla struttura sintattica costruita passo dopo passo. Una predizione greedy produce un parser deterministico a tempo lineare, se si impone un limite superiore al numero di azioni eseguite tra due parole consecutive. A differenza dei parser shift-reduce, l’algoritmo può generare direttamente alberi arbitrari, senza richiedere che siano binarizzati. Il modello discriminativo consente inoltre di campionare alberi sintattici tramite campionamento degli antenati; usiamo questa proprietà per affrontare un’altra difficoltà pratica delle RNNG: approssimare la probabilità marginale e l’albero MAP del modello generativo.

Gli esperimenti mostrano che le RNNG funzionano sia per il language modeling sia per il parsing. Il modello generativo ottiene i migliori risultati di parsing pubblicati per un singolo modello generativo supervisionato e perplessità migliori dei modelli linguistici LSTM sequenziali allo stato dell’arte. È inoltre sorprendente — ma coerente con risultati precedenti — che il parsing generativo superi nettamente quello discriminativo.

## 2. Grammatiche neurali ricorrenti

Formalmente, una RNNG è una terna $(N,\Sigma,\Theta)$: $N$ è un insieme finito di simboli non terminali; $\Sigma$ è un insieme finito di simboli terminali, disgiunto da $N$; $\Theta$ è l’insieme dei parametri della rete neurale. La grammatica non elenca esplicitamente regole di riscrittura: tali regole sono determinate implicitamente dai parametri. L’algoritmo che genera alberi e stringhe è definito mediante transizioni; le sezioni successive specificano come i parametri rendono stocastico l’algoritmo e definiscono una distribuzione su coppie di alberi e frasi.

## 3. Parsing e generazione top-down

Le RNNG si basano su un algoritmo top-down che mantiene una pila (*stack*) di costituenti sintattici non ancora completati. Per mostrare il legame con i più familiari algoritmi bottom-up shift-reduce, presentiamo prima la versione di parsing e poi le modifiche necessarie per trasformarla in un generatore.

### 3.1 Transizioni del parser

Il parser trasforma una sequenza di parole $x$ in un albero sintattico $y$ usando due strutture: una pila $S$ e un buffer d’ingresso $B$. All’inizio la pila è vuota e il buffer contiene tutte le parole non ancora elaborate. Il buffer contiene i terminali da leggere; la pila può contenere terminali, non terminali aperti e costituenti già completati. A ogni passo un classificatore sceglie un’operazione in base allo stato corrente di pila e buffer:

- **NT(X)** inserisce in cima alla pila un non terminale aperto $X$, rappresentato per esempio come `(VP`. Indica un costituente i cui figli non sono ancora stati tutti costruiti. Operazioni REDUCE successive lo chiuderanno.
- **SHIFT** rimuove la parola $x$ in testa al buffer e la sposta in cima alla pila.
- **REDUCE** rimuove dalla pila, uno alla volta, i sottoalberi completati o i terminali fino a incontrare il non terminale aperto più recente. Rimuove anche quel non terminale e lo usa come etichetta di un nuovo costituente, i cui figli sono gli elementi appena rimossi. Il nuovo costituente completo viene poi inserito nella pila come un singolo elemento. Una sola REDUCE può quindi creare un costituente con un numero arbitrario di figli.

Il parsing termina quando il buffer è vuoto e nella pila rimane un unico costituente completo. In questo lavoro non vengono modellati i simboli preterminali, cioè le etichette di parte del discorso (POS): ometterli riduce il numero di transizioni e di tipi di azione, quindi il tempo di calcolo; inoltre le metriche standard di parsing non valutano la predizione dei preterminali.

Le transizioni sono vicine alle operazioni dell’algoritmo di Earley: anche Earley introduce non terminali con PREDICT e li completa dopo aver consumato terminali con SCAN. Sono inoltre collegate agli alberi di parsing linearizzati e alle decomposizioni top-down, da sinistra a destra, usate in precedenti modelli generativi. Un altro collegamento è con il parsing LL(*), che usa un lookahead non limitato, rappresentato in modo compatto da un automa a stati finiti, per distinguere le alternative; qui il lookahead è invece codificato da una RNN.

Per garantire che il parser produca soltanto alberi ben formati, le azioni ammissibili dipendono dallo stato $(B,S,n)$, dove $n$ è il numero di non terminali aperti nella pila:

- NT(X) è ammessa solo se il buffer non è vuoto e $n<100$;
- SHIFT è ammessa solo se il buffer non è vuoto e $n\geq 1$;
- REDUCE è ammessa solo se in cima alla pila non c’è un non terminale aperto;
- REDUCE è ammessa solo se $n\geq2$ oppure il buffer è vuoto.

Indichiamo con $A_D(B,S,n)$ l’insieme delle transizioni valide per il parser. Il limite $n<100$ è necessario perché, ammettendo produzioni unarie, una frase finita può avere infiniti alberi sintattici validi con catene di non terminali arbitrariamente lunghe. Il limite impedisce al classificatore di produrne quantità eccessive.

### 3.2 Transizioni del generatore

Con modifiche minime, l’algoritmo di parsing diventa un generatore stocastico di alberi e parole. Non c’è più un buffer d’ingresso di parole da consumare: si tiene invece traccia della sequenza già generata $T$. L’azione SHIFT viene sostituita da **GEN(x)**, che genera il terminale $x\in\Sigma$ e lo aggiunge sia in cima alla pila sia alla sequenza d’uscita. A ogni passo, l’azione è estratta da una distribuzione condizionata che dipende dallo stato corrente.

La generazione termina quando sulla pila rimane un unico costituente completo. Le transizioni valide, indicate con $A_G(T,S,n)$, sono soggette a vincoli leggermente diversi:

- GEN(x) è ammessa solo se $n\geq1$;
- REDUCE è ammessa solo se in cima alla pila non c’è un non terminale aperto e $n\geq1$.

Questa procedura è simile alla costruzione di un automa a pila top-down di Abney e colleghi, ma non impone che gli alberi siano in forma normale di Chomsky.

### 3.3 Sequenze di transizioni associate agli alberi

Ogni albero di parsing può essere convertito in una sequenza di transizioni mediante una visita in profondità da sinistra a destra. Poiché questa visita è unica, a ogni albero corrisponde esattamente una sequenza di transizioni. Indichiamo con $a(x,y)$ la sequenza di azioni di generazione associata all’albero $y$ e alla frase $x$, e con $b(x,y)$ la corrispondente sequenza di azioni del parser.

### 3.4 Analisi del tempo di esecuzione

Assumendo che push e pop sulla pila richiedano tempo costante, il tempo è lineare nel numero di nodi dell’albero prodotto. Una singola REDUCE può richiedere molti pop, ma il numero totale di pop in un’intera esecuzione è lineare nel numero di elementi processati. Poiché il numero di nodi dell’albero non è limitato in funzione della sola lunghezza della frase, la complessità in funzione dell’input richiede ulteriori ipotesi. Con il vincolo adottato sulla profondità massima, il tempo è lineare.

### 3.5 Confronto con altri modelli

La procedura di generazione si distingue dai precedenti algoritmi a pila in due aspetti. Primo, costruisce alberi radicati dall’alto verso il basso, anziché dal basso verso l’alto. Secondo, le sue transizioni possono produrre direttamente alberi arbitrari, invece di presupporre alberi binarizzati, come avveniva in molti parser a transizioni precedenti.

## 4. Modello generativo

Le transizioni del generatore definiscono una distribuzione congiunta su alberi sintattici $y$ e frasi $x$. Il modello tratta la sequenza di azioni di generazione come una sequenza probabilistica:

\[
p(x,y)=\prod_{t=1}^{|a(x,y)|}p(a_t\mid a_{<t}).
\]

La probabilità della prossima azione è una softmax sulle azioni valide. Per ciascuna azione $a$ si calcola un punteggio lineare $r_a^\top u_t+b_a$; le azioni non ammesse dallo stato corrente non entrano nel denominatore della softmax. I vettori specifici delle azioni $r_a$ e i bias $b_a$ fanno parte dei parametri $\Theta$.

La rappresentazione dello stato $u_t$ combina tre strutture del generatore: la sequenza di terminali già prodotta $T_t$, rappresentata da $o_t$; la pila $S_t$, rappresentata da $s_t$; e la storia delle azioni $a_{<t}$, rappresentata da $h_t$:

\[
u_t=\tanh\bigl(W[o_t;s_t;h_t]+c\bigr),
\]

dove $W$ e $c$ sono parametri. Sequenza d’uscita, pila e storia crescono senza un limite prefissato e vengono codificate con reti ricorrenti. Per la sequenza d’uscita e la storia delle azioni basta una RNN standard, perché contengono simboli di alfabeti finiti e vengono soltanto estese in coda. La pila è più complessa: contiene oggetti strutturati (non terminali aperti, terminali e alberi completi) ed è modificata sia con push sia con pop. Per aggiornarne efficientemente la rappresentazione si usano **Stack-LSTM**.

### 4.1 Funzione di composizione sintattica

Quando viene eseguita REDUCE, il parser rimuove dalla pila una sequenza di sottoalberi o parole completati e li rende figli del non terminale aperto più recente, completando così il costituente. Per calcolare il vettore che rappresenta il nuovo sottoalbero, si usa una funzione di composizione basata su LSTM bidirezionali.

In entrambe le direzioni, il primo vettore elaborato è l’embedding dell’etichetta del costituente in costruzione (per esempio NP). Seguono gli embedding dei figli in ordine diretto o inverso. In questo modo l’etichetta informa ciascun LSTM sul tipo di elemento che deve cercare nei figli. Gli stati finali dei due LSTM vengono concatenati, trasformati con una mappa affine e una non linearità tanh, ottenendo l’embedding del sottoalbero. Poiché anche gli embedding dei figli interni sono calcolati in modo analogo, la composizione è una forma di rete neurale ricorsiva.

Le funzioni di composizione sintattica precedenti non erano adeguate allo scopo: alcune erano limitate ad alberi binari, mentre quelle capaci di gestire nodi con più figli sfruttavano poco l’informazione del non terminale, che qui è essenziale.

### 4.2 Generazione delle parole

Per ridurre il numero di alternative nella distribuzione delle azioni, la generazione di una parola avviene in due passaggi: prima il modello decide se generare una parola scegliendo l’azione GEN; poi sceglie la parola condizionatamente allo stato del parser. Per ridurre il costo della previsione nel vocabolario si usa una softmax fattorizzata per classi. Raggruppando le $|\Sigma|$ parole in circa $\sqrt{|\Sigma|}$ classi, il costo scende da $O(|\Sigma|)$ a circa $O(\sqrt{|\Sigma|})$. I gruppi sono ottenuti con il clustering agglomerativo greedy di Brown e colleghi.

### 4.3 Addestramento

I parametri del modello vengono appresi massimizzando la verosimiglianza di un corpus di alberi sintattici.

### 4.4 Modello discriminativo per il parsing

Si ottiene un parser discriminativo sostituendo, a ogni passo, l’embedding della sequenza di parole già generata $T_t$ con l’embedding del buffer d’ingresso $B_t$. Il modello viene addestrato massimizzando la verosimiglianza condizionata della sequenza di azioni data la frase.

## 5. Inferenza mediante importance sampling

Il modello generativo definisce la distribuzione congiunta $p(x,y)$ su frasi e alberi. Per usarlo come language model occorre calcolare la probabilità marginale della frase:

\[
p(x)=\sum_{y\in\mathcal{Y}(x)}p(x,y),
\]

dove $\mathcal{Y}(x)$ è l’insieme degli alberi possibili per $x$. Per usarlo come parser occorre invece trovare l’albero MAP, cioè quello che massimizza $p(x,y)$. Poiché le dipendenze tra azioni non sono limitate, risolvere esattamente entrambi i problemi è intrattabile.

Gli autori stimano queste quantità con una variante dell’**importance sampling**. Si usa una distribuzione proposta condizionata $q(y\mid x)$ che assegni probabilità positiva a ogni albero con probabilità positiva sotto $p$, da cui sia efficiente campionare e di cui si conoscano le probabilità. Il parser discriminativo addestrato condizionatamente alla frase soddisfa questi requisiti: si possono campionare le azioni in modo ancestrale e, poiché a ogni albero corrisponde una sola sequenza di azioni, il prodotto delle probabilità delle azioni è la probabilità condizionata dell’albero sotto $q$.

Il peso d’importanza è

\[
w(x,y)=\frac{p(x,y)}{q(y\mid x)}.
\]

Da ciò segue

\[
p(x)=\mathbb{E}_{y\sim q(y\mid x)}[w(x,y)]
\approx\frac1N\sum_{i=1}^{N}w(x,y^{(i)}),
\qquad y^{(i)}\sim q(y\mid x).
\]

Per stimare l’albero MAP si sceglie, fra gli alberi campionati, quello con probabilità congiunta $p(x,y)$ più alta.

## 6. Esperimenti

I due modelli vengono valutati come parser — quello discriminativo e quello generativo — e, solo per il modello generativo, come language model, in inglese e in cinese.

### Dati

Per l’inglese si usano le sezioni 2–21 del Penn Treebank come training, la sezione 24 per la validazione e la sezione 23 per il test. Le parole che compaiono una sola volta nel training e le parole sconosciute vengono trattate secondo le classi lessicali del Berkeley parser. Si mantengono le maiuscole e minuscole originali; i numeri non vengono normalizzati, salvo quelli che compaiono una sola volta. Per il cinese si usa il Penn Chinese Treebank 5.1: le sezioni 001–270 e 440–1151 per training, 301–325 per sviluppo e 271–300 per test. Le parole sconosciute cinesi appartengono a un’unica classe.

| Corpus | Suddivisione | Frasi | Token | Tipi di parola | Tipi sconosciuti |
|---|---|---:|---:|---:|---:|
| Penn Treebank | training | 39.831 | 950.012 | 23.815 | 49 |
| Penn Treebank | test | 2.416 | 56.684 | 6.823 | 42 |
| Penn Chinese Treebank | training | 50.734 | 1.184.532 | 31.358 | 1 |
| Penn Chinese Treebank | test | 348 | 8.008 | 1.637 | 1 |

### Modello e parametri di training

Il modello discriminativo usa dimensione nascosta 128 e LSTM a due strati; dimensioni maggiori peggioravano le prestazioni sul validation set. Il modello generativo usa dimensione 256 e LSTM a due strati. Il dropout ottimale è 0,2 per il modello discriminativo e 0,3 per quello generativo; anche il baseline linguistico LSTM sequenziale usa dropout 0,3. Il training usa SGD con learning rate 0,1. I parametri sono inizializzati secondo le raccomandazioni di Glorot e Bengio.

### Risultati di parsing in inglese

Sul test Penn Treebank §23, il parser discriminativo usa decoding greedy, invece del beam search usato da alcuni baseline shift-reduce. Per il parser generativo vengono estratti 100 campioni indipendenti dalla distribuzione del parser discriminativo, resa più piatta elevando le probabilità alla potenza $\alpha=0,8$ e rinormalizzandole; gli alberi vengono poi riordinati secondo il modello generativo.

| Modello | Tipo | F1 |
|---|---|---:|
| Henderson (2004) | discriminativo | 89,4 |
| Socher et al. (2013a) | discriminativo | 90,4 |
| Zhu et al. (2013) | discriminativo | 90,4 |
| Vinyals et al. (2015), solo WSJ | discriminativo | 90,5 |
| Petrov e Klein (2007) | generativo | 90,1 |
| Bod (2003) | generativo | 90,7 |
| Shindo et al. (2012), singolo | generativo | 91,1 |
| Shindo et al. (2012), ensemble | generativo | 92,4 |
| Zhu et al. (2013) | semi-supervisionato | 91,3 |
| McClosky et al. (2006) | semi-supervisionato | 92,1 |
| Vinyals et al. (2015), singolo | semi-supervisionato | 92,5 |
| Vinyals et al. (2015), ensemble | semi-supervisionato | 92,8 |
| RNNG, discriminativo $q(y\mid x)$ | discriminativo | 89,8 |
| RNNG, generativo $\hat p(y\mid x)$ | generativo | 92,4 |

### Risultati di parsing in cinese

Il parsing cinese usa la stessa metodologia dell’inglese e mostra lo stesso andamento.

| Modello | Tipo | F1 |
|---|---|---:|
| Zhu et al. (2013) | discriminativo | 82,6 |
| Wang et al. (2015) | discriminativo | 83,2 |
| Huang e Harper (2009) | discriminativo | 84,2 |
| Charniak (2000) | generativo | 80,8 |
| Bikel (2004) | generativo | 80,6 |
| Petrov e Klein (2007) | generativo | 83,3 |
| Zhu et al. (2013) | semi-supervisionato | 85,6 |
| Wang e Xue (2014) | semi-supervisionato | 86,3 |
| Wang et al. (2015) | semi-supervisionato | 86,6 |
| RNNG, discriminativo $q(y\mid x)$ | discriminativo | 80,7 |
| RNNG, generativo $\hat p(y\mid x)$ | generativo | 82,7 |

### Risultati di language modeling

Si riportano le perplessità per parola sul test, normalizzando i logaritmi per il numero di parole (escludendo il simbolo di fine frase), quindi invertendo il segno ed esponenziando.

| Modello | Perplessità test PTB | Perplessità test CTB |
|---|---:|---:|
| 5-grammi interpolati Kneser–Ney | 169,3 | 255,2 |
| Language model LSTM | 113,4 | 207,3 |
| RNNG | **102,4** | **171,9** |

## 7. Discussione

Gli esperimenti mostrano che il modello generativo è efficace sia come parser sia come language model. Gli autori attribuiscono il risultato a due caratteristiche: il modello allenta le tradizionali assunzioni d’indipendenza, come l’indipendenza context-free, e apprende rappresentazioni continue dei simboli insieme a modelli non lineari delle loro relazioni sintattiche.

Resta da spiegare perché il modello discriminativo, pur avendo più informazioni disponibili, ottenga risultati peggiori. Il parser discriminativo condiziona le decisioni sull’intera storia, sulla pila e sul buffer; il modello generativo usa soltanto la storia e la pila. Un contesto di condizionamento più ampio e non strutturato può essere più difficile da apprendere e offrire maggiori occasioni di overfitting. I risultati di Vinyals et al. sono coerenti con questa ipotesi: usando molti più dati tramite semi-supervisione, il loro modello discriminativo raggiunge risultati simili al generativo, mentre con gli stessi dati resta simile al parser discriminativo qui presentato. Gli autori concludono che, con pochi dati, i modelli generativi possono apprendere reti neurali in modo statisticamente più efficiente.

## 8. Lavori correlati

Il language model proposto combina due tradizioni: i language model ricorrenti e la modellazione sintattica del linguaggio. I primi usano RNN per rappresentare una storia di parole potenzialmente illimitata, da sinistra a destra. I modelli sintattici generano congiuntamente una struttura sintattica e una sequenza di parole.

Una parte della letteratura sui modelli sintattici ha privilegiato la generazione bottom-up degli alberi, spesso con varianti delle azioni shift-reduce. Il modello neurale di Henderson è particolarmente vicino al nostro: usa una storia non limitata in una rete neurale per parametrizzare il parsing generativo basato su un modello left-corner. Sono stati studiati anche language model basati soltanto sulle dipendenze e modelli che generano alberi top-down riscrivendo ricorsivamente i non terminali.

Le reti neurali di questo lavoro sono strutturate secondo la sintassi della frase generata. Architetture neurali strutturate sintatticamente erano già state esplorate per parsing discriminativo, analisi del sentiment e rappresentazione delle frasi; tuttavia, questi modelli erano discriminativi. Questo lavoro è il primo a usare modelli neurali strutturati sintatticamente per generare linguaggio. RNN sequenziali precedenti avevano mostrato di poter riconoscere linguaggi context-free e anche più complessi; qui il contributo è incorporare un bias induttivo context-free direttamente nella struttura del modello.

## 9. Prospettive

Le RNNG potrebbero essere combinate con un algoritmo d’inferenza basato su particle filter, anziché con l’importance sampling guidato dal parser discriminativo, ottenendo una marginalizzazione da sinistra a destra con complessità lineare attesa. Ciò ne favorirebbe l’uso come language model.

Un’altra possibilità è sostituire le architetture di generazione sequenziale usate in molti compiti di trasduzione neurale, nei quali si produce una frase condizionata a un input. Lavori precedenti sulla traduzione automatica mostrano che modelli sintattici condizionati possono funzionare bene senza la marginalizzazione computazionalmente costosa al momento della decodifica.

Poiché la comprensione umana delle frasi procede in modo incrementale da sinistra a destra, le RNNG potrebbero anche contribuire a nuovi modelli di elaborazione delle frasi basati su grammatiche esplicite. Gli autori precisano però che una RNNG è una grammatica, non un modello del processo cognitivo umano. Infine, benché il lavoro consideri soltanto l’apprendimento supervisionato, le RNNG sono modelli congiunti e potrebbero essere addestrate senza alberi annotati, per esempio con expectation-maximization.

## 10. Conclusione

Abbiamo introdotto le grammatiche neurali ricorrenti: un modello probabilistico di alberi sintattici che può essere addestrato in modo generativo e usato come language model o parser, insieme a un corrispondente modello discriminativo utilizzabile come parser. A parte la gestione delle parole fuori vocabolario, l’approccio non richiede progettazione di feature né trasformazioni dei dati del treebank. In inglese, il modello generativo supera ogni parser generativo supervisionato basato su un singolo modello pubblicato in precedenza; in cinese resta leggermente indietro rispetto al miglior risultato generativo riportato. Come language model, le RNNG superano i migliori modelli a frase singola considerati nel confronto.

## Ringraziamenti

Ringraziamo Brendan O’Connor, Swabha Swayamdipta e Brian Roark per i commenti alle bozze, e Jan Buys, Phil Blunsom e Yue Zhang per l’aiuto nella preparazione dei dati. Il lavoro è stato finanziato in parte dalla Defense Advanced Research Projects Agency (DARPA), Information Innovation Office (I2O), nell’ambito del programma Low Resource Languages for Emergent Incidents (LORELEI), e dalla DARPA e dall’Army Research Office (ARO). Miguel Ballesteros ha ricevuto sostegno dalla Commissione europea per i progetti MULTISENSOR e KRISTINA. Le opinioni espresse sono quelle degli autori e non riflettono necessariamente la politica o la posizione ufficiale del Dipartimento della Difesa o del governo degli Stati Uniti.

## Bibliografia

I riferimenti bibliografici sono conservati nella lingua originale per mantenere invariati titoli, autori e dati editoriali. L’elenco completo è disponibile nel [paper originale](https://aclanthology.org/N16-1024.pdf).
