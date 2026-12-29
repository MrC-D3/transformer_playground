## Prima di leggere l'abstract: glossario minimo

- **Sequenza:** una serie ordinata di elementi. In una frase gli elementi
  possono essere parole o token; nel paper sono spesso chiamati *simboli*.
- **Byte-pair encoding (BPE):** metodo per dividere il testo in token, spesso
  più piccoli delle parole. Parte da unità di base e unisce iterativamente le
  coppie di unità adiacenti più frequenti. Perciò una parola comune può essere
  un solo token, mentre una parola rara può essere divisa in parti che
  ricorrono anche in altre parole. I token sono le unità che il modello
  effettivamente legge e genera; non coincidono necessariamente con le parole.
  Nel paper, per inglese-tedesco il vocabolario BPE condiviso tra input e
  output contiene circa 37.000 token. Per inglese-francese gli autori usano
  invece WordPiece, con 32.000 token.
- **Token speciali:** simboli aggiunti alla sequenza per controllare o
  organizzare l'elaborazione; non sono parole del testo. `<EOS>` (*End Of
  Sequence*) segnala la fine della sequenza e, durante la generazione, indica
  che il modello ha terminato l'output. `<pad>` è un token di riempimento usato
  per portare sequenze di lunghezza diversa alla stessa lunghezza quando si
  elaborano in batch. Non aggiunge contenuto: di norma viene escluso dai
  calcoli pertinenti, come attenzione o loss, tramite apposite maschere.
- **Batching per lunghezza:** durante il training si raggruppano in un batch
  coppie di frasi con lunghezze simili, misurate in token. I modelli elaborano
  i batch come matrici rettangolari; le frasi più corte vengono completate con
  padding fino alla lunghezza massima del batch. Raggruppare frasi simili
  riduce il padding e quindi il calcolo sprecato. Nel paper ogni batch
  conteneva circa 25.000 token sorgente e 25.000 token destinazione: non
  significava 25.000 coppie di frasi.
- **Step e epoca:** uno *step* di training è un aggiornamento dei pesi del
  modello usando un batch: in genere il modello calcola la loss, il gradiente
  e poi l'ottimizzatore aggiorna i pesi. Un'epoca è invece un passaggio
  completo attraverso il dataset di training e comprende molti step. Il
  numero di step per epoca dipende da quanti esempi entrano in ciascun batch.
  Il paper riporta 100.000 step per il Transformer base, non 100.000 epoche;
  non esprime il training in epoche. Nel trainer di questo progetto, un'epoca
  indica un passaggio attraverso gli esempi di training.
- **Modello di trasformazione di sequenze** (*sequence transduction model*):
  riceve una sequenza e ne produce un'altra. Per esempio, traduce una frase
  inglese in una frase italiana. Input e output possono avere lunghezze diverse.
- **Corpus (plurale: corpora):** raccolta organizzata di testi o sequenze,
  spesso accompagnata da annotazioni. Un corpus può contenere solo testi; un
  corpus parallelo contiene testi allineati in due lingue; un corpus annotato
  contiene anche informazioni aggiunte, come categorie grammaticali o alberi
  sintattici. Nel paper, *corpus* indica i dati raccolti per addestrare o
  valutare i modelli, non un particolare formato di file.
- **Rete neurale ricorrente (RNN):** elabora la sequenza un elemento alla
  volta. A ogni passo aggiorna uno stato interno che riassume ciò che ha letto
  fin lì. Questo segue naturalmente l'ordine, ma limita il parallelismo durante
  il training. LSTM (Long Short-Term Memory) è un tipo di RNN progettato per
  conservare meglio informazioni utili nel corso della sequenza.
- **Rete ricorrente con gate:** una RNN che usa porte (*gates*) per controllare
  quali informazioni far entrare nello stato interno, conservare o
  dimenticare. LSTM e GRU sono esempi di reti con gate: l'idea è aiutare la rete
  a mantenere le informazioni importanti mentre la sequenza procede.
- **Rete neurale convoluzionale (CNN):** rete che applica uno o più filtri ai
  dati. Ogni filtro viene fatto scorrere sulle posizioni e combina i valori che
  trova nella sua finestra locale. La stessa serie di pesi viene riutilizzata
  in tutte le posizioni: così il filtro può riconoscere lo stesso schema in
  punti diversi. I pesi non vengono scelti a mano in generale: il training li
  apprende dagli esempi.
    - **Kernel o filtro:** la piccola matrice di pesi usata dalla
      convoluzione. La sua larghezza indica quante posizioni vicine osserva
      insieme; i suoi valori indicano come combinare i dati osservati. Sono due
      cose diverse: per esempio, un kernel di larghezza 3 ha tre posizioni e tre
      pesi in una convoluzione 1D. La parola “kernel” può indicare l'intero filtro,
      inclusa la sua forma e i suoi pesi.
    - **Esempio 1D:** con sequenza `2, 1, 3, 0, 2` e kernel `[1, 0, -1]`, la
      prima finestra produce `2×1 + 1×0 + 3×(-1) = -1`; la finestra successiva
      produce `1×1 + 3×0 + 0×(-1) = 1`. Facendo scorrere il filtro su tutta la
      sequenza si ottiene una nuova sequenza di risposte. Un kernel appreso può
      diventare sensibile a un certo cambiamento o schema locale.
    - **Convoluzione 1D e 2D:** sulle sequenze si usa tipicamente una
      convoluzione 1D, che scorre lungo il tempo o l'ordine dei token; sulle
      immagini una convoluzione 2D, il cui kernel copre una piccola area di pixel,
      per esempio una finestra 3×3.
    - **Più filtri e canali:** una CNN usa spesso molti filtri diversi. Ognuno
      produce una mappa di risposte, detta *feature map* o mappa delle
      caratteristiche. Se l'input ha più canali, come i canali colore di
      un'immagine o le dimensioni numeriche di ciascun token, ogni filtro combina
      anche i valori tra i canali coperti. In una sequenza testuale, un filtro di
      larghezza 3 considera tre token vicini; non significa che abbia solo tre
      pesi in totale, perché deve anche combinare le dimensioni dei vettori dei
      token.
    - **Ampiezza della finestra e distanza:** un kernel piccolo vede
      direttamente solo una porzione locale. Per far arrivare informazione tra
      posizioni lontane si possono impilare più strati convoluzionali, aumentare
      la larghezza del kernel o usare altre varianti. “Complesse” nell'abstract
      descrive le architetture profonde usate nei sistemi di traduzione
      dell'epoca, non una categoria matematica speciale.

- **Rete feed-forward fully connected:** rete in cui ogni unità di uno strato
  può ricevere informazioni da tutte le unità dello strato precedente. È
  “feed-forward” perché il calcolo va dall'input all'output senza cicli. Nel
  Transformer, la stessa rete viene applicata separatamente a ogni token. In un 
  blocco Transformer arriva dopo la self-attention: l'attenzione raccoglie informazioni 
  dagli altri token, mentre la FFN rielabora localmente la rappresentazione contestualizzata 
  di ciascun token.
  Nel Trasformer classico, la FFN è fatta da: una trasformazione lineare che aumenta 
  le dimensioni, una ReLu che è una trasformazione non lineare, una seconda trasformazione 
  lineare che riporta al numero di dimensione d_model. Ma non tutte le FFN sono 
  fatte così.
    - **Strato interno della FFN:** è il livello intermedio, spesso più largo
  dell'input. Per ogni token la FFN passa da $d_{model}$ dimensioni a
  $d_{ff}$, applica ReLU e poi torna a $d_{model}$. $d_{ff}$ è la larghezza di
  questa rappresentazione temporanea, non una nuova dimensione dell'embedding
  del token. L'espansione offre più unità intermedie in cui combinare le
  caratteristiche prima di riportarle alla larghezza richiesta dal blocco.
    - **ReLU:** funzione di attivazione definita da $\mathrm{ReLU}(x)=\max(0,x)$.
  Lascia invariati i valori positivi e porta a zero quelli negativi. Inserita
  fra due trasformazioni lineari, rende la FFN non lineare: senza di essa, due
  trasformazioni lineari consecutive si potrebbero ridurre a una sola. Non
  “capisce” quali informazioni siano irrilevanti; è il training che impara
  quali trasformazioni e attivazioni aiutano il compito.
    - **Convoluzione con kernel di dimensione 1:** è una convoluzione il cui filtro
  guarda una sola posizione alla volta. Sulle sequenze non combina token
  vicini; combina invece le loro caratteristiche numeriche, usando gli stessi
  pesi in ogni posizione. Perciò è equivalente a una trasformazione lineare
  fully connected applicata separatamente e con gli stessi pesi a ogni token.
  La FFN canonica, con due trasformazioni lineari e ReLU in mezzo, si può
  descrivere come due di queste convoluzioni 1×1, con l'attivazione fra loro.

- **Varianza:** misura quanto i valori sono dispersi attorno alla loro media.
  Si calcola come media degli scarti dalla media elevati al quadrato.
- **Ottimizzatore Adam:** metodo che usa i gradienti per aggiornare i pesi del
  modello. Tiene due medie mobili per ogni peso: una dei gradienti, che dà una
  direzione più stabile e ricorda l'idea del momentum, e una dei gradienti al
  quadrato, che stima la loro scala. Combina queste informazioni per adattare
  l'ampiezza dell'aggiornamento a ciascun peso; include anche una correzione
  del bias iniziale delle medie. Nel paper del Transformer si usano
  $\beta_1=0.9$, $\beta_2=0.98$ ed $\epsilon=10^{-9}$, insieme a un learning
  rate che cambia durante il training. Adam non garantisce da solo che ogni
  training converga o generalizzi bene. [Paper originale di Adam](https://arxiv.org/abs/1412.6980).
- **Regolarizzazione:** insieme di tecniche che cercano di ridurre
  l'overfitting, cioè il rischio che il modello impari troppo bene i dettagli
  degli esempi di training ma funzioni peggio su esempi nuovi. Non è un singolo
  passaggio, ma una famiglia di metodi. Nel paper del Transformer i tre
  interventi descritti sono dropout sull'uscita dei sottostrati, dropout sulla
  somma di embedding e codifica posizionale, e *label smoothing*.
    - **Dropout:** durante il training azzera casualmente alcune attivazioni
      con una probabilità impostata, così il modello non può fare affidamento
      sempre sulle stesse unità. In inferenza il dropout è disattivato.
    - **Dropout residuale:** nel Transformer classico il dropout viene
      applicato all'uscita del sottostrato (per esempio self-attention o FFN)
      prima di sommarla all'input tramite la connessione residuale. Non si
      azzera la via residuale che porta direttamente l'input. Il paper applica
      inoltre dropout alla somma tra embedding e codifica posizionale. Per il
      modello base usa una probabilità di dropout pari a $0.1$.
    - **Label smoothing:** durante il training, invece di assegnare tutta la
      probabilità-obiettivo esclusivamente alla risposta corretta, se ne
      distribuisce una piccola parte anche sulle alternative. L'obiettivo è
      evitare predizioni eccessivamente sicure. Nel paper si usa
      $\epsilon_{ls}=0.1$; gli autori osservano che peggiora la perplexity, ma
      migliora accuratezza e BLEU.
- **Attenzione additiva:** alternativa al prodotto scalare per calcolare quanto
  una query è compatibile con una key. Invece di moltiplicare direttamente i
  due vettori, li combina con una piccola rete neurale e produce uno score.
  “Additiva” è il nome storico del metodo; non significa sommare semplicemente
  Q e K.
- **Attenzione encoder-decoder (cross-attention):** nel decoder, questo
  sottostrato mette in relazione la sequenza già elaborata dal decoder con
  quella prodotta dall'encoder. L'uscita della masked self-attention del decoder
  viene proiettata per formare le **Query (Q)**: ciò che ciascuna posizione
  dell'output sta cercando. Le rappresentazioni dell'encoder vengono proiettate
  separatamente per formare le **Key (K)**, usate per calcolare quanto ogni
  posizione dell'input è rilevante, e i **Value (V)**, cioè le informazioni
  raccolte dalle posizioni selezionate. Ogni Query del decoder può confrontarsi
  con le Key di tutte le posizioni dell'input e produrre una combinazione
  pesata dei loro Value. Dunque non si concatenano semplicemente due vettori:
  i due lati hanno ruoli diversi nell'operazione Q-K-V, che restituisce una
  rappresentazione contestualizzata per ogni posizione del decoder. Qui non
  serve la maschera causale: tutta la sequenza sorgente è già disponibile.
- **Che cosa rappresenta il Value:** il Value è un vettore ottenuto applicando
  una proiezione appresa alla rappresentazione del token in quel livello. Non
  è un punteggio d'importanza né un contenuto fisso assegnato una volta per
  tutte al token. Q-K determinano il peso con cui il Value viene raccolto; il
  Value contiene invece il contributo vettoriale raccolto. La sua grandezza e
  direzione possono influire sull'uscita pesata, ma non determinano direttamente
  quanto il token viene selezionato: per esempio, un Value con una componente
  numericamente grande può contribuire molto anche se ha un peso d'attenzione
  più basso. È il training ad apprendere queste proiezioni e scale utili.
- **Maschera causale nel decoder:** la self-attention del decoder è mascherata
  in modo che ogni posizione possa considerare solo i token precedenti e quello
  corrente, mai quelli futuri. Per esempio, mentre impara a predire «una» in
  «Io mangio una mela», il modello può usare «Io mangio» ma non «mela». Durante
  il training questa maschera impedisce al decoder di sbirciare la risposta
  corretta che deve ancora predire; in generazione rispecchia il fatto che i
  token futuri non sono ancora stati prodotti. Tecnicamente, i punteggi
  dell'attenzione verso le posizioni future vengono esclusi prima della softmax.
  La maschera causale si applica alla self-attention del decoder, non
  all'attenzione encoder-decoder: in quest'ultima il decoder consulta le
  rappresentazioni dell'intero input, che è già disponibile.
- **Softmax:** trasforma una lista di punteggi in pesi positivi che sommano a
  1. Esponenzia ogni punteggio e divide ciascun risultato per la somma degli
  esponenziali. Nell'attenzione, questi pesi indicano quanto ciascun token
  contribuisce all'uscita; un peso maggiore significa più contributo, non
  necessariamente una probabilità calibrata nel senso comune.
    - **Softmax poco sensibile:** se uno score supera di molto gli altri, la
      softmax assegna quasi tutto il peso a quello score. Per esempio,
      `softmax([2, 1])` è circa `[0,73, 0,27]`, mentre
      `softmax([10, 0])` è circa `[0,99995, 0,00005]`. Nel secondo caso, anche
      una variazione dello score dominante cambia poco i pesi: la softmax è
      quasi saturata e i gradienti possono diventare molto piccoli. Nell'attenzione
      si dividono gli score Q-K per $\sqrt{d_k}$ anche per limitare il rischio
      che valori molto grandi saturino la softmax.
- **Blocco finale Linear + softmax:** per ogni posizione di output, il decoder
  produce un vettore di rappresentazione. Il blocco `Linear` applica una
  trasformazione lineare appresa a quel vettore e restituisce **un punteggio
  per ciascun token possibile** del vocabolario, non un singolo numero. Questi
  punteggi grezzi sono i *logits*: con un vocabolario di 30.000 token, `Linear`
  produce 30.000 logits. La softmax agisce sull'intero vettore e li converte in
  una distribuzione di probabilità, una per token, che somma a 1. Perciò
  `Linear` e softmax sono passaggi distinti: la prima porta dalla
  rappresentazione del decoder ai punteggi delle classi possibili; la seconda
  normalizza quei punteggi in probabilità per predire il token successivo.
- **Scala degli embedding nel paper:** il paper moltiplica i vettori di
  embedding per $\sqrt{d_{model}}$, non per $d_{model}$. Si moltiplicano i
  valori del vettore, non il numero di dimensioni: la forma resta la stessa,
  cambia la scala numerica. L'intuizione è evitare che il segnale degli
  embedding sia troppo piccolo rispetto agli altri segnali in ingresso, come
  la codifica posizionale. Il paper riporta la scelta, ma non ne sviluppa a
  lungo la motivazione.
- **Somma residuale, non concatenazione:** dato un vettore $x$ e la sua
  trasformazione $F(x)$, si sommano le coordinate corrispondenti:
  $y_i=x_i+F(x)_i$. I due vettori devono quindi avere la stessa dimensione.
  La somma mantiene una via diretta per il segnale originale e permette alla
  trasformazione di aggiungere una correzione o un contributo. Non si
  raddoppia la larghezza del vettore come accadrebbe concatenando
  $[x,F(x)]$; inoltre, la somma fonde i valori e non conserva due blocchi
  separati. “Aggiungere informazione” è dunque un'intuizione: matematicamente
  è un'addizione elemento per elemento, e alcune componenti possono anche
  rinforzarsi o cancellarsi.
- **End-to-end memory network:** architettura che tratta alcune
  rappresentazioni come memoria leggibile. Una query usa l'attenzione per
  recuperare le parti rilevanti e può ripetere la lettura più volte prima di
  produrre una risposta. Condivide l'uso dell'attenzione, ma non è il Transformer 
  e non va confusa con una normale rete ricorrente che legge i token uno per volta.
- **BLEU:** metrica automatica per confrontare una traduzione generata con una
  o più traduzioni di riferimento scritte da persone. Considera la sovrapposizione
  di gruppi di parole e penalizza output troppo corti.
- **Perplexity (perplessità):** misura quanto il modello assegna probabilità
  alta ai token corretti. Si calcola come l'esponenziale della media delle
  loss di predizione dei token; perciò, a parità di tokenizzazione e dati, una
  perplexity più bassa è in genere migliore. Si può intuire come il numero
  effettivo di alternative che il modello considera plausibili a ogni passo,
  ma non è una percentuale di errore né un conteggio letterale delle opzioni.
  Dipende dalla tokenizzazione: la perplexity per token BPE non è direttamente
  confrontabile con quella per parola intera. Nel paper i valori sono
  dichiarati per *wordpiece*.
- **Beam search:** metodo di decodifica che cerca una buona sequenza di output
  esplorando più ipotesi parziali alla volta. A ogni passo estende ciascuna
  ipotesi con possibili token successivi e conserva solo le ipotesi con i
  punteggi migliori. Non garantisce di trovare la sequenza globalmente
  migliore: scarta le alternative che in quel momento sembrano meno promettenti.
    - **Ipotesi:** in questo contesto è una sequenza candidata, spesso ancora
      incompleta, che il modello sta considerando come possibile output. Per
      esempio, dopo aver generato `il`, due ipotesi potrebbero essere `il gatto`
      e `il cane`; beam search conserva più candidate e le estende al passo
      successivo. Non è un'ipotesi scientifica da verificare, ma un possibile
      percorso di generazione.
    - **Ampiezza** (*beam size*): numero di ipotesi parziali che beam search
      mantiene a ogni passo. Per esempio, ampiezza 4 significa tenere fino a
      quattro continuazioni candidate, non generare quattro traduzioni finali.
      Un'ampiezza maggiore esplora più possibilità, ma richiede più calcolo e
      non garantisce da sola un BLEU migliore. Nel paper l'ampiezza è 4 per la
      traduzione (§6.1) e 21 per il parsing (§6.3): il valore dipende dal compito.
    - **Penalità di lunghezza:** correzione del punteggio durante la ricerca.
      Senza correzione, le probabilità dei token si moltiplicano (o i logaritmi
      si sommano) a ogni passo; così le sequenze corte tendono a ottenere un
      punteggio più favorevole delle traduzioni lunghe. Il fattore di
      normalizzazione riduce questo bias. Nella formula GNMT citata dal
      [paper del Transformer](https://arxiv.org/html/1706.03762) e descritta
      nel [paper GNMT](https://arxiv.org/abs/1609.08144),
      $lp(Y)=((5+|Y|)/6)^\alpha$ e il punteggio basato sulla probabilità è
      $\log P(Y|X)/lp(Y)$. Il paper usa $\alpha=0.6$; non è una penalità che
      rende sempre preferibili le frasi lunghe, ma un aggiustamento del
      confronto tra ipotesi di lunghezze diverse.
- **Limite e vincolo sulla lunghezza dell'output:** un limite massimo dice al
  decoder quando smettere se non ha già prodotto il token speciale di fine
  sequenza. Non impone che l'output abbia proprio quella lunghezza. In genere
  il numero di token dipende dal tokenizer e dalla rappresentazione scelta, e
  non coincide necessariamente con il numero di parole o di token dell'input.
  Nel parsing, per esempio, la sequenza che rappresenta l'albero sintattico può
  essere più lunga della frase di partenza. Nella sezione 6.3 gli autori
  consentono una lunghezza massima pari alla lunghezza dell'input più 300 token.
  Per imporre invece un output lungo esattamente quanto l'input servirebbe una
  decodifica vincolata: impedire il token di fine sequenza prima della lunghezza
  richiesta e consentirlo solo al passo stabilito. È un vincolo artificiale,
  utile solo se il compito richiede davvero una corrispondenza uno-a-uno tra
  token di input e output; non è una proprietà automatica del Transformer.
- **F1:** misura che combina precisione (*precision*) e richiamo (*recall*):
  $F1=2\times(precisione\times richiamo)/(precisione+richiamo)$. La precisione
  chiede quale frazione delle strutture predette è corretta; il richiamo quale
  frazione delle strutture corrette attese è stata trovata. Nel parsing a
  costituenti, una struttura conta come corretta se coincidono sia l'intervallo
  di parole sia l'etichetta sintattica, per esempio `NP`. La F1 è la media
  armonica delle due misure: è alta solo se entrambe sono alte. Non è quindi
  semplicemente la percentuale di frasi interamente corrette.
- **Penn Treebank (PTB) e WSJ:** il Penn Treebank è una raccolta annotata di
  testi inglesi; una sua parte importante comprende articoli del *Wall Street
  Journal* (WSJ), annotati con categorie grammaticali e strutture sintattiche.
  WSJ è dunque una sezione/fonte del Penn Treebank, non un metodo di
  annotazione. Nel parsing a costituenti, una frase viene associata a un albero
  con etichette come `S` (frase), `NP` (sintagma nominale) e `VP` (sintagma
  verbale), rappresentabile in forma parentesizzata, per esempio
  `(S (NP The cat) (VP sleeps))`. Queste annotazioni costituiscono la risposta
  di riferimento (*gold parse*) usata per addestrare e valutare il parser.
- **Esempi WSJ usati nel paper:** nell'esperimento della sezione 6.3, l'input
  è una frase WSJ e l'obiettivo supervisionato è la sua analisi sintattica
  annotata, non una semplice etichetta della frase. Il paper dichiara circa
  40.000 frasi di training Penn Treebank per l'impostazione solo supervisionata
  e valuta i risultati sul WSJ Section 23 usando F1. La Section 22 è usata per
  alcune scelte di sviluppo, come il beam size. In pratica, ogni esempio
  associa quindi una sequenza di parole al corrispondente albero gold.
- **Training semi-supervisionato nella sezione 6.3:** oltre alle frasi WSJ
  annotate, gli autori addestrano il modello con circa 17 milioni di frasi
  aggiuntive dai corpora *high-confidence* e BerkeleyParser, contenenti
  strutture sintattiche disponibili per il training. È una combinazione di
  esempi annotati gold e di molti esempi aggiuntivi con analisi automatiche o
  comunque non equivalenti alle annotazioni manuali gold del WSJ. La
  valutazione resta sul WSJ Section 23. Il paper riporta F1 91,3 nella
  configurazione WSJ-only e 92,7 in quella semi-supervisionata: il confronto
  mostra l'effetto dei dati aggiuntivi in quell'esperimento, non una garanzia
  che più dati migliorino sempre qualsiasi modello.
- **BLEU 25,8 e 27,3 nel paper:** non sono risultati sullo stesso insieme
  ([tabelle 2 e 3 del paper](https://arxiv.org/html/1706.03762)).
  La tabella 2 della sezione 6.1 riporta il BLEU 27,3 del Transformer base
  inglese-tedesco sul test WMT *newstest2014*. La tabella 3 della sezione 6.2
  riporta 25,8 sul set di sviluppo *newstest2013*: lì gli autori confrontano
  variazioni dell'architettura e indicano esplicitamente che tutte le metriche
  sono sul set di sviluppo. La differenza dipende quindi dai dati valutati,
  non da una contraddizione nei risultati.
- **Ensemble:** combinazione delle predizioni di più modelli, invece di usare
  un solo modello. Può migliorare il risultato, ma richiede più calcolo in
  inferenza. Per questo superare un ensemble precedente con un singolo modello
  è un confronto notevole.
- **Parsing delle costituenti dell'inglese:** analisi di una frase in gruppi
  sintattici annidati, come sintagmi nominali e verbali. Il risultato è una
  struttura ad albero che indica quali parole formano insieme parti della
  frase; non è traduzione né semplice classificazione.
- **Riferimento anaforico e antecedente:** si ha un riferimento anaforico
  quando un'espressione rimanda a qualcosa già menzionato; quell'espressione
  precedente è l'**antecedente**. Nella frase della Figura 4,
  *“The Law will never be perfect, but its application should be just”*,
  *its* (“la sua”) rimanda a *The Law* (“la Legge”). Le head mostrate per
  *its* prestano molta attenzione alla menzione precedente *The Law*; questo
  suggerisce che possano cogliere il legame anaforico, ma una visualizzazione
  dell'attenzione da sola non dimostra che il modello comprenda davvero la
  coreferenza.
