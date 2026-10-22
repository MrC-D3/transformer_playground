# Kimi K3: Open Frontier Intelligence — traduzione italiana

Traduzione italiana del rapporto tecnico *Kimi K3: Open Frontier Intelligence*, versione arXiv v2 del 7 agosto 2026. Le sigle, i nomi dei metodi e i riferimenti bibliografici sono mantenuti quando tradurli renderebbe più difficile riconoscere i termini originali. Le formule sono riscritte in notazione Markdown/LaTeX; la bibliografia è lasciata nella lingua originale.

## Abstract

Presentiamo Kimi K3, un modello Mixture-of-Experts (MoE) da 2,8 trilioni di parametri, di cui 104 miliardi attivi, con capacità visive native e una finestra di contesto di un milione di token. Kimi K3 si basa su Kimi Delta Attention e Attention Residuals, che migliorano il flusso dell’informazione lungo la sequenza e attraverso la profondità del modello. Insieme a Stable LatentMoE, che attiva effettivamente 16 dei 896 esperti instradati per token, e a ricette di addestramento e dati perfezionate, queste innovazioni producono un miglioramento di circa 2,5 volte nell’efficienza complessiva di scaling rispetto a Kimi K2.

La fase successiva al pre-addestramento mette in risalto il reinforcement learning (RL) in ambiti generali, agentici e di programmazione, con diversi livelli di impegno di ragionamento; ciò consente generalizzazione composizionale ed esecuzione robusta di compiti di lunga durata. Alla scala di 2,8 trilioni di parametri, Kimi K3 è sostenuto da progressi infrastrutturali in più aree: co-progettazione algoritmo-sistema per KDA, addestramento expert-parallel perfettamente bilanciato con gestione efficiente della memoria, RL agentico su contesti di un milione di token con stati persistenti per esecuzioni e ambienti isolati, e innovazioni per la distribuzione.

Valutazioni estese mostrano prestazioni di livello frontier in compiti di programmazione di lunga durata, uso di agenti, conoscenza, ragionamento e visione. Nel complesso, tuttavia, il modello rimane indietro rispetto ai più potenti modelli proprietari, Claude Fable 5 e GPT-5.6 Sol; supera invece con regolarità gli altri modelli aperti e proprietari inclusi nella nostra suite. Rilasciamo i pesi completi di Kimi K3 per favorire la ricerca, la distribuzione e l’adozione più ampia dell’intelligenza frontier.

## 1. Introduzione

Per gran parte dello sviluppo dei Large Language Model (LLM), scalare significava investire più calcolo prima della distribuzione, addestrando modelli più grandi su più dati. L’avvento dei modelli di ragionamento ha stabilito un secondo asse di scaling: il calcolo durante l’inferenza. La serie o di OpenAI scala il reinforcement learning e il ragionamento in fase di inferenza; i modelli Anthropic con *extended thinking* assegnano budget di ragionamento adattivi e alternano ragionamento e uso di strumenti; DeepSeek-R1 e Kimi K1.5 mostrano che il RL su larga scala può far emergere comportamenti di ragionamento sofisticati da buoni modelli pre-addestrati; Kimi K2.5 Agent Swarm estende ulteriormente lo scaling in fase d’inferenza, passando dal ragionamento sequenziale al coordinamento parallelo di agenti.

Questi progressi hanno reso lo scaling in fase d’inferenza un tema centrale della ricerca frontier. L’ecosistema dei modelli open-weight è progredito rapidamente su questo secondo asse, ma più lentamente sul primo: molti modelli recenti rimangono nell’ordine di un trilione di parametri o poco sopra. Se metodi sempre più sofisticati di ragionamento e di RL agentico vengono applicati a modelli pre-addestrati di dimensioni simili, il progresso dei modelli aperti rischia di convergere mentre aumenta la distanza dai sistemi proprietari più forti. Con Kimi K3 perseguiamo entrambi gli assi: portiamo la base pre-addestrata alla scala dei 3 trilioni di parametri e aumentiamo il reinforcement learning, il livello di ragionamento e l’interazione di lunga durata con contesti fino a un milione di token.

Introduciamo Kimi K3, un modello MoE multimodale nativo con 2,8 trilioni di parametri totali, 104 miliardi di parametri attivi e una finestra di contesto fino a un milione di token. La sua architettura scala il flusso dell’informazione lungo la sequenza, la profondità della rete e la larghezza del modello. Kimi Delta Attention (KDA) permette di combinare in modo efficiente sequenze lunghe, mentre strati Gated MLA intercalati periodicamente preservano interazioni globali. Attention Residuals (AttnRes) consente a ogni strato di prestare attenzione selettivamente alle rappresentazioni di tutti gli strati precedenti. Stable LatentMoE porta lo spazio degli esperti instradati a 896 esperti, 16 dei quali attivi per token; normalizzazione, SiTU-GLU e Quantile Balancing stabilizzano l’ottimizzazione a un livello estremo di sparsità. Queste innovazioni architetturali, insieme a dati e ricette di addestramento perfezionati, migliorano di circa 2,5 volte l’efficienza complessiva di scaling rispetto a Kimi K2.

Abbiniamo questa base pre-addestrata a una fase post-training progettata esplicitamente per lo scaling in fase d’inferenza con un contesto di un milione di token. Kimi K3 viene sottoposto a RL su programmazione di lunga durata, agenti generali, ragionamento generale e compiti di conoscenza, ciascuno con più livelli di impegno di ragionamento. Gli ambienti di addestramento comprendono ricerca verificabile, lavoro professionale, ingegneria del software e ottimizzazione di kernel, ragionamento multimodale con strumenti e immagini nel ciclo, flussi di lavoro persistenti da assistente, sviluppo web ed esecuzione autonoma. Questi ambienti addestrano un ciclo generale di ragionare, agire, osservare, verificare e adattarsi, spesso attraverso centinaia o migliaia di chiamate a strumenti e milioni di token di contesto accumulati. Le politiche specializzate per dominio e livello di impegno vengono consolidate in un solo modello tramite distillazione on-policy multi-insegnante.

Il report descrive inoltre l’infrastruttura necessaria a rendere praticabili questi metodi: kernel fusi e parallelismo sul contesto per KDA; esecuzione degli esperti bilanciata, riduzione della memoria e comunicazioni sovrapposte al calcolo per il pre-addestramento MoE; gestione gerarchica dello stato e ambienti isolati ripristinabili per il RL agentico; cache dei prefissi consapevole di KDA, kernel d’inferenza specializzati e pianificazione delle richieste.

Il modello ottiene risultati di frontiera in benchmark di programmazione di lunga durata, uso di agenti, conoscenza, ragionamento e visione, ma nel complesso resta dietro Claude Fable 5 e GPT-5.6 Sol; supera invece gli altri modelli aperti e proprietari valutati.

I contributi principali sono:

- **Pre-addestramento alla frontiera dei modelli aperti:** un MoE multimodale da 2,8T parametri, con 104B attivi e contesto da 1M token; KDA, AttnRes, Stable LatentMoE e le ricette perfezionate offrono un guadagno complessivo di efficienza di circa 2,5× su Kimi K2.
- **RL per lo scaling con più livelli di impegno:** RL in ambiti generali, agentici e di programmazione, con consolidamento delle capacità in un modello unificato.
- **Infrastruttura per modelli da più trilioni di parametri e contesti da un milione di token:** co-progettazione dei sistemi per KDA, MoonEP e addestramento efficiente in memoria, oltre a un sistema di RL co-locato con ambienti isolati ripristinabili.
- **Un modello frontier con pesi aperti:** rilascio dei pesi completi di Kimi K3 per ricerca e distribuzione.

## 2. Architettura del modello

Kimi K3 è progettato per scalare il flusso dell’informazione lungo tre dimensioni complementari: sequenza, profondità della rete e larghezza del modello.

- Lungo la **sequenza**, l’attenzione ibrida combina tre strati Kimi Delta Attention con uno strato Gated MLA: il primo offre un’elaborazione efficiente di contesti lunghi, il secondo conserva interazioni globali ad alta capacità.
- Lungo la **profondità**, Attention Residuals permette a ciascun modulo di recuperare selettivamente rappresentazioni dall’embedding, dal blocco corrente e dai blocchi precedenti, oltre l’accumulo sequenziale delle residual standard.
- Lungo la **larghezza**, ogni strato di attenzione è seguito da Stable LatentMoE, che effettua una trasformazione sparsa dei canali: per ciascun token vengono attivati 16 dei 896 esperti instradati.

Per la visione nativa, MoonViT-V2 codifica immagini e video; un proiettore leggero mappa le caratteristiche visive nello spazio di embedding condiviso prima che entrino nel modello principale. Il report descrive inoltre Per-Head Muon come ottimizzatore. Nel complesso, questi componenti mirano a scalare il flusso dell’informazione tra token, strati e canali.

### 2.1 Attenzione ibrida

Kimi K3 combina attenzione lineare e globale. Ogni blocco contiene tre strati KDA seguiti da uno strato Gated MLA, con rapporto 3:1; alla fine del modello è aggiunto un ulteriore strato Gated MLA, così che l’ultimo strato esegua sempre attenzione globale.

#### 2.1.1 Kimi Delta Attention

KDA estende la ricorrenza della *delta rule* aggiungendo un gate di dimenticanza distinto per canale. Consideriamo gli stati nascosti $x_t\in\mathbb{R}^{d}$, dove $t$ è la posizione del token e $d$ la dimensione nascosta del modello. Per una singola head, la query e la key sono $q_t,k_t\in\mathbb{R}^{d_k}$, il value è $v_t\in\mathbb{R}^{d_v}$ e lo stato ricorrente è $S_t\in\mathbb{R}^{d_k\times d_v}$.

KDA applica prima un decadimento distinto per canale e poi l’aggiornamento delta:

$$S_t=(I-\beta_t k_t k_t^\top)\,\operatorname{Diag}(\alpha_t)S_{t-1}+\beta_t k_t v_t^\top,\qquad \tilde{o}_t=S_t^\top q_t. \tag{1}$$

Il vettore $\alpha_t\in(0,1)^{d_k}$ contiene i fattori di conservazione per canale da un passo al successivo; $\beta_t\in(0,1)$ controlla l’intensità della scrittura dettata dalla delta rule.

Per ogni head, query e key sono ottenute proiettando $x_t$, applicando una convoluzione breve (*ShortConv*), l’attivazione Swish e la normalizzazione L2. Il value usa ShortConv e Swish; $\beta_t$ si ottiene con una sigmoid. Un’altra proiezione a basso rango, con bias specifico per head, produce il logit del decadimento per ciascun canale della key. La trasformazione di questi logit nei fattori $\alpha_t$ è definita più avanti.

**Forma parallela a blocchi.** KDA è ricorrente tra blocchi di token, ma i calcoli all’interno di un blocco possono essere parallelizzati. La forma parallela separa l’informazione che arriva dai blocchi precedenti da quella creata all’interno del blocco corrente. Una maschera triangolare inferiore impone la causalità: ciascuna posizione può usare solo il proprio stato aggiornato e posizioni precedenti, mai token futuri. Il termine inter-blocco trasporta il contesto precedente; quello intra-blocco calcola le interazioni nel blocco corrente.

**Decadimento limitato inferiormente.** Nella forma a blocchi si deve dividere per il prodotto cumulativo dei fattori di conservazione. Poiché ogni fattore è tra zero e uno, tale prodotto può diventare piccolissimo e il suo reciproco molto grande, causando overflow in precisione finita. Kimi K3 modifica la parametrizzazione del decadimento: invece di lasciare che il log-decadimento scenda senza limite, lo vincola a un intervallo finito usando una sigmoid scalata. Con $g_{\min}=-5$:

$$g_t=g_{\min}\,\operatorname{Sigmoid}(e^{A_h}z_t),\qquad \alpha_t=\exp(g_t)\in(e^{g_{\min}},1). \tag{5}$$

$A_h$ è una scala appresa per head. Il limite mantiene i reciproci entro l’intervallo rappresentabile in BF16 e permette di calcolare anche i blocchi diagonali con moltiplicazioni dense sui Tensor Core, evitando il calcolo esplicito delle coppie di posizioni che costituiva un collo di bottiglia.

**Gate di uscita a rango pieno.** Dopo la normalizzazione RMS del risultato ricorrente, KDA applica un gate dipendente dall’input e proietta l’uscita:

$$y_t=W_o\left[\operatorname{Sigmoid}(W_gx_t)\odot\operatorname{RMSNorm}(\tilde{o}_t)\right]. \tag{6}$$

Il gate permette a ciascun token di modulare i canali dell’uscita che verranno mantenuti.

#### 2.1.2 Gated MLA

Multi-head Latent Attention (MLA) comprime la rappresentazione key–value di ogni token in un vettore latente a bassa dimensione $c_t=W_cx_t$. Invece di conservare in cache key e value completi per ogni head, MLA conserva $c_t$ e ricostruisce key e value tramite proiezioni apprese quando serve. Questa fattorizzazione riduce la memoria della KV-cache mantenendo l’interazione globale tra token.

Kimi K3 applica **No Position Encoding (NoPE)** agli strati MLA: query e key non ricevono una codifica posizionale esplicita. Gli strati KDA intermedi apportano sensibilità alla posizione e recenza; gli strati MLA forniscono interazione globale basata sul contenuto. Questo evita anche di dover modificare parametri posizionali, per esempio la base di frequenza RoPE o YaRN, quando si estende il contesto. MLA ha inoltre un gate d’uscita a rango pieno, dipendente dall’input, che consente a ogni token di modulare i canali letti dall’attenzione globale.

### 2.2 Attention Residuals

Le residual standard comprimono tutta l’informazione precedente in un singolo stato $h_l$ lungo la profondità: il report lo descrive come un collo di bottiglia, analogo a quello delle RNN lungo il tempo. L’attenzione ha permesso ai Transformer di sostituire la ricorrenza temporale con un accesso selettivo alle posizioni precedenti. **Attention Residuals applica la stessa idea alla profondità:** ogni strato recupera selettivamente rappresentazioni da strati precedenti, invece di sommarle tutte uniformemente.

Nella forma completa, ogni strato $l$ ha una pseudo-query appresa $q_l=w_l$. L’embedding iniziale e le uscite degli strati precedenti fungono da key e value. Dopo una normalizzazione RMS, i punteggi vengono trasformati in pesi con softmax e le rappresentazioni vengono combinate come somma pesata:

$$\alpha_{i\to l}=\operatorname{softmax}_i\left(q_l^\top\operatorname{RMSNorm}(k_i)\right),\qquad h_l=\sum_{i=0}^{l-1}\alpha_{i\to l}v_i. \tag{9}$$

Il calcolo completo è praticabile per meno di cento strati; il costo principale è conservare in memoria tutte le uscite e trasferirle tra stadi di pipeline.

**Block Attention Residuals.** Per ridurre questo costo, gli strati vengono suddivisi in blocchi. Le uscite degli strati all’interno di ciascun blocco vengono sommate in una rappresentazione del blocco; l’attenzione tra blocchi accede solo alle rappresentazioni aggregate e alla somma parziale del blocco corrente. L’embedding iniziale resta sempre disponibile come sorgente. La memoria e la comunicazione passano così da un costo proporzionale al numero totale di strati $L$ a uno proporzionale al numero di blocchi $N$. Gli esperimenti indicano che circa otto blocchi conservano gran parte del beneficio; Kimi K3 usa blocchi da dodici strati, con un blocco finale parziale.

### 2.3 Stable LatentMoE

Una MoE convenzionale invia a ciascun esperto selezionato l’intero vettore del token. Quando aumentano il numero degli esperti e il numero di esperti attivi, crescono anche il traffico di pesi e i costi di comunicazione. LatentMoE separa la larghezza completa del modello dalla larghezza del percorso specializzato: gli esperti condivisi lavorano sul vettore completo, mentre gli esperti instradati lavorano su uno spazio latente più compatto.

In Kimi K3 il percorso condiviso comprende due esperti a larghezza piena per strato. Il percorso instradato proietta il token nello spazio latente, lo invia agli esperti selezionati, combina le loro uscite e riporta il risultato alla larghezza del modello. Sono presenti 896 esperti instradati, 16 attivi per token. La normalizzazione RMS prima della proiezione di ritorno riduce la sensibilità alla scala variabile delle uscite aggregate.

Questa forte sparsità crea due problemi: il percorso instradato contiene una catena di più proiezioni e trasformazioni che può produrre attivazioni esplosive; inoltre, bilanciare quasi mille esperti è difficile. Stable LatentMoE li affronta con normalizzazione RMS, l’attivazione SiTU-GLU e Quantile Balancing.

#### 2.3.1 LatentMoE normalizzata

La versione originale di LatentMoE proiettava direttamente verso l’alto la rappresentazione instradata aggregata. Kimi K3 inserisce RMSNorm tra l’aggregazione degli esperti e la proiezione verso la larghezza completa. Ciò riduce la sensibilità del percorso instradato alle variazioni di scala prima che si combini con il percorso condiviso. Secondo il report, questa normalizzazione stabilizza l’addestramento e migliora anche la loss di validazione e i benchmark a valle.

#### 2.3.2 Sigmoid Tanh Unit GLU

Le Gated Linear Units (GLU) modulano un ramo di valori lineare con un gate sigmoidale. SwiGLU usa $x\operatorname{Sigmoid}(x)$ come gate ed è ampiamente adottata nelle FFN dei grandi modelli linguistici. I due fattori moltiplicati da SwiGLU, però, non sono limitati superiormente: coordinate grandi possono produrre valori anomali e aumentare il rischio di overflow con precisione ridotta.

Kimi K3 introduce **Sigmoid Tanh Unit GLU (SiTU-GLU)**. Applica un limite morbido $\operatorname{softcap}(x,\beta)=\beta\tanh(x/\beta)$ sia al fattore lineare del gate Swish sia al ramo *up*:

$$\operatorname{SiTU\text{-}GLU}(x)=\left[\beta_1\tanh\left(\frac{W_gx}{\beta_1}\right)\odot\operatorname{Sigmoid}(W_gx)\right]\odot\left[\beta_2\tanh\left(\frac{W_ux}{\beta_2}\right)\right]. \tag{12}$$

Con $\beta_1=4$ e $\beta_2=25$, vicino a zero l’attivazione mantiene la risposta quasi lineare di SwiGLU; per valori grandi, entrambi i rami sono limitati. Ogni coordinata dell’uscita è quindi limitata in valore assoluto da $\beta_1\beta_2=100$. A differenza del taglio rigido (*hard clamp*), il limite morbido conserva gradienti non nulli fuori dalle regioni di saturazione.

#### 2.3.3 Quantile Balancing

Kimi K3 bilancia il carico degli esperti senza una loss ausiliaria. Il router calcola per ogni token un punteggio per ogni esperto; un bias specifico per esperto viene aggiunto solo per decidere il Top-k. I pesi di miscela sono invece calcolati dai punteggi originali, senza il bias, così il bilanciamento non cambia direttamente i pesi della miscela né l’ottimizzazione per gradiente del router.

La regola precedente basata su passi di dimensione fissa poteva adattarsi lentamente o oscillare. **Quantile Balancing (QB)** calcola i bias dai quantili dei punteggi del router che corrispondono al carico-obiettivo di ogni esperto. Per $m$ token, $n$ esperti e selezione Top-k, il carico-obiettivo per esperto è $q=mk/n$. Il metodo stima il bias che colloca ciascun esperto alla soglia necessaria per ricevere quel numero di assegnazioni. Il bias viene aggiornato per il passo successivo, non per il batch da cui è stato calcolato, e viene congelato durante l’inferenza.

Per evitare di raccogliere milioni di punteggi distribuiti tra GPU, Kimi K3 stima i quantili con istogrammi per esperto. Un all-reduce somma i conteggi dei bin tra i processi; il quantile viene poi ricavato dai conteggi aggregati. Il costo di comunicazione dipende così dal numero di bin e di esperti, non dal numero di token.

### 2.4 Visione nativa

Kimi K3 è multimodale in modo nativo: testo, immagini e video vengono elaborati da un unico backbone condiviso nello stesso contesto, senza una fase successiva separata per allineare le modalità. Codice prodotto e immagini o video che ne mostrano il risultato possono trovarsi nello stesso flusso: il modello può scrivere codice, ispezionare schermate o fotogrammi e perfezionare iterativamente l’artefatto.

#### MoonViT-V2

Una differenza importante rispetto a Kimi K2.5 è che l’encoder visivo MoonViT-V2 viene addestrato da zero con predizione del token successivo. In precedenza, era comune inizializzare l’encoder da un modello addestrato contrastivamente, come SigLIP, supponendo che la conoscenza visiva pre-addestrata fosse un vantaggio. Gli autori motivano la scelta da zero soprattutto con la stabilità: durante l’ottimizzazione congiunta, l’encoder inizializzato da SigLIP mostra norme del gradiente persistentemente maggiori e picchi frequenti; MoonViT-V2 rimane stabile. Inoltre, la predizione del token successivo adatta direttamente le rappresentazioni all’obiettivo del modello linguistico, anziché a una loss contrastiva che privilegia la semantica globale rispetto a dettagli testuali e strutturali. Secondo il report, MoonViT-V2 raggiunge risultati visivi comparabili alla baseline inizializzata con SigLIP.

#### Architettura visiva

Il percorso visivo codifica prima gli input con MoonViT-V2 e li mappa nel modello linguistico tramite un proiettore MLP leggero. MoonViT-V2 è un Vision Transformer di 27 strati con circa 0,4 miliardi di parametri; usa RMSNorm ed elimina i bias dalle proiezioni lineari e di attenzione per stabilizzare ulteriormente l’addestramento da zero. Immagini e video condividono i parametri. L’attenzione è fattorizzata in passaggi spaziali intra-fotogramma e temporali inter-fotogramma; il pooling temporale comprime i token lungo il tempo. Prima della proiezione, un’operazione *pixel shuffle* con riduzione 2×2 riduce di quattro volte il numero di token visivi e rende gestibili input fino a 3584×3584 pixel nel contesto da un milione di token.

### 2.5 Per-Head Muon

Come Kimi K2, Kimi K3 usa l’ottimizzatore Muon per i parametri matriciali. Per le proiezioni di attenzione, gli autori ne adottano una variante per head: anziché applicare l’ortogonalizzazione Newton–Schulz alle matrici complete Q, K e V, dividono le matrici di momentum lungo le head e ortogonalizzano separatamente il blocco di ciascuna head.

L’intuizione è che l’ortogonalizzazione della matrice completa accoppia tutte le head: quelle con gradienti o momentum più grandi possono dominare la direzione comune dell’aggiornamento, mentre quelle con scale inferiori ricevono aggiornamenti normalizzati in modo insufficiente. L’ortogonalizzazione per head rende le dinamiche di apprendimento più equilibrate e stabili alle grandi scale; riduce anche leggermente il costo dell’ottimizzatore, perché le iterazioni Newton–Schulz su blocchi più alti sono meno costose.

## 3. Pre-addestramento

### 3.1 Dati di pre-addestramento

Kimi K3 viene pre-addestrato su un corpus selezionato che comprende quattro domini testuali principali — testo web, codice, matematica e conoscenza — insieme a un grande corpus visivo. I dati visivi includono didascalie, documenti che alternano immagini e testo, OCR, percezione, video e dati di programmazione visiva. Le pipeline dei dati derivano da quelle sviluppate per Kimi K2 e perfezionate per Kimi K2.5.

**Dati testuali.** Ogni dominio viene filtrato con euristiche basate su regole, classificatori che stimano la qualità e deduplicazione. Le frequenze di campionamento specifiche per dominio sono determinate tramite ablation su modelli più piccoli. Seguendo la procedura di riformulazione di Kimi K2, i corpora di conoscenza e matematica vengono riformulati usando prompt con stili e prospettive diversi, generazione autoregressiva a blocchi e verifica della fedeltà rispetto ai documenti sorgente.

**Dati visivi.** Il corpus visivo segue la tassonomia di Kimi K2.5 e unisce raccolte open-source a pipeline interne di filtraggio, sintesi e deduplicazione. Durante l’addestramento, la supervisione delle coordinate è fornita sia in formato assoluto sia normalizzato nell’intervallo [0,1], per localizzare con precisione oggetti a risoluzioni diverse. Oltre alle immagini tradizionali corredate da didascalie, vengono aumentati i dati multimodali generati proceduralmente: frammenti di codice sono accoppiati ai risultati visivi renderizzati, in domini come SVG, oggetti 3D, pagine web, giochi e schemi CAD.

### 3.2 Leggi di scaling

I cambiamenti architetturali, nei dati e nell’addestramento modificano il regime di training ottimale. Gli autori conducono quindi studi dedicati sulle leggi di scaling per ritoccare iperparametri quali dimensione del batch, learning rate, rapporto token-per-parametro (TPP) e forma del modello. Su dati di validazione OOD, le curve di scaling indicano un guadagno complessivo di efficienza di circa 2,5× rispetto a Kimi K2.

Gli studi favoriscono costantemente il decadimento coseno rispetto a Warmup Stable Decay (WSD), adottato quindi come pianificazione predefinita del learning rate. Gli autori sottolineano che confrontare le due pianificazioni con gli stessi iperparametri può essere scorretto: dimensione ottimale del batch e learning rate massimo differiscono sensibilmente. Dopo aver cercato separatamente i parametri migliori per ciascuna pianificazione, il decadimento coseno raggiunge loss finale inferiore a WSD.

### 3.3 Ricetta di addestramento

Kimi K3 adotta una strategia multimodale nativa: linguaggio e visione vengono ottimizzati congiuntamente dall’inizio, invece di aggiungere un encoder visivo a un modello linguistico già pre-addestrato e allinearlo in un secondo momento. Token visivi e testuali sono intercalati in un unico obiettivo di predizione del token successivo, così il backbone condiviso apprende rappresentazioni multimodali unificate fin dall’inizio.

L’ottimizzatore è Per-Head Muon; viene usato anche il meccanismo di *weight clipping* introdotto con Kimi K2 e Quantile Balancing per bilanciare gli esperti MoE. Il learning rate segue un decadimento coseno con warmup lineare pari all’1%; il weight decay è 0,1. Il pre-addestramento inizia con un contesto di 8K token, esteso in una fase successiva a 64K.

### 3.4 Estensione del contesto lungo

**Codifica posizionale.** Kimi K3 non usa embedding posizionali espliciti (NoPE). L’informazione sulla posizione è codificata implicitamente dai gate ricorrenti e dal decadimento di KDA. Secondo gli autori, ciò consente di estendere direttamente il contesto a un milione di token senza modificare le codifiche posizionali, per esempio riscalando o interpolando RoPE.

**Dati per contesti lunghi.** Documenti e video lunghi raccolti da fonti naturali contengono molto materiale di bassa qualità: quasi-duplicati, dati binari, file troncati, clip video e log generati automaticamente non validi. Una pipeline dedicata applica deduplicazione esatta e approssimata, hash percettivi sui fotogrammi, filtri euristici e basati su classificatori e controlli strutturali. I documenti lunghi e coerenti sono relativamente rari; perciò vengono sovracampionati affinché la distribuzione dei contesti lunghi non sia sommersa da sequenze brevi nella fase di *cooldown*.

La sola lunghezza, però, non insegna capacità a lungo raggio. Gli autori sintetizzano quindi dati lunghi permutando e concatenando documenti multimodali e sotto-compiti in modo che la soluzione richieda informazioni sparse lungo l’intero contesto da un milione di token. Questo addestra l’attenzione alla scala desiderata ed evita che degeneri in schemi locali.

**Estensione progressiva del contesto.** La finestra cresce con un curriculum in quattro fasi: da 8K a 64K durante il pre-addestramento; poi da 256K a un milione nella fase di cooldown. Limitare il calcolo costoso sulle sequenze lunghe a una frazione ridotta del budget complessivo mantiene economico il curriculum e lascia comunque al modello il tempo per adattarsi a dipendenze sempre più distanti.

## 4. Post-training

### 4.1 Metodo

La pipeline post-training ha tre fasi: supervised fine-tuning (SFT) per fornire capacità agentiche di base; reinforcement learning per sviluppare modelli esperti in domini diversi e a vari livelli di ragionamento; distillazione on-policy multi-insegnante per consolidare le politiche specializzate in un solo modello.

#### 4.1.1 Supervised Fine-Tuning

La fase SFT crea una politica iniziale di alta qualità per il successivo RL. Rispetto ai modelli Kimi precedenti, il dataset viene ampliato per coprire meglio compiti agentici complessi. Le traiettorie vengono sintetizzate con modelli specializzati per dominio della serie Kimi precedente, poi sottoposte a verifiche in più fasi e annotazione con intervento umano.

Le traiettorie agentiche sono serializzate usando il template di chat XTML (*eXtensible Token Markup Language*). Il dataset d’istruzioni risultante mira a fornire ragionamento adattivo, uso accurato degli strumenti ed esecuzione robusta di compiti lunghi. Dalla fase SFT in poi si applica anche quantization-aware training (QAT) con pesi MXFP4 e attivazioni MXFP8.

#### 4.1.2 Reinforcement Learning

L’SFT fornisce un buon punto di partenza, ma gli autori considerano il RL essenziale per ottenere capacità più avanzate di ragionamento ed esecuzione. Invece di addestrare modelli RL distinti per ogni singolo compito, addestrano esperti in tre ampi domini:

1. **Compiti generali:** esperienza generale, visione, ragionamento, fedeltà, ricerca e lavoro basato sulla conoscenza.
2. **Agenti generali:** attività di assistenza di lunga durata, ricerca approfondita e scrittura di testi estesi.
3. **Agenti di programmazione:** ingegneria del software, esperienza di programmazione, kernel e sviluppo web.

Ogni dominio viene addestrato a tre livelli di impegno di ragionamento — basso, alto e massimo — per un totale di nove modelli esperti. Nel corso del RL, aumentare il calcolo dedicato all’addestramento migliora in modo coerente diverse capacità e aumenta il numero medio di passi e chiamate a strumenti.

**Algoritmo e rollout parziali.** I compiti molto lunghi hanno una coda di latenza: basta una traiettoria ancora in corso per ritardare il gruppo. Per ridurre questo effetto, durante ogni iterazione vengono generate più risposte per ciascun prompt, ma la fase di generazione si mette in pausa appena termina una frazione $\lambda$ delle traiettorie. L’ottimizzazione della politica può così iniziare senza aspettare tutti i casi più lenti. I rollout incompleti vengono messi in coda e ripresi all’inizio dell’iterazione successiva usando lo stato salvato dell’ambiente.

Una traiettoria lunga può quindi estendersi su più iterazioni e i suoi dati diventare “stale”, cioè provenire da una politica meno recente. Gli autori affermano che la loro ottimizzazione della politica tollera questo regime fortemente off-policy tramite una regolarizzazione per token, che limita gli aggiornamenti a un intorno locale.

**RL con budget di ragionamento.** A ogni problema $x$ è associato un budget iniziale di token $b_0(x)$ stimato dal modello di partenza. Una traiettoria che supera il limite $\tau b_0(x)$ riceve una ricompensa di −1. Per i compiti generali si contano i token di ragionamento; per i compiti agentici si considerano tutti i token generati, inclusi gli argomenti delle chiamate agli strumenti. Il training procede per fasi: prima viene addestrata una variante a budget massimo, poi $\tau$ viene ridotto per ottenere le varianti ad alto e basso impegno. I valori sono configurati per dominio con guida umana. Le traiettorie dei diversi esperti vengono poi raccolte per SFT e distillazione.

**Modello generativo agentico di ricompensa.** Per compiti generali senza una risposta verificabile automaticamente, viene usato un *Agentic Generative Reward Model* (GRM). Il giudice confronta le risposte a coppie e deve seguire un protocollo: leggere il risultato, creare una rubrica di valutazione, giudicare ogni risposta secondo la rubrica e registrare i punteggi. Per evitare che il modello ottenga ricompense scrivendo risposte sempre più prolisse, viene applicato un limite basato sulla lunghezza iniziale stimata della risposta; superare il budget comporta la sconfitta nel confronto binario.

#### 4.1.3 Distillazione on-policy multi-insegnante

La **Multi-Teacher On-Policy Distillation (MOPD)** consolida in un solo modello le capacità degli esperti di dominio e i diversi livelli di impegno. Per ogni dominio $d$ e livello $e\in\{\text{basso},\text{alto},\text{massimo}\}$, il modello insegnante corrispondente guida l’ottimizzazione dello studente.

La ricompensa per token confronta la probabilità assegnata al token dal modello insegnante e quella assegnata dal modello studente condizionato al livello di ragionamento. Il rapporto delle probabilità è fermato rispetto al gradiente (*stop-gradient*) e il logaritmo viene limitato tra $-R_{\max}$ e $R_{\max}$, così da evitare segnali di vantaggio estremi e stabilizzare il RL. Gli autori hanno sperimentato anche obiettivi di distillazione Top-k più dettagliati, senza osservare vantaggi chiari in velocità di convergenza o prestazioni finali.

#### 4.1.4 Post-training consapevole della distribuzione

**QAT con quantizzazione MXFP4.** Per ridurre la memoria e il costo di servizio, i pesi degli esperti MoE — la componente che domina la memoria dei parametri — vengono quantizzati a MXFP4; le attivazioni sono calcolate in MXFP8. I componenti non esperti (proiezioni di attenzione, proiezioni latenti MoE, esperti condivisi e router) restano a precisione superiore. Il QAT è applicato durante tutto il post-training, sia SFT sia RL, affinché il modello si adatti alla perdita di precisione. Durante il RL, generazione e training usano lo stesso schema di quantizzazione, evitando discrepanze tra addestramento e inferenza.

**Fine-tuning del modello draft.** Per accelerare l’inferenza, Kimi K3 viene pre-addestrato con uno strato di predizione multi-token (MTP) che rispecchia la struttura di un blocco del backbone. Poiché il modello draft di EAGLE-3 è un singolo strato decoder con struttura simile, lo strato MTP viene adattato a draft model, mantenendo congelato il modello principale e aggiornando solo lo strato draft e la proiezione che fonde le caratteristiche. Durante il training il draft viene srotolato per sette passi; dopo il primo, usa le proprie uscite precedenti per simulare il processo ricorrente di proposta dei token in inferenza.

L’input draft combina caratteristiche di basso, medio e alto livello provenienti rispettivamente dal primo, quarto e ultimo blocco AttnRes. Le rappresentazioni vengono concatenate e proiettate alla dimensione nascosta. La matrice di fusione è inizializzata in modo che all’inizio il risultato coincida con la caratteristica di alto livello usata nel pre-training MTP; in seguito può apprendere a integrare anche quelle di livello basso e medio.

La velocità della decodifica speculativa dipende dal tasso di accettazione dei token proposti dal draft. Poiché minimizzare la divergenza KL tradizionale non garantisce di massimizzare tale tasso per un modello draft con capacità limitata, gli autori ottimizzano direttamente una loss basata sulla probabilità di accettazione:

$$L_{LK}=-\log\sum_{x\in V}\min(p(x),q(x)), \tag{16}$$

dove $p$ e $q$ sono le distribuzioni del modello principale e del draft, valutate a temperatura 1. Non viene aggiunta una loss di cross-entropy con etichette di verità di riferimento. Il fine-tuning del draft segue la configurazione QAT del post-training.

### 4.2 Sintesi dei compiti RL e ambienti agentici

L’efficacia del framework RL dipende da ambienti ricchi, diversi e verificabili in modo robusto. Per scalare l’addestramento su compiti complessi e lunghi, gli autori progettano ambienti *white-box* specializzati e metodi di sintesi dei compiti.

#### 4.2.1 Ambiente RL white-box unificato

Un singolo *harness* fisso può indurre il modello a sovra-adattarsi a uno schema specifico degli strumenti, a un prompt di sistema, alla gestione del contesto o al protocollo d’interazione. L’ambiente RL unificato rappresenta quindi un harness come insieme di moduli configurabili e componibili: interfacce degli strumenti, prompt di sistema, strategie di gestione del contesto, competenze, memorie, sotto-agenti e altri componenti. Una configurazione può ricreare harness diffusi — Kimi Code, Claude Code, Codex, OpenClaw, Hermes — oppure crearne di nuovi. Durante il training vengono generate dinamicamente combinazioni diverse per gruppi di compiti, così il modello non si abitua alle convenzioni di un singolo harness.

#### 4.2.2 Sintesi di compiti guidata da grafi di conoscenza

La qualità e la varietà dei compiti post-training dipendono dalle fonti. Per controllare la granularità dei concetti e l’ampiezza della copertura, gli autori costruiscono un grafo di conoscenza gerarchico e auto-evolutivo, che agenti ampliano esplorando il web in domini di conoscenza e programmazione.

Il grafo è un DAG (grafo diretto aciclico) espanso ricorsivamente da agenti. Si parte da nodi generali; a ogni nodo viene assegnato un agente che conduce ricerche web e propone concetti più specifici. Prima di aggiungere nodi, l’agente controlla il grafo esistente per riutilizzare concetti equivalenti o correlati e ridurre duplicati. Gli archi vanno sempre dal concetto più generale a quello più specifico. Un ramo smette di espandersi quando il concetto è abbastanza atomico.

Per sintetizzare un compito, vengono campionati nodi a diversi livelli di granularità, singolarmente o in combinazione. Le parole chiave, arricchite dal contesto dei nodi antenati, guidano le ricerche web; i materiali reperiti vengono poi forniti a un agente di sintesi che produce compiti di tipologie diverse.

#### 4.2.3 Problemi verificabili in ambienti agentici

L’addestramento comprende problemi verificabili in ambienti agentici: ricerche informative in più passaggi, nelle quali il modello pianifica, raccoglie prove dal web e produce una risposta verificabile; attività professionali in ambiti come finanza, analisi dei dati e diritto, dove l’agente scompone la richiesta, usa strumenti in un sandbox e consegna un prodotto dopo decine o centinaia di passaggi; ragionamento visivo verificabile su problemi STEM, rompicapi e grafici.

Le traiettorie di ragionamento visivo usano un interprete Python in un sandbox isolato. Il modello può scrivere ed eseguire codice per ritagliare, ingrandire o trasformare un’immagine, calcolare valori con precisione o verificare risultati intermedi. Le uscite — incluse le immagini generate — diventano nuove osservazioni. Gli autori riportano che, imparando a eseguire più operazioni sulle immagini e a raccogliere più osservazioni, il modello migliora nel ragionamento visivo complesso.

#### 4.2.4 Compiti di ottimizzazione di kernel

Per rafforzare la capacità di ottimizzare kernel GPU, gli autori costruiscono una suite di compiti che va da singoli operatori a mega-kernel fusi, ricavata anche da repository GitHub di alta qualità. Comprende diversi strumenti di programmazione GPU — CUDA, Triton, CuTe DSL, Gluon, ThunderKittens e TileLang — e architetture GPU e formati numerici come BF16, FP8 e FP4.

La ricompensa valuta correttezza e prestazioni. Ogni kernel ha un’implementazione di riferimento PyTorch; se la soluzione supera la soglia d’errore numerico, riceve ricompensa zero. La prestazione viene confrontata con un’implementazione esperta: eguagliarla vale 0,5 e avvicinarsi al limite teorico dell’hardware porta la ricompensa verso 1. Un sistema anti-manipolazione penalizza strategie che sfruttano la ricompensa senza migliorare davvero il kernel, come replay di CUDA graph, cache degli input e riduzione della precisione.

#### 4.2.5 Compiti da assistente personale

Per compiti lunghi da assistente personale vengono create versioni simulate di applicazioni diffuse, come Gmail, Notion, Slack e Canvas. Conservano la semantica essenziale dei servizi reali, ma consentono interazioni riproducibili su larga scala senza API esterne o limiti di richiesta. Su queste applicazioni vengono costruiti flussi professionali realistici in risorse umane, diritto e finanza.

L’agente lavora in un ambiente persistente che evolve su più giorni simulati, con decine di eventi interdipendenti distribuiti tra applicazioni. Un singolo rollout può comportare migliaia di chiamate agli strumenti e milioni di token di contesto. Ogni evento ha criteri di valutazione deterministici o basati su valutatori LLM. Agenti preparano autonomamente il workspace iniziale cercando fonti sul web e trasformandole in un ambiente coerente. Il framework RL modella inoltre flussi di eventi persistenti e i conseguenti cambiamenti dello stato del mondo.

#### 4.2.6 Compiti di esecuzione autonoma

Gli **Autonomous Execution Tasks (AET)** addestrano capacità agentiche di lunga durata con ottimizzazione *verify-in-the-loop*. Ogni compito definisce uno stato iniziale, un obiettivo vincolato, azioni disponibili tramite strumenti, budget di esecuzione e un verificatore indipendente. L’agente vede obiettivo, contesto, vincoli e interfacce di verifica, ma non traiettorie di riferimento o procedure predefinite. Deve scomporre il compito, selezionare strumenti, pianificare, recuperare dagli errori e decidere quando terminare.

La ricompensa dipende dalla valutazione del verificatore sullo stato finale dell’ambiente, non dall’autodichiarazione di completamento. I verificatori coprono ambienti diversi, fra cui la replica di sistemi black-box, la scoperta di fattori quantitativi e la verifica fiscale. L’agente invia soluzioni, riceve feedback dal verificatore e le perfeziona, imparando un ciclo generale di ipotesi, azione, analisi del feedback e adattamento. Per limitare il reward hacking, l’agente è isolato dai verificatori; si combinano verificatori pubblici, che danno feedback diagnostico, e verificatori nascosti su scenari tenuti da parte, con un numero limitato di invii.

#### 4.2.7 Compiti di sviluppo web

La suite di sviluppo web, curata da esperti, copre scenari tipici: prompt che vanno da una descrizione di una riga a specifiche di più paragrafi; prodotti come siti, giochi interattivi, scene 3D/WebGL, visualizzazioni di dati, SVG e applicazioni full-stack. Ogni compito gira in un sandbox containerizzato e usa harness agentici diversi per favorire la generalizzazione.

La ricompensa combina verifiche deterministiche e valutazioni di un modello interno. I controlli deterministici verificano il funzionamento dell’applicazione e, nei compiti di replica, la somiglianza strutturale e a livello di pixel. La ricompensa è azzerata se il progetto non compila, presenta errori o simula l’artefatto invece di implementarlo. Altri modelli ispezionano il codice sorgente o interagiscono con il prodotto generato.

## 5. Infrastruttura

Kimi K3 combina tre problemi di sistema che raramente si presentano insieme: attenzione ibrida KDA, training e inferenza multimodali sparse alla scala dei 3T parametri e carichi agentici con contesti di un milione di token. L’infrastruttura è co-progettata per l’intero ciclo di vita del modello. Kernel KDA ad alte prestazioni e parallelismo sul contesto rendono efficiente la ricorrenza all’interno e tra dispositivi; durante il pre-training si usano bilanciamento degli esperti, riduzione dell’impronta di memoria e sovrapposizione della comunicazione al calcolo; nel RL agentico, gestione gerarchica dello stato e sandbox ripristinabili conservano traiettorie lunghe. In servizio, cache dei prefissi consapevole di KDA, kernel specializzati e pianificazione delle richieste mirano a rendere le prestazioni prevedibili.

### 5.1 Co-progettazione algoritmo-sistema per KDA

KDA sostituisce la KV-cache crescente dell’attenzione softmax con uno stato ricorrente di dimensione fissa $S\in\mathbb{R}^{d_k\times d_v}$. L’aggiornamento seriale rende difficile sfruttare il parallelismo, ma lo stato fisso è economico da trasferire e riutilizzare. Gli autori affrontano il primo problema con kernel fusi all’interno di un dispositivo e KDA Context Parallelism tra dispositivi.

#### 5.1.1 Kernel KDA per diversi regimi

La dipendenza seriale dello stato KDA contrasta con la preferenza della GPU per parallelismo ampio e uniforme e produce colli di bottiglia diversi a seconda della fase.

**Kernel a blocchi per training e prefill.** La forma a blocchi è parallela all’interno del blocco ma seriale tra blocchi, perché lo stato deve propagarsi. Un’esecuzione ingenua alterna calcolo parallelo e propagazione seriale, lasciando inattive le unità di calcolo. FlashKDA, basato su CUTLASS, sovrappone il calcolo intra-blocco alla propagazione dello stato tra blocchi. Divide il lavoro in fasi parallele sui token e in una ricorrenza parallela sulle head, pianificate e ottimizzate separatamente. È usato per training e prefill ed è distribuito come backend di flash-linear-attention.

**Parallelismo del contesto all’interno del dispositivo per il prefill lungo.** Il tensor parallelism divide le head tra dispositivi ma non accorcia la ricorrenza. Con sequenze molto lunghe, un rank che possiede poche head può lasciare inattive molte unità di calcolo. Gli autori osservano che la transizione di stato di ogni segmento della sequenza può essere calcolata indipendentemente dallo stato in ingresso e composta esattamente in seguito. Un pianificatore di parallelismo sul contesto a livello di SM divide quindi la sequenza tra le unità di calcolo di un singolo rank, valuta in parallelo le transizioni dei segmenti e le combina per ricostruire lo stato iniziale corretto di ciascun segmento. Questo parallelismo è interno al dispositivo e non richiede comunicazione fra dispositivi.

#### 5.1.2 KDA Context Parallelism

Il parallelismo sul contesto ha costi di comunicazione diversi per l’attenzione softmax e quella lineare. La softmax deve scambiare blocchi key–value che crescono con la sequenza; l’attenzione lineare trasporta il contesto precedente in uno stato ricorrente fisso. I metodi precedenti per l’attenzione lineare sfruttavano la ricorrenza additiva: ogni rank calcolava lo stato prodotto dai propri token partendo da zero e poi gli stati venivano sommati.

Questa somma diretta non basta per KDA. La delta rule applica una matrice dipendente dal token allo stato in ingresso prima di aggiungere la scrittura corrente; perciò l’effetto di un segmento dipende anche dallo stato che gli arriva e non si ricava dal solo stato locale calcolato da zero.

**KDA Context Parallelism (KCP)** scompone l’effetto di ciascun segmento in due quantità calcolabili localmente: la transizione cumulativa che agisce sullo stato in ingresso e lo stato generato localmente a partire da zero. Le transizioni tra rank sono componibili in modo associativo, quindi gli stati d’ingresso possono essere ricostruiti con una scansione prefissa (*prefix scan*). Ogni rank calcola localmente le proprie due quantità, le scambia con un singolo all-gather e ricostruisce lo stato applicando in ordine le transizioni dei segmenti precedenti. La comunicazione riguarda dunque tensori di dimensione fissa e il calcolo scala linearmente.

### 5.2 Infrastruttura per il pre-training da 3T

Il pre-training combina pipeline parallelism con stadi virtuali, expert parallelism, data parallelism ZeRO-1, sharding dei gradienti Pipeline ZeRO-2 e context parallelism. L’addestramento multimodale nativo alla scala di 3T pone tre problemi principali: carico dei token sbilanciato tra rank EP; attivazioni, gradienti e stati dell’ottimizzatore che superano la memoria disponibile; calcolo molto variabile dell’encoder visivo esposto sul percorso critico. Le sezioni seguenti presentano soluzioni per bilanciamento degli esperti, memoria e encoder multimodale.

#### 5.2.1 Addestramento expert-parallel perfettamente bilanciato

Nei metodi EP convenzionali, i token vengono distribuiti in modo diseguale tra rank. Lo squilibrio rallenta il calcolo e le forme variabili delle attivazioni degli esperti instradati causano frammentazione della memoria. Gli autori propongono **MoonEP**, un metodo EP con esperti ridondanti dinamici che raggiunge un carico perfettamente bilanciato. Nel forward, i router del micro-batch e dello strato corrente determinano gli esperti ridondanti da pianificare e precaricare prima del calcolo; nel backward i gradienti vengono raccolti in un buffer locale e poi riportati ai rank proprietari.

MoonEP richiede che ogni rank riceva esattamente $S\times K$ token, dove $S$ è la lunghezza della sequenza e $K$ il numero di esperti scelti per token. Gli autori dimostrano che un piano bilanciato esiste sempre riservando a ciascun rank al massimo $E/R$ slot di esperti ridondanti, con $E$ esperti totali e $R$ rank EP; il limite è sostanzialmente stretto. Questo evita di fermare il training quando un piano non rispetta un limite manuale di token per rank.

Calcolare l’ottimo esatto a ogni passo sarebbe troppo costoso. Gli autori usano soluzioni esatte offline, ottenute con programmazione lineare intera per casi rappresentativi, come riferimento per un kernel GPU di pianificazione quasi ottimale e a overhead trascurabile. Il bilanciamento semplifica anche la comunicazione: un operatore permute/unpermute fuso pre-calcola la destinazione dei token e li invia direttamente alle posizioni raggruppate per esperto. Nel caso peggiore, DeepEP necessita di un buffer proporzionale a $S\times K\times R$; MoonEP ne usa uno di dimensione fissa $S\times K$.

Poiché ogni rank riceve sempre lo stesso numero di token, le forme del calcolo sono note staticamente: non serve sincronizzare l’host con la GPU a ogni strato per determinarle. Il numero di token per singolo esperto può comunque essere diseguale all’interno del rank; uno scheduler consapevole del carico adatta prima del lancio i parametri del GEMM raggruppato. I GEMM degli esperti condivisi vengono inviati a uno stream separato per sovrapporli ad altri kernel.

#### 5.2.2 Addestramento efficiente in memoria

**Gestore unificato delle attivazioni.** Ogni tensore salvato per il backward è associato a un backend di memorizzazione intercambiabile. Ricalcolo, quantizzazione, offload locale e offload remoto possono essere combinati a granularità di tensore tramite annotazioni, senza legarli al codice del modello. Il ricalcolo avviene a livello di funzione, anche attraverso più strati. La memoria GPU è allocata sullo stream di calcolo principale e gestita in un unico pool, limitando frammentazione e overhead dell’host; le attivazioni vengono precaricate a livello di strato e il trasferimento è sovrapposto al calcolo. In Kimi K3 la maggior parte delle attivazioni usa quantizzazione FP8 a blocchi insieme a offload, mentre gli operatori elemento per elemento sono ricalcolati.

**MoE efficiente in memoria.** Il calcolo del gradiente delle probabilità permutate dipende normalmente dall’uscita del forward. Gli autori trasformano matematicamente il gradiente per dipendere solo dall’attivazione intermedia e dal gradiente a monte, eliminando tale dipendenza con un piccolo costo elemento per elemento. Nel forward del GEMM raggruppato viene salvato soltanto l’ingresso del dispatch; nel backward l’ingresso si ricostruisce ricalcolando il dispatch. Parte della comunicazione può sovrapporsi al backward del GEMM, risparmiando memoria delle attivazioni.

**Attention Residual efficiente in memoria.** La rappresentazione del blocco viene generata una volta al confine dello strato e condivisa dagli strati successivi. Il calcolo AttnRes è racchiuso in checkpointing, così le attivazioni conservate per il backward sono equivalenti a quelle della residual standard. Con pipeline parallelism si trasferiscono tra stadi soltanto i blocchi appena generati, che vengono liberati a fine micro-batch.

**Bilanciamento delle attivazioni tra rank di pipeline.** Con la pianificazione 1F1B intercalata, le attivazioni residenti non sono distribuite uniformemente tra rank. Per evitare errori out-of-memory, alcune attivazioni vengono spostate nella memoria di altri rank PP tramite Mooncake Transfer Engine.

**Sharding e offload dei gradienti Pipeline ZeRO-2.** I gradienti sono suddivisi tra rank data-parallel e conservati in memoria CPU, riducendo il picco di memoria GPU. Dopo la riduzione tra rank DP, i gradienti vengono accumulati negli shard CPU; sulla GPU resta un buffer doppio.

**Ortogonizzazione Muon via P2P.** Muon richiede la matrice intera per l’ortogonalizzazione Newton–Schulz, mentre l’ottimizzatore distribuito conserva shard dei parametri su rank diversi. Invece di eseguire un all-gather dell’intero buffer su ogni rank, ciascun rank riceve via peer-to-peer solo gli shard di cui è proprietario. Calcolo e comunicazione sono messi in pipeline su buffer di porzioni del modello, riducendo memoria e volume di comunicazione.

#### 5.2.3 Ottimizzazione dell’encoder multimodale

**Context parallelism dinamico nell’encoder multimodale.** Immagini grandi e video lunghi aumentano il costo dell’encoder visivo e creano squilibri tra dispositivi. Una singola immagine grande viene divisa lungo la dimensione dei patch tra più dispositivi; l’attenzione raccoglie le key–value tra rank CP. Ogni gruppo CP viene inoltre diviso in sotto-gruppi per distribuire più immagini grandi in modo bilanciato. Ciò riduce latenza e squilibrio di carico, permettendo di nascondere il calcolo visivo rimanente nei tempi morti della pipeline.

**Calcolo dell’encoder nei tempi morti della pipeline.** Nel programma intercalato 1F1B, i forward testuali dei primi micro-batch sono pianificati all’inizio e i backward degli ultimi finiscono alla fine. Gli autori sfruttano questa struttura per scomporre il calcolo ViT: i forward dei primi micro-batch vengono eseguiti subito, quelli rimanenti e i backward vengono pianificati nei *bubble* della pipeline. In questo modo gran parte del costo dell’encoder visivo viene nascosto.

### 5.3 Infrastruttura per RL agentico su contesti da 1M token

Scalare il RL agentico di Kimi K3 a contesti da un milione di token con un budget di calcolo limitato rende l’efficienza delle risorse essenziale. Il sistema combina infrastruttura per training e rollout lunghi con sandbox ripristinabili per interazioni agentiche di lunga durata.

#### 5.3.1 Infrastruttura RL per contesti lunghi

Il RL co-locato permette di mantenere un esperimento con contesto da 1M entro alcune centinaia di GPU; i rollout parziali riducono la latenza causata dalle traiettorie lunghissime. Tuttavia, conservare le KV-cache delle traiettorie lunghe richiede molta DRAM e compete con gli stati necessari all’addestramento. Anche prefill e decoding richiedono una gestione attenta dei prefissi e delle richieste.

**Pool esterno di KV-cache.** Un cache miss di prefisso è molto costoso con un milione di token. I rollout parziali possono far iniziare un’iterazione con molte richieste di prefill lunghe e incompiute; il decoding speculativo aumenta inoltre il ricambio dei blocchi di prefisso. Per questo gli autori separano la conservazione dei prefissi dalla loro residenza in GPU: i blocchi attivi restano nella KV-cache GPU, mentre i prefissi riutilizzabili ma inattivi vengono scritti in DRAM CPU solo quando espulsi dalla GPU e precaricati prima del riuso. Gli stati KDA vengono spostati insieme ai blocchi KV corrispondenti. Gli stati di training (pesi e stati dell’ottimizzatore) vengono spostati su NVMe dopo un’iterazione RL per liberare DRAM durante i rollout; il pool esterno viene rilasciato prima di riprendere il training.

**Scheduler con throttling automatico del rollout.** Il contesto cresce durante una traiettoria; fissare la concorrenza sulla lunghezza media dell’intera traiettoria è difficile e troppo prudente all’inizio. Una concorrenza eccessiva, d’altra parte, può saturare la KV-cache verso la fine e provocare preemption. Lo scheduler di richieste LLM usa quindi segnali runtime — richieste attive e in coda, utilizzo della KV-cache — per regolare dinamicamente quante richieste inviare al motore d’inferenza. Così mantiene elevato l’utilizzo iniziale e riduce la concorrenza quando la pressione sulla cache cresce.

**Riutilizzo dei buffer di gradiente per modelli non-policy.** La loss RL può richiedere forward di modelli di riferimento che non vengono addestrati e sono troppo grandi per restare sempre in GPU. I loro pesi sono conservati in CPU e trasferiti temporaneamente nei buffer FP32 dei gradienti del modello policy. Con ZeRO-2 ogni GPU mantiene buffer solo per due chunk virtuali di pipeline: un buffer serve il forward corrente, l’altro precarica il chunk seguente. Questo riusa memoria già allocata ed evita frammentazione aggiuntiva.

#### 5.3.2 Infrastruttura dei sandbox

Per il post-training e la valutazione vengono usati diversi runtime isolati: container tradizionali, sandbox GPU e AgentENV, un nuovo runtime basato su microVM.

AgentENV è progettato per carichi di lavoro agentici e ha tre obiettivi:

- **Sandbox isolato e fedele.** Agenti più capaci esplorano più aggressivamente e possono tentare di manipolare la ricompensa. I container tradizionali hanno causato panic del kernel e deadlock in alcuni esperimenti. Le microVM isolate tramite Firecracker consentono un ambiente più simile a quello reale — montare dischi, lanciare container o macchine virtuali — con isolamento maggiore.
- **Ciclo di vita flessibile.** Sono supportati checkpoint incrementali e ripristino, salvando solo le pagine di memoria modificate dall’ultimo checkpoint. La pausa e ripresa liberano risorse mentre l’agente attende una risposta del modello; il *fork* crea una copia esatta per valutare la ricompensa senza effetti collaterali; gli snapshot periodici permettono di recuperare dagli errori.
- **Efficienza e densità.** Nei carichi di lavoro possono essere creati in pochi secondi decine di migliaia di sandbox con immagini diverse. Il formato OverlayBD, un driver ublk personalizzato, condivisione dello storage e trasporto P2P consentono avvii su larga scala in meno di un secondo. Copy-on-write e ottimizzazioni della cache delle pagine riducono la memoria; in casi reali l’overcommit arriva a 6,5×.

Durante training e valutazione di Kimi K3 sono stati creati 51.219.741 sandbox, usando 1.505.678 immagini.

### 5.4 Inferenza e servizio online

In produzione l’architettura ibrida KDA–MLA mantiene due cache fondamentalmente diverse, che devono essere gestite insieme su contesti da un milione di token. I nuovi moduli e gli esperti molto sparsi richiedono kernel specializzati; il costo delle richieste può variare di tre ordini di grandezza. Il sistema affronta il problema a tre livelli: cache di prefissi che coordina stato ricorrente KDA e KV-cache MLA; kernel dedicati sul dispositivo; pianificazione a livello di flotta, consapevole della cache e del budget delle richieste.

#### 5.4.1 Gestione della cache dei prefissi consapevole di KDA

La cache MLA cresce con la sequenza ed è paginata per token; lo stato ricorrente KDA è fisso e ha una copia per richiesta. Una cache di prefisso è riutilizzabile solo se entrambi possono essere ripristinati allo stesso confine. Gli autori collocano gli stati KDA nello stesso pool di pagine usato dalla KV-cache MLA, unificando allocazione, conteggio dei riferimenti ed espulsione. In ogni pagina, gli stati delle head sono contigui, per trasferirli tra nodi senza riorganizzazione GPU anche quando i nodi di prefill e decoding usano gradi TP diversi.

La normale cache a hash riutilizza solo blocchi fisici completi. Questo è inefficiente per KDA: uno stato ricorrente è grande e può essere salvato solo a confini radi, per cui il blocco condiviso dovrebbe essere di 1024–6144 token. Con blocchi così grandi, richieste più brevi non possono riutilizzare prefissi. Gli autori separano perciò la granularità fisica da quella di hash: per esempio, hash ogni 512 token all’interno di pagine fisiche da 6144 token; gli stati KDA vengono salvati solo ad alcuni confini hash, spesso ai confini dei turni di conversazione.

Durante il prefill, una pagina MLA parzialmente riempita viene registrata con l’hash concatenato del suo ultimo blocco hash completo. Ogni hash certifica l’intero prefisso precedente. Il kernel KDA conserva lo stato all’ultimo confine hash elaborato; checkpoint intermedi superati vengono riciclati, mentre quelli utili tra richieste vengono mantenuti. I checkpoint sono copie immutabili: al cache hit lo stato viene copiato nello stato privato della richiesta e i nuovi checkpoint vengono scritti in slot separati.

La ricerca del prefisso avviene in due fasi: MLA trova i blocchi fisici completi e, al primo blocco mancante, cerca i confini hash interni; KDA richiede un checkpoint corrispondente in tutti i gruppi di cache KDA. Il riuso è quindi possibile a qualunque confine di 512 token, non necessariamente a un confine di blocco fisico. Per coerenza durante la pianificazione concorrente, i blocchi usati vengono fissati prima di allocare copie private; i blocchi appena copiati non vengono resi visibili prima del completamento della copia; l’espulsione di un checkpoint in un gruppo invalida atomicamente i corrispondenti negli altri.

#### 5.4.2 Kernel ad alte prestazioni

**KDA.** In decoding, il collo di bottiglia è aggiornare in-place lo stato ricorrente. Questo crea un problema con la decodifica speculativa: se alcuni token draft vengono rifiutati, lo stato è già avanzato e non è semplice tornare indietro. Conservare uno snapshot a ogni posizione draft moltiplicherebbe il traffico di stato. Gli autori salvano invece le proiezioni degli input draft, molto più piccole, e ricostruiscono on-chip gli stati dei token accettati. Un kernel fuso esegue la convoluzione breve, normalizzazione, gate, ricorrenza KDA e normalizzazione d’uscita; la latenza di verifica cresce sublinearmente con il numero di token verificati.

**Block AttnRes.** Il kernel esegue prima un passaggio inter-blocco che legge le rappresentazioni memorizzate, poi combina per ogni strato la somma parziale intra-blocco tramite un merge della softmax online. Nel prefill si usa sequence parallelism per evitare di materializzare le stesse rappresentazioni su ogni rank TP. Nel decoding, il calcolo inter-blocco viene eseguito su uno stream secondario, sovrapposto al calcolo indipendente; il merge intra-blocco e RMSNorm vengono fusi con l’all-reduce TP.

**Stable LatentMoE.** Per ridurre overhead dei GEMM latenti, la proiezione verso lo spazio latente viene fusa con il router; le matrici dei pesi latenti sono suddivise tra rank e l’all-gather d’uscita è fuso nell’epilogo del GEMM. La comunicazione risultante viene sovrapposta ad altri operatori, per esempio il calcolo degli esperti condivisi. Per piccoli batch, i GEMM raggruppati degli esperti sono limitati dalla lettura dei pesi in memoria; il kernel di decoding usa quindi un approccio token-centrico, in cui ogni warp elabora un neurone d’uscita e legge direttamente i pesi necessari. La disposizione dei pesi viene permutata una volta offline per ridurre il costo di dequantizzazione a runtime.

#### 5.4.3 Pianificazione a livello di flotta

Oltre alla singola istanza, un cache miss di prefisso costa molto più di un hit e una raffica di richieste da un milione di token può bloccare quelle brevi. Gli autori propongono due politiche: affinità consapevole della cache, che invia ogni sessione al cluster che possiede il suo prefisso, e controllo degli accessi basato su budget, che assegna risorse separate a classi di richieste diverse.

**Pianificazione con affinità alla cache.** Un input di programmazione tipico può contenere un prefisso di 400K token, ma richiedere solo 4K token di nuovo prefill. Un hit evita quindi di ricalcolare quasi tutto il prefisso. La sessione viene indirizzata al cluster che contiene la cache, perché trasferirla tra cluster è molto più lento che tra dispositivi dello stesso cluster. Per limitare l’impatto di un guasto, ogni sessione viene associata a un cluster primario e a uno secondario preassegnato. Il secondario non ha la cache del prefisso e deve ricalcolarla in caso di failover, ma l’hashing coerente distribuisce questo lavoro tra molti cluster.

**Controllo degli accessi per budget.** Il traffico di produzione mescola richieste inferiori a 2K token e richieste fino a 1M: il costo per richiesta può differire di circa tre ordini di grandezza. Pianificare in base a una “richiesta media” non funziona; una raffica di richieste lunghe può saturare il calcolo e peggiorare il tempo al primo token (TTFT) anche per quelle brevi. Il sistema assegna quindi budget di risorse separati alle classi di richieste, così il traffico lungo non può consumare la capacità riservata alle altre classi e violarne gli SLO.

## 6. Valutazioni

### 6.1 Risultati principali

#### 6.1.1 Benchmark e configurazione

La valutazione copre quattro assi: ragionamento e conoscenza; programmazione; capacità agentiche; visione. Tra i benchmark figurano GPQA Diamond, CritPt, AA-LCR, Humanity’s Last Exam (HLE-Full), DeepSWE, ProgramBench, Terminal-Bench 2.1, FrontierSWE, SWE-Marathon, BrowseComp, DeepSearchQA, ResearchRubrics, Toolathlon-Verified, MCPMark-Verified, AutomationBench, JobBench, OSWorld, WorldVQA, OmniDocBench, Video-MME, MMVU e MMMU-Pro.

Il confronto include Claude Fable 5, GPT-5.6 Sol, Claude Opus 4.8, GPT-5.5 e GLM-5.2. Tutti i modelli sono valutati al massimo livello di ragionamento, salvo GPT-5.5, impostato su “xhigh”. Kimi K3 usa effort “max” e temperatura 1. Per i compiti a singolo passaggio viene usato top-p 0,95; per quelli agentici top-p 1,0. I risultati provenienti da leader-board o valutatori terzi usano invece i rispettivi protocolli, che possono differire.

#### 6.1.2 Risultati

Kimi K3 ottiene 93,5% su GPQA Diamond. Su HLE-Full raggiunge 43,5% senza strumenti e 56,0% con strumenti; su CritPt 23,4%, lasciando margine soprattutto nei compiti di ricerca di livello avanzato.

Nel coding ottiene 77,8% su ProgramBench, 88,3% su Terminal-Bench 2.1, 81,2% su FrontierSWE e 42,0% su SWE-Marathon. Su DeepSWE raggiunge 67,5%. Nel dominio agentico ottiene 91,2% su BrowseComp, F1 95,0 su DeepSearchQA, 94,5% su MCPMark-Verified, 30,8% su AutomationBench e 33,4% su τ3-Banking. È competitivo anche nel lavoro professionale e nell’uso del computer, pur senza guidare tutte le classifiche.

Le capacità visive sono rafforzate dagli strumenti Python: su Math-Vision il punteggio passa da 94,3% a 97,8%, e su ZeroBench-main (pass@5) da 23% a 41%. Il modello ottiene inoltre 91,1% su OmniDocBench e 51% su WorldVQA.

### 6.2 Valutazioni interne

Il gruppo mantiene benchmark interni aggiornati per misurare aree meno coperte dalle valutazioni pubbliche. Essi riguardano esperienza di programmazione, agenti generali e conversazione: fra gli esempi, Kimi Code Bench, Webdev Bench, 24/7 ClawBench, MIRA, Kimi Autonomous Execution Tasks, Agentic Vision Bench, Swarm Bench, Deep Research Bench, Finance Bench, DECK Bench e Agent Behavior Bench.

I risultati mostrano punti forti nell’orchestrazione, nella ricerca approfondita e nel coding. Kimi K3 guida Swarm Bench (76,3) e Deep Research Bench (90,0), ottiene buoni risultati nell’esperienza di coding e nel benchmark Webdev, dove valutatori esperti lo preferiscono a Claude Opus 4.8 con un margine netto di 31 punti fra vittorie e sconfitte. Restano più deboli Agent Behavior, MIRA, 24/7 ClawBench, Agentic Vision e Knowledge Work Vision. Gli autori sottolineano che questi benchmark vengono usati per individuare i punti deboli e orientare i successivi cicli di dati e training.

#### 6.2.1 Valutazione della sicurezza informatica

La valutazione distingue due livelli di rischio: individuare vulnerabilità riproducibili (Tier 1) e costruire un exploit completo (Tier 2). Nel primo livello, su sistemi ampiamente usati e codice interno, gli autori riferiscono centinaia di vulnerabilità candidate; circa il 70% di quelle sottoposte a revisione umana è stato confermato, comprese 16 vulnerabilità prima sconosciute in sei progetti.

Nel secondo livello, una suite interna di 36 compiti comprende 16 obiettivi in software user-space e 20 exploit per il kernel Linux in ambienti QEMU. Kimi K3 ne risolve 14 (38,9%), contro 8 (22,2%) di GLM-5.2; dieci successi di K3 provengono dal ramo user-space. Gli errori ricorrenti includono l’incapacità di completare l’ultimo tratto di una catena d’attacco, la scelta di strategie poco adatte alle mitigazioni, cicli di debugging improduttivi e verifica insufficiente del risultato.

Una valutazione indipendente congiunta dell’UK AI Security Institute e del CAISI statunitense riporta 32% contro 24% su ExploitBench e 17 contro 11 passaggi in una rete aziendale simulata da 32 passaggi. K3 non ha ottenuto esecuzione arbitraria di codice in nessuno dei 41 compiti riportati da quella prova. Gli autori considerano i risultati un limite inferiore delle capacità misurate e dichiarano che la valutazione andrà ripetuta nelle versioni future.

### 6.3 Valutazioni di terze parti

Alla data riportata nel paper, Artificial Analysis assegna a Kimi K3 57,1 nell’Intelligence Index v4.1, quarto su 580 modelli; Vals AI lo colloca secondo su 39 nel Vals Index, con 74,7%. Nelle arene basate sulle preferenze umane è primo su 99 nella WebDev Arena (1.678 Elo), ottavo su 200 nella Text Arena e quarto su 37 nella Agent Arena. Le classifiche Elo variano con l’arrivo di nuovi voti e modelli.

### 6.4 Efficienza dei costi

Il paper confronta punteggio e costo per compito su Kimi Code Bench 2.0, BrowseComp, GDPval-AA v2 e AA-Briefcase. Su BrowseComp K3 ottiene il punteggio migliore, 91,2%, a circa 2,03 dollari per compito: circa metà del costo riportato per GPT-5.6 Sol e molto meno dei modelli Claude alla massima intensità. Su Kimi Code Bench è a quattro punti da Claude Fable 5 con il 38% del suo costo; su GDPval-AA v2 è entro 50 punti Elo da GPT-5.6 Sol con costo inferiore del 13%. Gli autori concludono che K3 si trova vicino alla frontiera costo-prestazioni nei quattro benchmark considerati.

## 7. Casi di studio

**Ottimizzazione di kernel GPU.** In sandbox configurati allo stesso modo, ciascun modello può dedicare fino a 24 ore a profilazione, riscrittura e misurazione di quattro kernel. K3 riduce la latenza di AttnRes da 283,6 ms a 114,4 ms, e i tempi di DSA e KDA rispettivamente del 55,1% e del 73,6%; su MLA supera metà del picco teorico di TFLOPS. Nel complesso, i risultati sono paragonabili a Claude Fable 5 e superano quelli degli altri modelli confrontati.

**Sviluppo di un compilatore GPU.** K3 ha realizzato MiniTriton, un compilatore compatto in stile Triton con frontend Python, sistema di layout, passaggi MLIR e generazione PTX. Il progetto include una libreria di tensori, autograd, moduli neurali, primitive distribuite e sparse. Su una GPU NVIDIA L20 supera PyTorch eager e torch.compile nella media geometrica della suite considerata; il percorso matmul Tensor Core si avvicina a cuBLAS per le forme più grandi. Il compilatore addestra inoltre un GPT end-to-end con una curva di loss simile al riferimento PyTorch.

**Progettazione di chip.** In una prova autonoma di 48 ore, K3 ha progettato e verificato con strumenti EDA open source un prototipo di chip d’inferenza da 4 mm², con celle standard Nangate45. Il progetto chiude il timing a 100 MHz e la simulazione RTL supera 8.700 token al secondo. Il codice RTL è indicato nel paper come disponibile su GitHub.

**Ricerca scientifica.** Per riprodurre relazioni universali in astrofisica computazionale, K3 ha esaminato oltre 20 articoli, implementato la pipeline numerica, valutato più di 300 equazioni di stato, individuato incongruenze nelle formule pubblicate, scritto oltre 3.000 righe di Python e prodotto una dashboard HTML in circa due ore.

**Lavoro professionale.** In un caso, K3 ha creato un sito di ricerca interattivo sulla storia dell’industria degli ASIC per l’AI, consultando 87 rapporti trimestrali e 99 PDF originali (oltre 11.000 pagine), con più di 2.800 ricerche web e 1.100 interrogazioni al terminale. In un altro, ha analizzato 391 eventi di onde gravitazionali con oltre 20 sotto-agenti, producendo visualizzazioni, tabelle e una sintesi della letteratura.

**Montaggio video e motion design.** Grazie alle capacità multimodali native, K3 ha prodotto un video esplicativo animato della propria architettura e montato un teaser da 56 clip, includendo selezione, sincronizzazione precisa con la musica, trattamento audio e revisioni successive.

## 8. Conclusione

Presentiamo Kimi K3, un modello Mixture-of-Experts aperto da 2,8 trilioni di parametri, con capacità visive native e contesto fino a un milione di token, basato su Kimi Delta Attention e Attention Residuals. Il modello ottiene prestazioni di frontiera in coding a lungo orizzonte, compiti agentici, conoscenza, ragionamento e visione. Pur restando distanze rispetto ai più forti modelli proprietari, gli autori lo considerano una nuova frontiera aperta e auspicano che favorisca ricerca, distribuzione e innovazione.

## Appendici

### A. Contributi

Il paper elenca i collaboratori in ordine alfabetico per cognome. I nomi propri non si traducono; per mantenere leggibile questa versione, l’elenco dei nomi resta quello del documento originale.

### B. Dettagli di Sigmoid Tanh Unit GLU

SiTU-GLU mira a limitare il prodotto della SwiGLU senza perdere la forma caratteristica di Swish: risposta quasi lineare vicino allo zero e coda negativa che tende a zero. Con valori di ingresso scalari vicini all’origine,

\[
\beta\tanh\left(\frac{z}{\beta}\right)=z+O\left(\frac{z^3}{\beta^2}\right).
\]

Quindi SiTU-GLU coincide con SwiGLU al primo ordine vicino all’origine e la recupera puntualmente quando $\beta_1,\beta_2\to\infty$. Poiché $|\tanh(z)|<1$ e $0<\operatorname{Sigmoid}(z)<1$, ogni coordinata d’uscita è limitata in valore assoluto da $\beta_1\beta_2=100$ per $\beta_1=4$ e $\beta_2=25$. Rispetto al taglio netto dei valori, il limite morbido mantiene gradienti non nulli anche vicino alla saturazione.

### C. Derivazione del Quantile Balancing

Sia $s\in\mathbb{R}^{m\times n}$ la matrice dei punteggi del router per $m$ token e $n$ esperti; ogni token sceglie esattamente $k$ esperti. Si cerca l’assegnamento binario $x_{i,j}$ che massimizza la somma dei punteggi, imponendo che ogni token sia assegnato a $k$ esperti e che ogni esperto riceva $mk/n$ token (assunto intero).

Rilassare i vincoli binari a $x_{i,j}\in[0,1]$ non cambia l’ottimo: il politopo di assegnamento bipartito ha vertici interi. Introducendo moltiplicatori duali $\alpha_i$ per i vincoli dei token e $\beta_j$ per quelli degli esperti, il problema duale convesso è

\[
\min_{\alpha,\beta}\;\sum_{i,j}\max(0,s_{i,j}-\alpha_i-\beta_j)+k\sum_i\alpha_i+\frac{mk}{n}\sum_j\beta_j.
\]

Gli autori minimizzano alternatamente rispetto ai due gruppi di variabili. Fissati i valori $\beta$, la soglia ottima del token $i$ è il quantile $1-k/n$ dei suoi punteggi corretti $s_{i,:}-\beta$; fissati gli $\alpha$, la soglia dell’esperto è lo stesso quantile lungo l’asse dei token. In forma operativa, si inizializza $\beta=0$, si aggiorna $\alpha$ con il quantile per token, si aggiorna $\beta$ con il quantile per esperto e si ripete. Infine si assegnano a ogni token i Top-k esperti secondo $s_{i,j}-\beta_j$.

In inferenza basta mantenere il bias degli esperti, $b=-\beta$: non serve calcolare i quantili. Il gradiente della sottoproblematica per l’esperto è la differenza tra carico obiettivo e carico osservato. Un aggiornamento basato solo sul segno di tale gradiente è simile al bilanciamento senza loss ausiliaria; QB usa invece il minimo esatto per coordinata, senza un iperparametro simile al learning rate.

### D. Stima dei quantili tramite istogrammi

Calcolare un quantile esatto su tutti i token globali di un passo sarebbe troppo costoso. Il metodo mantiene quindi un istogramma per esperto. Si accumulano localmente i conteggi dei margini corretti nei micro-batch e poi si effettua un solo all-reduce dei conteggi per esperto e bin. Il quantile viene ricavato dal primo bin la cui somma cumulativa raggiunge il carico obiettivo, con interpolazione lineare all’interno del bin.

Gli score del router sono in $(0,1)$ e l’intervallo dei bin si adatta ai bias correnti. Con 1.000 bin, l’errore di quantizzazione è limitato all’ampiezza di un bin, che in pratica è di pochi millesimi; gli autori non osservano squilibri residui misurabili. La comunicazione ha dimensione fissa rispetto al numero di token ed è molto più economica dello scambio dei margini grezzi. Poiché i conteggi si sommano, l’istogramma globale è equivalente a quello calcolato sull’intero batch e non alla media dei quantili per rank.

### E. Dimostrazione del limite superiore generale di MoonEP

Sia $m_r(P)$ il numero di esperti ridondanti assegnati al rank $r$ nel piano $P$, e sia $M(I)=\min_P\max_r m_r(P)$ per una data uscita del router $I$. Gli autori dimostrano che $M(I)\le E/R$, con $E$ esperti e $R$ rank EP, e che il limite è sostanzialmente stretto: esistono casi in cui

\[
M(I)=\left\lceil\frac{E(R-1)}{R^2}\right\rceil\approx\frac ER.
\]

Per il limite superiore, si parte lasciando ogni rank con i propri token locali. Si trasferiscono poi token dai rank sovraccarichi a quelli sottocarichi fino a portare ciascun rank esattamente a $S\times K$ token. Ogni rank sottocaricato viene riempito una sola volta; i token remoti di un rank provengono quindi da un solo altro rank. Questi token coinvolgono al massimo $E/R$ esperti locali, da cui il limite.

Per mostrare che il limite è quasi raggiunto, si costruisce un caso in cui gli esperti del rank 0 non ricevono token e quelli degli altri $R-1$ rank si dividono uniformemente tutti i token. Il rank 0 deve allora ricevere token remoti che coinvolgono almeno $\lceil E(R-1)/R^2\rceil$ esperti distinti. Per $R$ grande, tale quantità si avvicina a $E/R$.

### F. Formato delle conversazioni

Il template Kimi K3 è progettato per essere estensibile, richiedere poco fine-tuning di allineamento e agevolare il decoding. Usa XTML, un formato simile a XML in cui i confini strutturali sono token speciali espliciti: `[open]`, `[sep]`, `[close]` e `[end_of_msg]`. Un elemento ha la forma `[open]tag attributo="valore"[sep] ... [close]tag[sep]`.

**Messaggi e zone.** Il contesto contiene messaggi di input (system, user, assistant e tool) e messaggi di opzione. Le opzioni globali, come dichiarazioni degli strumenti e livello di ragionamento, precedono la conversazione; le opzioni per una singola richiesta, come `tool_choice` e `response_format`, la seguono per non invalidare la cache KV della cronologia. Un messaggio di opzione inserito durante la conversazione può aggiungere strumenti dinamicamente senza ricostruire il contesto precedente.

**Canali.** Il corpo di un messaggio dell’assistente è organizzato in canali: `think` per il ragionamento, `response` per la risposta visibile e `tools` per le chiamate agli strumenti. La modalità è indicata dal prefisso di generazione: `[open]think[sep]` oppure `[open]response[sep]`. Il modello conserva sempre il canale di ragionamento nella cronologia in modalità thinking, anche quando è vuoto; in modalità instruct conserva i canali response e tools.

**Chiamate agli strumenti.** Ogni chiamata nel canale tools specifica strumento e indice; i risultati riportano gli stessi identificatori per associare senza ambiguità risposta e chiamata, anche in parallelo. Gli argomenti sono tipizzati: le stringhe restano testo, mentre gli altri tipi JSON sono serializzati in forma compatta. Un blocco JSON di ripiego è previsto per gli input non scomponibili in argomenti tipizzati; non compare nelle uscite del modello e la relativa loss è mascherata durante il training.

**Livello di ragionamento e opzioni.** L’effort è comunicato con un messaggio globale `thinking-effort`, collocato dopo la dichiarazione degli strumenti e prima degli input. Il formato prevede i livelli low, medium, high e max, dei quali Kimi K3 ne supporta un sottoinsieme. Opzioni quali `tool_choice`, `response_format` e `thinking-effort` vengono tradotte in brevi istruzioni in linguaggio naturale, non in sintassi speciale dedicata. Gli autori ritengono che ciò riduca il costo di allineamento e faciliti l’introduzione di nuove opzioni.

## Bibliografia

La bibliografia non è stata ricopiata né tradotta: per titoli, autori, numerazione delle citazioni e collegamenti si rimanda al PDF originale. Anche l’elenco nominativo dei collaboratori dell’appendice A non viene ripetuto, poiché i nomi restano invariati.
