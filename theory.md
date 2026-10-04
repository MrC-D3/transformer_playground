# Teoria del Transformer e del training

Questo documento parte dai concetti fondamentali e arriva all'implementazione
di `transformer_playground/transformer.h`, usata da `main.cpp`. L'esempio usa
un Transformer encoder molto piccolo, scritto in C++ senza librerie esterne, che
classifica parole ASCII come esistenti o non esistenti.

## 1. AI, machine learning, deep learning e modelli linguistici

**Intelligenza artificiale (AI)** è un nome generale per tecniche che fanno
svolgere a un computer compiti che associamo all'intelligenza: riconoscere
immagini, tradurre, classificare testi, trovare anomalie o prendere decisioni.

**Machine learning** è un modo di costruire questi sistemi: invece di scrivere
tutte le regole a mano, forniamo esempi e lasciamo che il programma impari
alcune regole dai dati.

**Deep learning** è machine learning basato su reti neurali con molti strati.
Una rete neurale trasforma numeri in altri numeri usando parametri, cioè valori
modificati durante l'apprendimento.

Un **modello linguistico** lavora con il linguaggio e spesso cerca di prevedere
il token successivo:

```text
Il gatto beve il ___ -> latte
```

Un **LLM** (*Large Language Model*) è un modello linguistico grande, addestrato
su molti testi. Molti LLM usano Transformer, ma non tutti i sistemi di AI sono
Transformer e non tutti i Transformer sono LLM.

### Dove sono i neuroni in un Transformer?

Se il Transformer è una rete neurale, è naturale chiedersi dove siano i suoi
neuroni. La risposta breve è: il Transformer è una rete neurale, ma non è
costruito rappresentando graficamente un neurone alla volta. Usa soprattutto
vettori, matrici e operazioni numeriche eseguite in parallelo.

Un neurone tradizionale riceve alcuni numeri, li combina con pesi appresi e
produce un numero, spesso dopo una funzione non lineare:

```text
output = funzione(w1*x1 + w2*x2 + ... + b)
```

Una rete neurale contiene molti di questi elementi organizzati in strati.
Durante il training, i **pesi** vengono modificati per fare in modo che le
trasformazioni producano risultati sempre più utili al compito.

Nel Transformer le stesse idee vengono applicate a molti valori
contemporaneamente, usando matrici. Per questo è più utile parlare di **vettori
di attivazioni**:

```text
un carattere -> un vettore di d_model numeri
```

Se `d_model = D`, la rappresentazione interna di un carattere contiene `D`
attivazioni. Ciascuna può essere vista, in modo informale, come l'uscita di una
unità della rete. Non significa però che ogni dimensione abbia un significato
semplice e fisso, come “è una vocale”: le caratteristiche utili vengono apprese
e spesso sono distribuite su più dimensioni.

La differenza rispetto al disegno scolastico di una rete neurale è quindi solo
nel modo in cui l'architettura è organizzata e descritta. Non vediamo una fila
di neuroni isolati perché il Transformer lavora soprattutto con matrici e
vettori, ma le sue trasformazioni contengono comunque moltissime operazioni
equivalenti a combinazioni tra neuroni.

## 2. Da una sequenza a una matrice di numeri

Un Transformer non lavora direttamente con parole o concetti: riceve una
matrice numerica. Se la sequenza contiene `N` elementi e ogni elemento è un
vettore di dimensione `d_model`, la forma è:

```text
N righe × d_model colonne
```

Nel caso testuale, ogni riga può rappresentare un token. Un token può essere
una parola intera, una parte di parola, un segno di punteggiatura o un simbolo
speciale. Non è necessariamente una parola completa.

Nel progetto, i token sono i caratteri ASCII della parola. Ogni carattere viene
convertito in una riga della tabella di character embedding:

```text
'c' -> [0.2, -0.1, 0.7, ...]  // D dimensioni
'a' -> [0.4,  0.3, 0.1, ...]
```

La tabella ha forma `128 × D`: una riga per ogni carattere ASCII e `D`
coordinate apprendibili per carattere. Non c'è un tokenizer linguistico o un
vocabolario di parole; ogni carattere ASCII è direttamente un token.

### Vettori e dimensioni

Una riga è un vettore. Le colonne sono coordinate numeriche comuni a tutti gli
elementi:

```text
          dim. 0   dim. 1   dim. 2
token 0     0.2      0.7     -0.1
token 1    -0.4      0.3      0.8
```

Nel caso di dati grezzi, una colonna può avere un significato esplicito, come
temperatura o velocità. In un embedding o in una rappresentazione interna del
Transformer, invece, le dimensioni sono coordinate latenti: normalmente non
hanno un significato umano isolato. È la combinazione delle dimensioni a
rappresentare pattern utili.

## 3. Embedding e posizione

Nel testo un token id è soltanto un indice, per esempio:

```text
"gatto" -> 42
```

Il modello usa l'id per recuperare una riga da una tabella di embedding:

```text
embedding[42] -> [0.2, -0.7, 0.4, 1.1]
```

L'embedding è la rappresentazione iniziale del token. Non indica la sua
posizione nella sequenza.

### Vocabolario, dimensione e numero di combinazioni

La dimensione del vocabolario e la dimensione dell'embedding sono concetti
diversi. Se il vocabolario contiene soltanto due token, per esempio `(` e `)`,
e scegliamo embedding di dimensione `D`, la tabella contiene due vettori:

```text
embedding["("] = [a1, a2, ..., aD]
embedding[")"] = [b1, b2, ..., bD]
```

La sua forma è quindi:

```text
numero di token × dimensione dell'embedding = 2 × D
```

Due occorrenze dello stesso token recuperano inizialmente lo stesso vettore.
Per esempio, prima di aggiungere l'informazione posizionale, la sequenza
`(())` viene rappresentata così:

```text
embedding["("]
embedding["("]
embedding[")"]
embedding[")"]
```

Non vengono memorizzate tutte le possibili combinazioni di valori delle `D`
dimensioni. Se ogni dimensione potesse assumere `N` valori discreti, lo spazio
teorico conterrebbe `N^D` vettori, ma la tabella ne contiene soltanto due. I
valori dell'embedding sono inoltre numeri reali appresi, non simboli scelti da
un piccolo insieme di valori prefissati.

Dopo l'aggiunta del positional encoding, due occorrenze uguali in posizioni
diverse non hanno più necessariamente la stessa rappresentazione:

```text
rappresentazione = embedding del token + vettore della posizione
```

Infine la self-attention trasforma ulteriormente ogni vettore usando il
contesto. Due parentesi aperte uguali possono quindi avere rappresentazioni
diverse non solo perché occupano posizioni diverse, ma anche perché sono
circondate da sequenze diverse.

La dimensione `D` non indica quanti token esistono: indica quante coordinate
latenti vengono usate per rappresentare ciascun token. Aumentare `D` permette
di rappresentare più caratteristiche contemporaneamente, ma aumenta anche il
numero di parametri e il costo del modello.

### Positional encoding

La self-attention deve ricevere anche l'ordine dei token. Senza informazione
posizionale, sequenze come queste conterrebbero gli stessi elementi ma in un
ordine indistinguibile:

```text
il cane morde l'uomo
l'uomo morde il cane
```

Il Transformer originale usa un **positional encoding sinusoidale**, sommato
all'embedding:

```text
input = embedding + encoding_della_posizione
```

L'idea è assegnare a ogni posizione una combinazione di onde sinusoidali. Ogni
dimensione del vettore posizionale oscilla con una frequenza diversa: in questo
modo posizioni diverse producono vettori diversi, e il modello può riconoscere
sia la posizione assoluta sia, indirettamente, le distanze tra posizioni.

Per la posizione `pos` e la dimensione `i`, la formula canonica dell'articolo
originale è:

```text
PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
```

Le dimensioni pari e dispari vengono quindi considerate a coppie. Le due
dimensioni di una coppia usano la stessa frequenza, ma una usa il seno e l'altra
il coseno. Il coseno è il seno sfasato di un quarto di periodo, quindi ogni
coppia contiene due viste complementari della stessa onda.

Esistono anche altre tecniche:

- **embedding posizionale appreso**: un vettore addestrabile per ogni posizione;
- **relative position bias**: aggiunge allo score Q-K un valore appreso in base
  alla distanza tra due token;
- **RoPE**: ruota `Q` e `K` in base alla posizione;
- **ALiBi**: aggiunge un bias ai punteggi dell'attenzione in base alla distanza.

Il progetto usa anch'esso un encoding sinusoidale, calcolato dalla classe
`PositionalEncoding`, ma con una variante semplificata. Il codice usa:

```text
angle = pos / 10000^(dimensione / d_model)

dimensione pari    -> sin(angle)
dimensione dispari -> cos(angle + π/2)
```

Poiché `cos(x + π/2) = -sin(x)`, le dimensioni dispari della nostra variante
contengono `-sin(angle)`, non il coseno della formula canonica. Inoltre ogni
dimensione calcola direttamente il proprio esponente, invece di condividere la
frequenza con la dimensione pari o dispari adiacente.

La variante è stata scelta per due motivi pratici:

1. mantenere l'implementazione iniziale compatta e facile da leggere, senza
   introdurre subito la gestione delle coppie di dimensioni della formula
   originale;
2. mantenere compatibili i checkpoint creati dalle prime versioni del progetto.

Non è quindi la formula standard del Transformer, ma conserva l'idea essenziale:
aggiungere all'embedding un segnale deterministico che dipende dalla posizione
e che usa frequenze diverse tra le dimensioni. Per un laboratorio didattico
piccolo è sufficiente a mostrare il ruolo dell'informazione posizionale. Se si
passasse alla formula canonica, sarebbe opportuno riaddestrare il modello:
anche se la forma dei vettori restasse la stessa, i pesi appresi si sono adattati
al particolare segnale posizionale usato durante il training.

### Positional encoding relativo

Un positional encoding relativo non assegna soltanto un'identità assoluta alla
posizione `i`: descrive la relazione tra una posizione interrogante `i` e una
posizione osservata `j`. La quantità principale è la distanza:

```text
distanza = j - i
```

Per esempio, la relazione "il token osservato è tre posizioni dopo quello
interrogante" è la stessa all'inizio e alla fine della sequenza. Questo è utile
quando una regola deve ripetersi indipendentemente dalla posizione assoluta.

#### Relative position bias

La versione più semplice aggiunge un numero allo score calcolato da `Q` e `K`:

```text
score(i, j) = Q_i · K_j / sqrt(d_model) + b(j - i)
```

`b` è una piccola tabella di valori apprendibili. Ogni valore dice se una certa
distanza relativa rende più o meno probabile l'attenzione. Per contenere il
numero di parametri, le distanze oltre un raggio massimo vengono raggruppate
nello stesso valore: tutte le distanze molto grandi positive condividono un
bucket e tutte quelle molto grandi negative ne condividono un altro.

Questa tecnica non sostituisce necessariamente il positional encoding assoluto:
si possono usare entrambi. Nell'esperimento relativo del progetto il segnale
sinusoidale assoluto veniva ancora sommato agli embedding, mentre il relative
position bias veniva aggiunto agli score Q-K di ciascun blocco encoder. Il bias
è uno scalare per distanza, non un nuovo vettore per ogni token.

#### Altre varianti relative

- **T5 relative position bias**: usa una tabella apprendibile di bias e spesso
  raggruppa le distanze lontane in bucket non uniformi;
- **ALiBi** (*Attention with Linear Biases*): non apprende una tabella, ma applica
  una penalità lineare alla distanza, con pendenze che possono differire tra le
  head;
- **RoPE** (*Rotary Position Embedding*): ruota le coordinate di `Q` e `K`; il
  loro prodotto scalare incorpora così la differenza tra le posizioni.

Il relative position bias può aiutare la generalizzazione a lunghezze diverse,
perché la stessa distanza viene trattata in modo simile ovunque compaia. Non
garantisce però la soluzione del problema delle parentesi per lunghezze
illimitate: non contiene da solo un contatore o una memoria della profondità
della struttura.

#### Positional encoding normalizzato rispetto alla lunghezza

Esiste anche un'idea diversa: rendere la posizione o la distanza relativa
dipendente dalla lunghezza totale `L` della sequenza. Una posizione `i` può
essere normalizzata così:

```text
posizione_normalizzata(i) = i / (L - 1)
```

Analogamente, la distanza tra due token può diventare:

```text
distanza_normalizzata(i, j) = (j - i) / (L - 1)
```

In questo modo la distanza tra la prima e l'ultima posizione vale `1` sia in
una sequenza di 10 token sia in una sequenza di 100 token. Una possibile
attenzione sarebbe quindi:

```text
score(i, j) = Q_i · K_j / sqrt(d_model)
              + b(distanza_normalizzata(i, j))
```

Questa idea viene talvolta descritta come **length-aware positional encoding**
o positional encoding normalizzato rispetto alla lunghezza. Non identifica una
sola tecnica con una formula universale: esistono diverse varianti che usano
informazioni sulla lunghezza per controllare il segnale posizionale.

Il vantaggio è rappresentare in modo simile relazioni globali equivalenti. Per
esempio, "dall'inizio alla fine della sequenza" mantiene la stessa distanza
normalizzata anche quando la sequenza cresce.

Esiste però un compromesso: la distanza tra token adiacenti cambia con `L`:

```text
sequenza di 10 token:   1 / 9
sequenza di 100 token:  1 / 99
```

Quindi la normalizzazione aiuta le relazioni globali, ma può rendere meno
stabile il concetto di vicinanza locale. Una soluzione ibrida potrebbe sommare
due contributi:

```text
bias totale = bias locale(j - i)
              + bias globale((j - i) / (L - 1))
```

Il primo conserva l'informazione sulle distanze intere vicine; il secondo
permette di confrontare la forma globale di sequenze di lunghezza diversa.
Nel progetto questa variante non è implementata nel percorso attivo: il codice
usa il positional encoding sinusoidale assoluto. Il relative position bias è
stato sperimentato, ma rimosso dopo i risultati negativi documentati nel diario
di design. Anche una versione normalizzata non garantirebbe da sola
il conteggio illimitato delle parentesi, perché non fornisce una memoria
esplicita della profondità del bilanciamento.

## 4. Self-attention: l'idea centrale

La self-attention permette a ogni riga di guardare le altre righe e decidere
quali siano importanti. L'elemento alla posizione `i` confronta la propria
richiesta con tutti gli altri elementi e costruisce una nuova rappresentazione
che contiene informazioni dal contesto.

Per ogni elemento si calcolano tre vettori:

- **Query (`Q`)**: che tipo di informazione sto cercando?
- **Key (`K`)**: che tipo di informazione offro per essere trovato?
- **Value (`V`)**: quale contenuto trasferisco se vengo selezionato?

Non sono tre proprietà semantiche scritte a mano: sono proiezioni numeriche
della rappresentazione corrente.

### Come si ottengono Q, K e V

Se `X` è la matrice di input:

```text
Q = X · WQ
K = X · WK
V = X · WV
```

`WQ`, `WK` e `WV` sono matrici di pesi diverse. Ogni riga `x_i` diventa quindi
una query `q_i`, una key `k_i` e un value `v_i`:

```text
x_i -> q_i, k_i, v_i
```

Il value è il contenuto offerto dal token nella sua rappresentazione corrente.
Non è una proprietà fissa della parola: nei blocchi successivi la
rappresentazione corrente contiene già informazioni contestuali.

### Punteggi e softmax

Per il token `i`, il punteggio rispetto al token `j` è:

```text
score(i, j) = Q_i · K_j / sqrt(d_k)
```

La divisione per `sqrt(d_k)` mantiene i punteggi in una scala gestibile. La
**softmax** trasforma i punteggi in pesi che sono compresi tra 0 e 1 e sommano
a 1:

```text
softmax(x_i) = exp(x_i) / somma_j exp(x_j)
```

Esempio:

```text
punteggi     = [2, 1, 0]
softmax      = [0.665, 0.245, 0.090]
```

Il token con il punteggio più alto riceve più peso, ma anche gli altri possono
contribuire. Infine i pesi combinano i value:

```text
output_i = alpha_i0 * V_0 + alpha_i1 * V_1 + ...
```

La formula compatta è:

```text
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
```

Nel codice la sottrazione del massimo prima dell'esponenziale serve soltanto
a evitare problemi numerici e non cambia la softmax finale.

## 5. Una head e più head

Una **attention head** è un'attenzione completa, con la propria proiezione di
`Q`, `K` e `V`:

```text
Q_1, K_1, V_1 -> head_1
Q_2, K_2, V_2 -> head_2
```

La **multi-head attention** esegue più attenzioni in parallelo. Le head possono
imparare relazioni diverse, anche se non ricevono istruzioni esplicite del tipo
"questa head cerca i verbi". Le uscite vengono concatenate e proiettate:

```text
output = Concat(head_1, head_2, ...) · WO
```

Nel percorso principale del progetto viene usata una sola head. Con
`d_model = 16`, questa head lavora su 16 dimensioni. La multi-head attention
resta documentata come variante e viene confrontata sperimentalmente nel
design log.

#### La proiezione come punto di vista

In questo contesto, una **proiezione** è una trasformazione lineare appresa
che prende un vettore e lo rappresenta in uno spazio, eventualmente più
piccolo, scelto dai pesi del modello.

L'idea è simile alla proiezione del disegno tecnico: un oggetto tridimensionale
può essere osservato dall'alto, di lato o frontalmente. Ogni vista mostra
alcuni aspetti dell'oggetto e ne rende meno evidenti altri, pur riferendosi
sempre allo stesso oggetto.

Analogamente, ogni head riceve tutti gli embedding di tutti i token, ma li
trasforma con proiezioni apprese diverse. Non esiste quindi una head assegnata
al token `I` e un'altra assegnata al token `J`: entrambe elaborano entrambi i
token, ma possono osservare relazioni differenti.

Per esempio, una head potrebbe imparare una rappresentazione utile per
relazioni locali, mentre un'altra potrebbe imparare una rappresentazione utile
per relazioni più globali. Non imponiamo questi significati: emergono durante
il training, se sono utili al compito.

#### Dimensione delle head

Nel caso più comune, e nel codice di questo progetto, vale:

```text
d_model = numero_di_head × dimensione_di_una_head
```

Con `d_model = 16` e due head:

```text
embedding del token: 16 dimensioni
head 1:               8 dimensioni
head 2:               8 dimensioni
concatenazione:      16 dimensioni
```

Ogni singola head usa quindi una rappresentazione più piccola, ma tutte le
head insieme tornano alla dimensione originale. La concatenazione viene poi
passata attraverso `W_O`, una proiezione appresa che ricombina le diverse viste
e produce nuovamente un vettore di `d_model` dimensioni.

L'uguaglianza precedente non è un obbligo matematico assoluto: si potrebbero
usare dimensioni diverse e affidare a `W_O` il compito di riportare il risultato
a `d_model`. La imponiamo qui per mantenere semplice l'implementazione e per
conservare la stessa dimensione necessaria alle residual connection.

Con una sola head, la sua dimensione coincide con `d_model`: nel nostro caso
era quindi una head da 16 dimensioni. Con due head, ogni head è invece da 8
dimensioni.

## 6. Residual connection

Una residual connection è una scorciatoia che somma l'input al risultato di un
sottoblocco:

```text
output = input + trasformazione(input)
```

Nel Transformer può avvolgere self-attention, feed-forward e, nei modelli
encoder-decoder, cross-attention:

```text
x1 = x  + SelfAttention(x)
x2 = x1 + FeedForward(x1)
x3 = x2 + CrossAttention(x2, encoder_output)
```

La trasformazione aggiunge un aggiornamento senza dover ricreare da zero la
rappresentazione. Le due matrici devono avere la stessa forma; altrimenti si
usa una proiezione per renderle compatibili.

Nel progetto:

```cpp
cache.attentionResidual = add(input, cache.context);
cache.outputResidual = add(cache.normalizedAttention, cache.feedForwardOutput);
```

## 7. Layer normalization

LayerNorm normalizza le dimensioni di ogni riga, quindi ogni token o elemento
della sequenza separatamente. Non modifica la tabella degli embedding: agisce
sulla rappresentazione temporanea dopo le trasformazioni.

Per un vettore `x`:

```text
normalized = (x - media) / sqrt(varianza + epsilon)
```

È utile perché attenzione, residual connection e feed-forward possono cambiare
la scala dei valori. Nei modelli reali si aggiungono parametri apprendibili:

```text
output = gamma * normalized + beta
```

Il progetto implementa sia la normalizzazione sia `gamma` e `beta`, che vengono
aggiornati durante il training.

## 8. Feed-forward network

Dopo aver raccolto informazioni dagli altri elementi, ogni riga viene elaborata
indipendentemente dalle altre con una piccola rete neurale:

```text
FFN(x) = Linear_2(ReLU(Linear_1(x)))
```

La prima trasformazione espande la dimensione, per esempio:

```text
4 -> 8 -> 4
```

Le otto componenti intermedie sono combinazioni apprese delle quattro
componenti originali. La ReLU applica:

```text
ReLU(z) = max(0, z)
```

Spegne i valori negativi e lascia invariati quelli positivi. Non decide da
sola cosa sia irrilevante: i pesi appresi fanno emergere combinazioni utili.
La seconda trasformazione ricompone le caratteristiche e torna a `d_model`,
così il risultato può essere sommato tramite la residual connection.

La self-attention mescola informazioni tra elementi; la FFN elabora
localmente ogni elemento usando le informazioni raccolte.

## 9. Il blocco Transformer e la profondità

Un blocco encoder completo è quindi:

```text
input
  ↓
self-attention
  ↓
residual connection + LayerNorm
  ↓
feed-forward: Linear -> ReLU -> Linear
  ↓
residual connection + LayerNorm
  ↓
output del blocco
```

I modelli reali impilano molti blocchi simili. La struttura generale è la
stessa, ma ogni blocco ha pesi diversi. Il numero di blocchi è la profondità o
il numero di layer. Il progetto usa due blocchi encoder consecutivi, come
semplificazione didattica di questa idea.

## 10. Encoder, decoder, BERT e T5

Il Transformer originale aveva encoder e decoder. Oggi il termine Transformer
indica una famiglia di varianti:

```text
encoder-only   -> comprensione e rappresentazione
decoder-only   -> generazione autoregressiva
encoder-decoder -> trasformazione testo -> testo
```

Un encoder può guardare a sinistra e a destra nella sequenza. Un decoder usa
una causal mask e non può guardare i token futuri.

**BERT** è encoder-only. Nel pre-training nasconde token e prova a ricostruirli
usando il contesto da entrambe le direzioni:

```text
Il gatto [MASK] il latte -> beve
```

Per classificare il sentiment si aggiunge una classification head, spesso
basata sulla rappresentazione del token speciale `[CLS]`.

**T5** (*Text-to-Text Transfer Transformer*) usa encoder e decoder. Trasforma
ogni compito in testo in ingresso e testo in uscita:

```text
translate English to German: Hello -> Hallo
classify sentiment: This film is fantastic -> positive
```

Durante il pre-training T5 nasconde spesso intervalli interi di testo e il
decoder genera il testo mancante, usando token speciali come `<extra_id_0>`.

## 11. Output, logits e classificazione

L'encoder produce una rappresentazione per ogni riga. Per classificare
l'intera sequenza, il progetto usa la rappresentazione finale del token
speciale `[CLS]`, aggiunto all'inizio della sequenza.

Poi una output head trasforma quel vettore nello spazio delle risposte:

```text
vettore finale -> logits per ogni classe
```

I **logits** sono punteggi grezzi. Non sono probabilità e non devono sommare a
1. Una softmax può trasformarli in probabilità:

```text
logits       = [2.0, 1.0, 0.0]
softmax      = [0.665, 0.245, 0.090]
```

Se serve soltanto scegliere la classe più probabile, si può usare direttamente
`argmax(logits)`: la softmax conserva l'ordine dei valori. Nel progetto la
softmax serve per la cross-entropy durante il training e per interpretare le
probabilità.

La parola **vocabolario** vale solo per i modelli linguistici: in quel caso
l'output head produce un logit per ogni token possibile. In un classificatore
come questo produce invece un logit per ogni classe.

## 12. Forward pass, training e inference

Il **forward pass** calcola un output partendo dall'input:

```text
input -> encoder -> pooling -> logits
```

Durante il **training** si confrontano i logits con la classe corretta usando
una loss. La backpropagation calcola i gradienti e un ottimizzatore aggiorna i
pesi.

Durante l'**inference** si usano i pesi già appresi senza aggiornarli:

Il progetto implementa entrambi i percorsi: `train` aggiorna i pesi e salva il
modello; `predict` li carica e classifica il dataset di test.

## 13. Inizializzazione Xavier

La **Xavier initialization**, chiamata anche **Glorot initialization**, è un metodo per inizializzare i pesi di una rete neurale prima dell'addestramento.

### Perché serve

I pesi iniziali non dovrebbero essere tutti uguali, altrimenti i neuroni imparerebbero esattamente la stessa cosa. Tuttavia, scegliere valori casuali troppo grandi o troppo piccoli può creare problemi:

- valori troppo grandi possono far esplodere le attivazioni e i gradienti;
- valori troppo piccoli possono farli diventare quasi nulli;
- in entrambi i casi il training può diventare instabile o molto lento.

Xavier sceglie la scala dei pesi in base a due quantità:

- `fan_in`: numero di ingressi del neurone;
- `fan_out`: numero di uscite del neurone.

In questo modo cerca di mantenere simile la varianza dei dati mentre attraversano i vari strati della rete.

### Distribuzione uniforme

Con una distribuzione uniforme, ogni peso viene estratto dall'intervallo:

$$
W_{ij} \sim U\left(-\sqrt{\frac{6}{fan\_in + fan\_out}},
+\sqrt{\frac{6}{fan\_in + fan\_out}}\right)
$$

Dove `U(a, b)` indica una distribuzione uniforme tra `a` e `b`.

Per esempio, se `fan_in = 4` e `fan_out = 8`:

$$
limit = \sqrt{\frac{6}{4 + 8}} = \sqrt{0.5} \approx 0.707
$$

Ogni peso viene quindi inizializzato casualmente tra `-0.707` e `+0.707`.

### Distribuzione normale

Una variante usa una distribuzione normale con media zero e deviazione standard:

$$
\sigma = \sqrt{\frac{2}{fan\_in + fan\_out}}
$$

Quindi:

$$
W_{ij} \sim N(0, \sigma^2)
$$

Dove `N(0, sigma^2)` indica una distribuzione normale con media zero e varianza `sigma^2`.

### Nel Transformer

Per una proiezione lineare come:

```cpp
Q = input * Wq;
```

se `input` ha dimensione `dModel` e `Q` ha ancora dimensione `dModel`, allora:

```text
fan_in  = dModel
fan_out = dModel
```

Per il primo strato della rete feed-forward, se la dimensione passa da `dModel` a `feedForwardSize`:

```text
fan_in  = dModel
fan_out = feedForwardSize
```

Xavier determina soltanto i valori iniziali. Non sostituisce il training: durante la backpropagation i pesi vengono aggiornati usando i gradienti.

### Limite pratico

Xavier è particolarmente adatta alle funzioni di attivazione simmetriche, come `tanh`. Con `ReLU` si usa spesso la **He initialization**, che tiene conto del fatto che ReLU annulla i valori negativi.

### Perché non usare direttamente scalari per i caratteri

Se vogliamo classificare una stringa, possiamo assegnare un ID intero a ogni carattere:

```text
a -> 1
b -> 2
c -> 3
...
```

Questi ID sono utili come indici, ma non dovrebbero essere passati direttamente al Transformer come valori numerici. Lo scalare `20`, infatti, non contiene soltanto l'identità del carattere: introduce anche un ordine e una distanza tra i caratteri.

Anche i vettori hanno una distanza, per esempio la distanza euclidea:

```text
distanza([0, 0], [1, 1]) = √2
distanza([0, 0], [2, 2]) = 2√2
```

La differenza è che la distanza tra gli ID è imposta arbitrariamente dalla
numerazione, mentre la geometria degli embedding può essere appresa dal
modello. Non è quindi corretto dire che i vettori eliminano le distanze: offrono
uno spazio multidimensionale nel quale le coordinate e le distanze possono
diventare utili al compito.

Con una rappresentazione scalare, il modello può interpretare erroneamente che:

```text
distanza(a, b) < distanza(a, z)
```

perché, usando gli ID precedenti, `|1 - 2| < |1 - 26|`. Ma dal punto di vista linguistico non è detto che `a` sia più simile a `b` che a `z`. L'ordine numerico dipende solo dalla numerazione scelta: se scambiassimo gli ID, cambierebbero anche le distanze senza cambiare il significato dei caratteri.

Il problema diventa evidente nelle proiezioni lineari del Transformer. Se `x` è uno scalare, una proiezione come:

$$
q = xW_q
$$

produce un vettore la cui ampiezza dipende direttamente dall'ID assegnato. Anche i punteggi dell'attenzione:

$$
score(q,k) = \frac{q \cdot k}{\sqrt{d_k}}
$$

dipenderebbero dai valori arbitrari degli ID. Il modello dovrebbe prima imparare a ignorare questo ordine artificiale, rendendo il training più difficile e la rappresentazione meno stabile.

#### Come scegliere la dimensione degli embedding

Non esiste una formula universale che stabilisca la dimensione ottimale di un embedding. La dimensione è un **iperparametro**: deve essere scelta in base al problema e verificata sperimentalmente.

La dimensione dell'embedding non corrisponde al numero minimo di bit necessario per rappresentare l'ID. Se il vocabolario contiene 30 caratteri, bastano 5 bit per distinguere gli ID:

$$
\lceil \log_2(30) \rceil = 5
$$

Ma un embedding non è un codice binario. È un vettore di numeri reali appresi, usato per rappresentare proprietà utili al compito. Per questo 5 bit e 5 dimensioni di embedding sono concetti diversi, anche se 5 dimensioni possono comunque essere una scelta ragionevole per un problema piccolo.

La procedura più affidabile è confrontare più dimensioni candidate mantenendo uguali dataset, architettura, learning rate ed epoche. Per esempio:

```text
dimensioni candidate: 4, 5, 8, 16
```

Per ogni candidata si addestra un modello e si misurano almeno:

- loss e accuratezza sul training set;
- loss e accuratezza su un validation set separato;
- stabilità del risultato con più inizializzazioni casuali;
- numero di parametri e tempo di addestramento.

La validation è importante perché una dimensione grande può permettere al modello di memorizzare il training set senza imparare regole generalizzabili. I casi tipici sono:

```text
training loss alta, validation loss alta
-> rappresentazione probabilmente troppo piccola o modello insufficiente

training loss bassa, validation loss alta
-> possibile overfitting, rappresentazione o modello troppo complessi

training loss bassa, validation loss bassa
-> buona capacità di apprendere e generalizzare
```

Per questo esempio il vocabolario contiene 128 caratteri ASCII e la dimensione
dell'embedding è fissata a `16`. Se l'embedding è anche l'input del Transformer,
si imposta:

```text
embedding dimension = modelSize
```

così non serve una proiezione aggiuntiva. Per esempio, una configurazione didattica potrebbe essere:

```text
vocabolario: 128 caratteri ASCII
embedding dimension: 16
modelSize: 16
feedForwardSize: 20
```

La scelta finale dovrebbe essere la dimensione più piccola che raggiunge buone prestazioni sul validation set in modo stabile. In questo modo si limita il numero di parametri senza sacrificare la capacità del modello.

## 14. Concetti fondamentali del training

### Loss

La **loss** è una misura numerica di quanto le predizioni del modello siano lontane dai valori corretti, chiamati target o label.

Durante il training il modello cerca di minimizzare la loss. Una loss vicina a zero indica che, sugli esempi considerati, le predizioni sono generalmente corrette; non garantisce però che il modello funzioni bene su dati nuovi.

Nel programma, la loss di ogni esempio viene sommata e poi divisa per il numero di esempi:

$$
loss_{media} = \frac{1}{N}\sum_{i=1}^{N} loss_i
$$

### Cross-entropy

La **cross-entropy** è una loss usata spesso nei problemi di classificazione. Il modello produce un punteggio per ogni classe, chiamato logit. La softmax trasforma questi punteggi in probabilità:

$$
p_j = \frac{e^{z_j}}{\sum_k e^{z_k}}
$$

Dove `z_j` è il logit della classe `j` e `p_j` è la probabilità assegnata a quella classe.

Se la classe corretta è `y`, la cross-entropy per un esempio è:

$$
loss = -\log(p_y)
$$

La penalità è piccola quando il modello assegna alta probabilità alla classe corretta. Se invece assegna probabilità quasi zero alla classe corretta, la loss diventa grande.

Nel codice questa operazione appare come:

```cpp
double loss = -std::log(probabilities[target]);
```

La combinazione softmax + cross-entropy produce anche un gradiente semplice rispetto ai logits:

$$
\frac{\partial loss}{\partial z_j} = p_j - 1[j = y]
$$

Dove `1[j = y]` vale `1` quando `j` è la classe corretta e `0` negli altri casi.

### Discesa del gradiente

La **discesa del gradiente** aggiorna i pesi nella direzione che riduce la loss. Se `w` è un peso e `g` è il gradiente della loss rispetto a quel peso, l'aggiornamento è:

$$
w_{nuovo} = w_{vecchio} - \eta g
$$

`eta` è il learning rate, cioè l'ampiezza del passo di aggiornamento. Un valore
troppo grande può rendere il training instabile; un valore troppo piccolo può
renderlo molto lento. Nel programma il valore predefinito è `0.003`, ma si può
provare un altro valore dalla riga di comando:

```sh
programma train datasets/parentheses_training_set.txt \\
  --validation datasets/parentheses_validation_set.txt \\
  --learning-rate 0.003
```

Questo permette di confrontare più run mantenendo invariati dataset e modello.
Quando si usa `--resume`, il nuovo valore viene applicato agli aggiornamenti
delle epoche successive: il learning rate non è una proprietà memorizzata nei
pesi del modello.

Nel classificatore del programma, per ogni classe `j` il gradiente del peso associato alla feature `x_i` è:

$$
\frac{\partial loss}{\partial W_{ij}} = x_i(p_j - 1[j = y])
$$

Il classificatore aggiorna quindi i propri pesi dopo ogni esempio. Un ciclo completo su tutti gli esempi del dataset si chiama epoca.

### Sweep di un iperparametro

Uno **sweep** è una serie di esperimenti sistematici in cui si provano più
valori di un iperparametro, mantenendo invariato tutto il resto. In italiano si
può descrivere come una scansione di valori; quando si provano tutte le
combinazioni di più parametri si parla spesso di **grid search**.

Per esempio, per scegliere il learning rate si possono eseguire quattro run
separate:

```text
learning rate = 0.001
learning rate = 0.003
learning rate = 0.01
learning rate = 0.03
```

Ogni run deve partire dallo stesso tipo di configurazione e, se possibile,
dalla stessa inizializzazione casuale. Si confronta poi la migliore validation
loss raggiunta da ciascuna run, non necessariamente la loss dell'ultima epoca.
Il valore con la validation loss migliore diventa un candidato per il nuovo
iperparametro predefinito.

Nel progetto questo metodo ha mostrato che il learning rate `0.003` era molto
più adatto di `0.01` alla configurazione usata: il primo ha raggiunto una
validation loss molto vicina a zero, mentre il secondo si era fermato a circa
`0.62`. Questo esempio mostra perché non bisogna concludere che un modello non
impari soltanto osservando una singola run.

Lo sweep deve usare il validation set per scegliere il valore, mentre il test
set va consultato soltanto dopo aver concluso la scelta. Altrimenti il test set
diventa indirettamente parte del processo di ottimizzazione e non fornisce più
una misura completamente indipendente.

### Ottimizzatore con momentum

Il punto di partenza è la **stochastic gradient descent** (SGD): senza
Momentum, dopo ogni esempio si aggiornerebbe direttamente ogni peso usando il
gradiente corrente:

$$
w_t = w_{t-1} - \eta g_t
$$

Dove `g_t` è il gradiente al passo `t` e `eta` è il learning rate. Questo
aggiornamento può essere rumoroso, perché il gradiente di una singola parola
può puntare in una direzione diversa da quello dell'esempio successivo.

Il **momentum** aggiunge una memoria degli aggiornamenti precedenti. Qui usiamo
una media mobile esponenziale del gradiente:

$$
v_t = \beta v_{t-1} + (1 - \beta)g_t
$$

$$
w_t = w_{t-1} - \eta v_t
$$

`v_t` è la direzione media accumulata, mentre `beta` controlla quanta memoria
conservare. Con `beta = 0.9`, per esempio, il 90% della direzione precedente
viene conservato e il 10% viene dal gradiente corrente. Il fattore `(1 - beta)`
mantiene `v_t` sulla stessa scala dei gradienti; con `beta = 0` si ottiene la
SGD semplice.

L'effetto intuitivo è simile a una pallina che scende lungo una superficie:

- se molti gradienti consecutivi puntano nella stessa direzione, il momentum
  accelera il movimento;
- se i gradienti oscillano avanti e indietro, la memoria li smorza;
- il training può diventare più veloce e meno rumoroso.

Il momentum richiede però di conservare un vettore `v` della stessa forma di
ogni matrice o vettore di pesi. Per questo, quando si salva un checkpoint per
continuare il training, bisogna salvare sia i pesi sia i relativi buffer `v`.
Nel programma il valore predefinito è `--momentum 0.9`; passando
`--momentum 0` si torna alla SGD semplice.

### Come scegliere il numero di epoche

Non esiste un numero di epoche corretto in assoluto. Dipende dalla dimensione
del dataset, dalla difficoltà del compito, dal learning rate e dalla capacità
del modello. Un'epoca in più non significa automaticamente un modello migliore:
oltre un certo punto il modello può iniziare a **memorizzare** gli esempi di
training invece di imparare regole utili per esempi nuovi.

Il metodo standard usa tre suddivisioni dei dati:

- **training set**: viene usato per aggiornare i pesi;
- **validation set**: non aggiorna i pesi e serve per scegliere iperparametri,
  come il numero di epoche;
- **test set**: viene usato soltanto alla fine per una valutazione finale.

È utile anche un test **OOD**, abbreviazione di **Out-Of-Distribution**. Un
dataset OOD contiene esempi che non seguono esattamente la distribuzione del
training: per esempio sequenze più lunghe o strutture organizzate in modo
diverso. Non serve a scegliere gli iperparametri, ma a verificare se il modello
ha imparato una regola generalizzabile oppure soltanto le caratteristiche degli
esempi già visti.

Dopo ogni epoca si misurano almeno la loss sul training set e quella sul
validation set. I casi tipici sono:

```text
training loss alta, validation loss alta
    -> il modello non ha ancora imparato abbastanza: underfitting

training loss diminuisce, validation loss diminuisce
    -> il training sta migliorando anche sui dati non visti

training loss diminuisce, validation loss aumenta
    -> il modello sta iniziando a fare overfitting
```

Una strategia comune è l'**early stopping**: si salva il modello ogni volta
che la validation loss migliora e si interrompe il training quando non migliora
più per un certo numero di epoche consecutive, chiamato *patience*. Per
esempio, con `patience = 5` si può interrompere dopo cinque epoche senza
miglioramenti, mantenendo i pesi dell'epoca migliore.

### Curriculum learning

Il **curriculum learning** è una strategia in cui il modello viene addestrato
iniziando da esempi più semplici e introducendo gradualmente esempi più
difficili. L'analogia è quella di un percorso didattico: prima si imparano le
operazioni elementari, poi si affrontano problemi più complessi.

Per le parentesi bilanciate, la difficoltà può essere controllata dalla
lunghezza delle sequenze. Una possibile progressione è:

```text
fase 1: sequenze da 1 a 16 coppie
fase 2: sequenze da 1 a 32 coppie
fase 3: sequenze da 1 a 64 coppie
```

Le fasi successive includono anche le lunghezze precedenti: in questo modo il
modello non deve imparare soltanto le sequenze lunghe e non rischia di perdere
la capacità acquisita sui casi semplici.

Nel programma una fase successiva può partire dai pesi della fase precedente
passando esplicitamente i nuovi file di training e validation e usando
`--curriculum-resume`. Questa modalità va intesa come una semplice transizione
di fase: carica i pesi dell'ultimo modello, senza reinizializzarli, ma azzera
la validation loss migliore, il contatore di patience e ogni confronto con le
loss della fase precedente. La nuova fase valuta quindi il modello soltanto
sul proprio validation set.

`--resume` conserva invece il significato di ripresa normale: carica l'ultimo
checkpoint insieme allo stato del Momentum e, quando esiste una validation,
può riutilizzare anche il modello migliore e il relativo storico. Le due
modalità sono separate proprio per non confondere una continuazione della
stessa fase con l'inizio di una nuova fase didattica.

In particolare, `--curriculum-resume` usa i **pesi** di
`transformer_model.txt`, cioè del modello con validation loss migliore nella
fase precedente. Non usa però quella loss per giudicare la nuova fase: la
nuova validation loss migliore parte da infinito e il contatore di patience
parte da zero. I metadati di `transformer_model_latest.txt` servono soltanto
a mantenere il numero globale dell'epoca nel log.

Il numero dell'epoca può continuare dal valore precedente solo come
informazione nel log; non deve influenzare la scelta del modello. Anche i
buffer di Momentum sono uno stato separato dai pesi. Per una continuazione
letterale del training si possono conservare; quando si cambia distribuzione
dei dati è invece utile azzerarli. `--curriculum-resume` carica i pesi ma
inizia la nuova fase con Momentum e criteri di early stopping nuovi. Il
contatore globale delle epoche può comunque continuare nel log, solo come
informazione.

La validation loss delle fasi diverse va interpretata con attenzione: se cambia
anche il dataset di validation, i valori delle fasi non sono perfettamente
comparabili. Ogni fase dovrebbe avere la propria validation, mentre il test
OOD finale deve restare separato e non deve essere usato per scegliere quando
passare alla fase successiva.

### Memoria ricorrente

Una **memoria ricorrente** è uno stato interno che il modello aggiorna mentre
legge la sequenza, un token alla volta. In forma semplificata:

$$
h_t = f(x_t, h_{t-1})
$$

dove `x_t` è il token corrente, `h_{t-1}` è lo stato precedente e `h_t` è il
nuovo stato. Lo stato `h_t` è quindi una sintesi di ciò che il modello ha
letto fino alla posizione `t`.

Per esempio, mentre legge una sequenza di parentesi, lo stato potrebbe imparare
a rappresentare:

- quante parentesi aperte devono ancora essere chiuse;
- se la sequenza è già diventata invalida perché il bilanciamento è sceso sotto
  zero.

Per la sequenza `(()())`, il bilanciamento ideale evolve così:

```text
carattere:   (  (  )  (  )  )
bilanciamento 1  2  1  2  1  0
```

Una sequenza è valida se il bilanciamento non diventa mai negativo e termina a
zero. Una rete ricorrente non contiene necessariamente una variabile esplicita
chiamata `bilanciamento`: deve imparare a codificare questa informazione nei
valori del proprio stato nascosto.

Le architetture ricorrenti principali sono:

- **RNN**: la forma più semplice, in cui lo stato viene aggiornato direttamente;
- **GRU**: usa porte che aiutano a decidere quali informazioni conservare o
  sostituire;
- **LSTM**: usa una memoria e porte separate per conservare meglio informazioni
  attraverso molti passaggi.

Il confronto con il Transformer è concettualmente questo:

```text
RNN/GRU/LSTM: token 1 → stato 1 → stato 2 → stato 3 → ...
Transformer:  ogni token può guardare direttamente gli altri token
```

La memoria ricorrente trasmette l'informazione attraverso uno stato compatto e
può elaborare una sequenza in tempo lineare rispetto alla sua lunghezza. La
self-attention costruisce invece confronti tra molte coppie di posizioni e,
nella forma standard, richiede tempo e memoria circa quadratici. D'altra parte,
la ricorrenza può rendere difficile conservare perfettamente un'informazione
per molti passaggi; GRU e LSTM sono state progettate anche per ridurre questo
problema.

Per questo il problema delle parentesi bilanciate è naturale per un modello
ricorrente: la regola assomiglia all'aggiornamento di un contatore mentre si
scorre la sequenza. Un modello ibrido potrebbe combinare una memoria ricorrente
con blocchi Transformer, usando la ricorrenza per mantenere uno stato globale e
l'attenzione per analizzare relazioni più dettagliate tra token. Questa è una
possibile alternativa futura del progetto, non una modifica dell'encoder
attuale.

### Mean pooling

L'encoder produce una rappresentazione per ogni token. Se una sequenza contiene `N` token e ogni rappresentazione ha dimensione `d`, l'output è una matrice `N x d`:

$$
H =
\begin{bmatrix}
h_1 \\
h_2 \\
\vdots \\
h_N
\end{bmatrix}
$$

Per classificare l'intera sequenza serve una singola rappresentazione. Il
**mean pooling**, o pooling medio, calcola la media delle rappresentazioni dei
token:

$$
h_{medio} = \frac{1}{N}\sum_{i=1}^{N} h_i
$$

Il vettore `h_medio` ha ancora dimensione `d`, ma riassume tutta la sequenza.
Il vantaggio è la semplicità: tutti i token contribuiscono con un peso fisso
`1/N` e non servono parametri aggiuntivi. Il limite è che un'informazione
importante concentrata in una sola posizione può essere diluita dalla media.

### Il token speciale `[CLS]`

Un'alternativa è aggiungere all'inizio della sequenza un token speciale,
chiamato spesso `[CLS]` (*classification*):

```text
[CLS] token_1 token_2 ... token_N
```

`[CLS]` possiede un embedding apprendibile proprio. Dopo il Transformer, invece
di fare la media di tutte le righe, si usa soltanto la riga corrispondente a
`[CLS]`:

```text
rappresentazione_della_sequenza = h_[CLS]
```

Durante la self-attention, `[CLS]` può guardare tutti gli altri token e imparare
quali informazioni raccogliere. Il suo vettore finale diventa quindi un
riassunto appreso della sequenza. Al contrario, il mean pooling usa una regola
fissa e assegna lo stesso peso a ogni posizione.

Nel problema delle parentesi, `[CLS]` potrebbe imparare a raccogliere il
bilanciamento globale, la presenza di una violazione o la profondità
dell'annidamento. Non è però automaticamente migliore: aggiunge un parametro e
richiede che il training impari a usare correttamente quel token.

Il progetto usa il token `[CLS]` nella configurazione attuale. Il mean pooling
resta una baseline utile per confrontare l'effetto di questa scelta.

### Cache del forward pass

Durante il **forward pass** il modello calcola l'output partendo dall'input. Per esempio, nell'encoder calcola `Q`, `K`, `V`, i punteggi dell'attenzione, le probabilità della softmax, l'output dell'attenzione e i valori intermedi della rete feed-forward.

Per calcolare i gradienti durante il **backward pass**, servono molti di questi valori intermedi. Per questo il forward li salva in una struttura chiamata `EncoderCache`:

```cpp
struct EncoderCache {
    Matrix input, query, key, value, attentionProbabilities;
    Matrix attentionNormalized, normalizedAttention, feedForward;
    Matrix outputNormalized, output, residual;
    std::vector<Scalar> attentionInverseStd, outputInverseStd;
};
```

La cache non contiene nuovi pesi e non viene addestrata. È soltanto una fotografia dei calcoli fatti per un singolo esempio. Il backward la usa per applicare la regola della catena:

```text
output della loss
    -> output encoder
    -> feed-forward
    -> layer normalization
    -> attenzione
    -> Q, K, V
    -> pesi
```

Salvare questi valori evita di ricalcolare il forward durante il backward e rende possibile calcolare, per esempio, i gradienti di `Wq` a partire da `input` e dal gradiente di `Q`:

$$
\frac{\partial loss}{\partial W_q} = input^T \frac{\partial loss}{\partial Q}
$$

La cache deve vivere almeno fino alla fine del backward relativo all'esempio.
Dopo l'aggiornamento dei pesi i suoi valori non servono più. Il programma
riutilizza gli stessi buffer per il successivo esempio, evitando di allocare
nuove matrici per ogni parola. Conserva solo ciò che serve al backward: per
esempio, le probabilità dell'attenzione sostituiscono i punteggi precedenti
alla softmax. I gradienti hanno buffer riutilizzabili separati, in
`EncoderGradients`.

### Gamma e beta della layer normalization

La layer normalization normalizza ogni riga, cioè ogni rappresentazione di token,
usando la media e la varianza delle sue feature. Dato un vettore `x` di dimensione
`d`:

$$
\mu = \frac{1}{d}\sum_{i=1}^{d} x_i
$$

$$
\sigma^2 = \frac{1}{d}\sum_{i=1}^{d}(x_i - \mu)^2
$$

Prima si ottiene il vettore normalizzato:

$$
\hat{x}_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}
$$

La versione completa applica poi due parametri addestrabili, `gamma` e `beta`:

$$
y_i = \gamma_i \hat{x}_i + \beta_i
$$

### Cosa significa affine

Una trasformazione **affine** combina una moltiplicazione e una somma:

$$
f(x) = ax + b
$$

Nel caso della layer normalization, la trasformazione viene applicata separatamente a ogni feature:

- `gamma` è il fattore di scala `a`;
- `beta` è lo spostamento `b`.

Quindi la normalizzazione produce prima `x_hat`, con media circa zero e varianza circa uno. La parte affine calcola poi `y`, modificando scala e posizione di ogni feature:

```text
x -> normalizzazione -> x_hat -> gamma * x_hat + beta -> y
```

La parte affine è importante perché la normalizzazione da sola impone una distribuzione standardizzata. Grazie a `gamma` e `beta`, il modello può imparare una scala diversa, uno spostamento diverso oppure lasciare quasi invariata una feature. Infatti, con `gamma = 1` e `beta = 0` si ottiene semplicemente `y = x_hat`.

In senso matematico, `gamma * x + beta` è affine e non soltanto lineare: se `beta` è diverso da zero, la trasformazione non conserva necessariamente lo zero. Nel Transformer `gamma` e `beta` sono vettori e ogni componente agisce sulla feature corrispondente; non sono un altro strato Transformer e non mescolano direttamente feature diverse.

`gamma` controlla la scala di ogni feature, mentre `beta` controlla il suo spostamento. Sono vettori della stessa dimensione del modello, non matrici:

```text
gamma = [gamma_1, gamma_2, ..., gamma_d]
beta  = [beta_1, beta_2, ..., beta_d]
```

Di solito vengono inizializzati così:

```text
gamma = [1, 1, ..., 1]
beta  = [0, 0, ..., 0]
```

Questa inizializzazione fa sì che all'inizio la layer normalization esegua soltanto la normalizzazione. Durante il training `gamma` e `beta` possono poi imparare quanta scala e quale spostamento siano utili per ogni feature. I loro gradienti sono:

$$
\frac{\partial loss}{\partial \gamma_i} = \sum_{token} \frac{\partial loss}{\partial y_i}\hat{x}_i
$$

$$
\frac{\partial loss}{\partial \beta_i} = \sum_{token} \frac{\partial loss}{\partial y_i}
$$

Nel nostro esempio la funzione `layerNorm` calcola la normalizzazione senza la parte affine. La classe `Encoder` applica poi `gamma` e `beta` in entrambe le layer normalization, li conserva tra un esempio e l'altro e li aggiorna durante il backward insieme agli altri pesi.

Il flusso completo è quindi:

```text
token + [CLS] -> encoder -> rappresentazione finale di [CLS]
                              |
                              v
        classificatore lineare
            |
            v
            softmax
            |
            v
        cross-entropy (loss)
            |
            v
          discesa del gradiente
```

## 15. Varianti

### GQA e MQA

In **Grouped-Query Attention (GQA)** più query head condividono le stesse key
e value:

```text
Q_1 ─┐
Q_2 ─┘ -> K_1, V_1

Q_3 ─┐
Q_4 ─┘ -> K_2, V_2
```

Le query fanno domande diverse allo stesso archivio di rappresentazioni. Anche
con gli stessi `K/V`, producono pesi diversi e quindi combinazioni diverse dei
value. In **Multi-Query Attention (MQA)** tutte le query condividono una sola
coppia `K/V`. La condivisione riduce memoria e costo durante la generazione.

### Adam

**Adam** (*Adaptive Moment Estimation*) combina due idee:

1. una memoria della direzione media dei gradienti, simile al momentum;
2. una memoria della grandezza media dei gradienti al quadrato.

Per ogni peso conserva quindi due valori aggiuntivi, spesso indicati con `m` e
`v`. In forma semplificata:

```text
m = beta1 * m + (1 - beta1) * gradiente
v = beta2 * v + (1 - beta2) * gradiente^2
peso = peso - learning_rate * m / (sqrt(v) + epsilon)
```

Il termine `m` tende a smussare la direzione, come il momentum. Il termine `v`
riduce automaticamente il passo per i pesi che ricevono gradienti grandi o
instabili. Per questo Adam può essere più facile da usare quando i gradienti
sono rumorosi o hanno scale molto diverse.

Valori comuni sono `beta1 = 0.9`, `beta2 = 0.999` e learning rate `0.001`, ma
non sono regole universali. Adam richiede più memoria e più calcoli del
momentum. Soprattutto, un checkpoint Adam deve salvare anche `m` e `v`: se si
ricaricano soltanto i pesi, il training può continuare, ma l'ottimizzatore
riparte senza la memoria accumulata.

Il confronto tra le tre soluzioni è quindi:

```text
SGD semplice   -> nessuna memoria aggiuntiva, aggiornamenti più rumorosi
Momentum       -> una memoria per peso, direzione più stabile
Adam           -> due memorie per peso, passo adattivo per ogni peso
```

Per questo progetto Momentum è il primo esperimento più semplice da
implementare e da spiegare. Adam è una seconda opzione interessante se il
training continua a oscillare o diventa difficile scegliere il learning rate.

### AdamW

**AdamW** è una variante di Adam che separa il *weight decay* dall'aggiornamento
adattivo dei gradienti. Il weight decay riduce gradualmente la grandezza dei
pesi e può aiutare a limitare l'overfitting.

In forma semplificata, Adam calcola prima il proprio aggiornamento adattivo:

```text
peso = peso - learning_rate * media_gradiente /
        (sqrt(media_gradiente_quadrato) + epsilon)
```

AdamW applica inoltre separatamente il decadimento:

```text
peso = (1 - learning_rate * weight_decay) * peso
```

La separazione è importante: per gli ottimizzatori adattivi, aggiungere
semplicemente una penalità L2 alla loss non equivale in generale ad applicare
il weight decay. Questo è il punto centrale del lavoro originale su
[AdamW](https://arxiv.org/abs/1711.05101).

AdamW è una scelta comune per il pretraining dei Transformer e degli LLM, ma
introduce altri iperparametri: learning rate, `beta1`, `beta2`, `epsilon` e
weight decay. In implementazioni reali il weight decay viene spesso applicato
alle matrici dei pesi, non ai bias o ai parametri `gamma`/`beta` della
LayerNorm.

### Altri ottimizzatori moderni

AdamW è un punto di riferimento, non una legge universale. Esistono altre
famiglie interessanti:

- **Adafactor**: riduce la memoria necessaria per il secondo momento
  fattorizzando le statistiche delle matrici;
- **Lion**: usa una direzione basata sul segno del momentum, con meno stato ma
  dinamiche diverse da AdamW;
- **Sophia**: usa una stima diagonale della curvatura, cioè dell'Hessiana, e
  limita l'ampiezza degli aggiornamenti. Il lavoro originale riporta vantaggi
  in specifici esperimenti di pretraining, ma non è lo standard universale;
- **Muon** e **SOAP**: usano precondizionatori matriciali per alcuni gradienti.
  Sono interessanti per la ricerca e per grandi modelli, ma richiedono
  implementazioni e tuning più complessi.

Una valutazione sistematica recente sottolinea che i confronti tra questi
ottimizzatori sono sensibili al tuning e al budget di training: le alternative
possono essere promettenti, ma AdamW resta il riferimento pratico più comune.
Vedere [Fantastic Pretraining Optimizers and Where to Find Them](https://arxiv.org/abs/2509.02046)
e [Sophia](https://arxiv.org/abs/2305.14342).

###

La validation loss può essere più bassa della training loss perché la training loss
viene calcolata mentre i pesi cambiano durante l’epoca, mentre la validation loss
usa il modello già aggiornato e stabile.
