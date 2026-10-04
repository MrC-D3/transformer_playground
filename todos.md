# TODO — Evoluzione del classificatore Transformer

Questo file raccoglie le possibili evoluzioni del progetto. L'obiettivo è mantenere
il programma didattico comprensibile, introducendo la complessità in modo graduale.

## Priorità alta

### 1. Sostituire Momentum con AdamW

- [ ] Implementare Adam.
- [ ] Implementare AdamW, separando il weight decay dall'aggiornamento adattivo.
- [ ] Salvare e ripristinare nei checkpoint anche i buffer dell'ottimizzatore.
- [ ] Confrontare AdamW con Momentum usando gli stessi dataset e la stessa metrica.

AdamW dovrebbe essere il primo candidato per il training ordinario, mentre Momentum
può rimanere disponibile come baseline semplice e didattica.

### 2. Introdurre i mini-batch

- [ ] Elaborare più parole prima di aggiornare i pesi.
- [ ] Rendere configurabile la dimensione del batch.
- [ ] Calcolare loss e gradienti medi sul batch.
- [ ] Misurare memoria e velocità su MacBook e Raspberry Pi.

Attualmente il modello aggiorna i pesi dopo ogni parola. I mini-batch dovrebbero
rendere il calcolo più efficiente e il gradiente meno rumoroso.

### 3. Aggiungere un learning-rate scheduler

- [ ] Implementare una riduzione del learning rate quando la validation loss smette
  di migliorare (`ReduceLROnPlateau`).
- [ ] Valutare in seguito warmup e cosine decay.
- [ ] Salvare nel checkpoint il learning rate corrente e lo stato dello scheduler.

### 4. Rendere i negativi più difficili

- [ ] Generare parole negative con piccole modifiche a parole vere.
- [ ] Distinguere tra negativi casuali e negativi quasi-validi.
- [ ] Verificare che una parola non compaia sia tra i positivi sia tra i negativi.
- [ ] Misurare le prestazioni separatamente sui due tipi di negativi.

Il modello deve imparare caratteristiche linguistiche, non soltanto riconoscere
stringhe casuali molto diverse dalle parole italiane.

### 5. Verificare la divisione dei dataset

- [ ] Evitare che varianti quasi identiche della stessa parola finiscano in split
  diversi.
- [ ] Mantenere separati training, validation e test.
- [ ] Documentare la procedura di generazione e divisione dei dataset.
- [ ] Conservare un test set indipendente fino alla fine dell'esperimento.

## Priorità media

### 6. Regolarizzazione

- [ ] Aggiungere dropout configurabile nei blocchi Transformer.
- [ ] Aggiungere weight decay.
- [ ] Confrontare i risultati con e senza regolarizzazione.
- [ ] Verificare se la differenza tra training loss e validation loss diminuisce.

### 7. Migliorare il pooling finale

Confrontare diverse modalità per trasformare i vettori di tutti i caratteri in un
unico vettore per la parola:

- [ ] media dei vettori;
- [ ] massimo per dimensione;
- [ ] token speciale `[CLS]`;
- [ ] attention pooling, in cui il modello impara quali caratteri pesare di più;
- [ ] combinazione di media e massimo.

### 8. Aumentare gradualmente la capacità del Transformer

- [ ] Rendere configurabile il numero di blocchi encoder.
- [ ] Rendere configurabile il numero di attention head.
- [ ] Verificare che `d_model` sia divisibile per il numero di head.
- [ ] Misurare il compromesso tra capacità, accuratezza, memoria e tempo.

Più blocchi e più head non garantiscono automaticamente risultati migliori: possono
anche aumentare overfitting e costi computazionali.

### 9. Migliorare la rete feed-forward

- [ ] Rendere configurabile la dimensione interna della Feed-Forward Network.
- [ ] Confrontare ReLU, GELU e SiLU/Swish.
- [ ] Misurare l'effetto sulla validation loss e non solo sulla training loss.

### 10. Metriche e analisi degli errori

- [ ] Stampare accuracy, precision, recall e F1-score.
- [ ] Stampare la matrice di confusione.
- [ ] Rendere configurabile la soglia decisionale del classificatore.
- [ ] Elencare alcuni falsi positivi e falsi negativi.
- [ ] Valutare eventualmente ROC-AUC e precision-recall curve.

L'accuracy da sola non mostra sempre quali errori il modello commette.

## Priorità bassa o sperimentale

### 11. Embedding e caratteri

- [ ] Valutare il supporto Unicode oltre al sottoinsieme ASCII.
- [ ] Gestire esplicitamente accenti e apostrofi italiani.
- [ ] Confrontare embedding di carattere con embedding di n-grammi o subword.
- [ ] Aggiungere, se utile, caratteristiche esplicite come posizione iniziale/finale.

### 12. Addestramento più efficiente

- [ ] Raggruppare parole di lunghezza simile per ridurre il padding.
- [ ] Usare maschere per ignorare il padding.
- [ ] Valutare parallelismo tra esempi del batch.
- [ ] Misurare nuovamente le prestazioni su MacBook Air M1 e Raspberry Pi Model B+.

### 13. Obiettivi alternativi

- [ ] Separare chiaramente il classificatore encoder-only dal futuro decoder.
- [ ] Riutilizzare, dove sensato, l'idea degli embedding ma non assumere che i pesi
  del classificatore siano direttamente adatti alla generazione del carattere
  successivo.
- [ ] In futuro valutare un obiettivo di language modeling autoregressivo.

## Ordine consigliato

1. AdamW.
2. Mini-batch.
3. Learning-rate scheduler.
4. Dataset negativi più difficili e split verificati.
5. Dropout e weight decay.
6. Metriche e analisi degli errori.
7. Pooling migliore.
8. Più blocchi e più head.
9. Attività sperimentali su caratteri, padding e decoder.

Ogni modifica dovrebbe essere valutata mantenendo fissi, quando possibile, dataset,
seed, numero di epoche e criterio di early stopping. Altrimenti non sapremmo se un
miglioramento dipende davvero dalla modifica oppure da condizioni di training diverse.
