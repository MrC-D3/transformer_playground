# TODO

## Obiettivo chiuso

Il classificatore di parentesi raggiunge almeno il 97% nelle sette categorie
aggregate del benchmark. Il modello predefinito è `models/`; accuratezza benchmark 99,20%,
`multiple_errors` 98,05%. I sottogruppi a conteggi uguali e violazione centrale
restano sotto il 97%. Il benchmark è già stato usato per guidare gli esperimenti.
Dettagli in [desing_log.md](desing_log.md).

## Possibili lavori futuri

- [ ] **Esperimento: training da zero con oversampling ×2.** Il modello
  predefinito è stato ottenuto in due fasi: training da pesi casuali, poi
  continuazione dal checkpoint migliore (`models/experiment_two_heads_swap/`)
  con oversampling ×2 delle coppie swap con prima violazione centrale.
  Verificare se si ottengono risultati paragonabili applicando lo stesso
  oversampling fin dalla prima epoca, senza checkpoint sorgente né curriculum.
  Come primo screening basta una run, confrontando test standard e categorie
  aggregate del benchmark con il modello attuale: quest'ultimo è anch'esso il
  risultato di una singola run, quindi la sua riproducibilità non è stata
  misurata. Considerare il nuovo risultato promettente se resta almeno al 97%
  in ciascuna categoria e non peggiora materialmente il test standard. Per
  confrontare la robustezza delle ricette, ripetere poi entrambe — baseline a
  due fasi e training da zero ×2 — con più seed e budget comparabili. Se il
  nuovo metodo regge il confronto,
  aggiornare il modello predefinito e semplificare la rigenerazione rimuovendo
  il checkpoint sorgente e il confronto/curriculum a due fasi non più necessari.
  Non rimuovere i dati o gli strumenti di valutazione necessari a rigenerare e
  verificare il modello.
- [ ] Preparare un benchmark indipendente mai consultato, includendo sequenze
  corte e lunghezze dispari; non usarlo per scegliere modelli o iperparametri.
- [ ] Valutare se migliorare i sottogruppi strutturali difficili senza peggiorare
  le altre categorie.
- [ ] Solo in un esperimento separato, confrontare Momentum con AdamW, mini-batch
  e learning-rate scheduler.

Questi punti sono idee, non attività in corso. Non modificare dataset o modello
predefinito senza registrare prima domanda, confronto e criterio di successo.
