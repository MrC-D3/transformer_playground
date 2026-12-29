# Diario di design

Registro sintetico delle scelte, dei motivi e dei risultati. I checkpoint
intermedi rimossi non sono ricostruibili byte per byte; dataset, ricette e
metriche principali restano nel repository.

## Scelte architetturali

### Embedding e capacità

- La prima idea era un embedding di dimensione 3: una coordinata per identità,
  una per posizione e una per relazione. È un'intuizione didattica, non una
  corrispondenza reale: le dimensioni degli embedding sono latenti.
- Si usa `float` a 32 bit per valori e pesi: scelta pratica per memoria e
  velocità, indipendente dal significato latente delle dimensioni.
- Le prove con dimensione 8 migliorarono poco; passare a 16 migliorò la
  validation. La configurazione corrente usa `d_model=16`.
- Una FFN più larga e un terzo blocco non diedero miglioramenti stabili.
- `[CLS]` è mantenuto come vettore apprendibile che raccoglie informazione per
  classificare l'intera sequenza. Non è stato dimostrato che superi sempre il
  mean pooling, ma è coerente con un compito in cui un token può invalidare
  l'intera sequenza.

### Attention e posizione

- Una head da 16 è il riferimento. Le prove multi-head hanno motivato il
  confronto finale a due head da 8; la variante aggiunge `W_O` apprendibile.
- Il positional encoding sinusoidale semplificato è conservato per compatibilità
  con i checkpoint iniziali. Il relative position bias è stato provato, non ha
  migliorato i risultati ed è stato rimosso. Alternative e formule sono in
  [teoria avanzata](../../../docs/advanced_theory.md).
- Due blocchi encoder, FFN interna da 20, LayerNorm e residual connection sono
  rimasti invariati nel confronto finale.

## Evoluzione dei dati e risultati

| Fase | Modifica e motivo | Esito principale |
|---|---|---|
| Base | Parentesi valide e negative; lunghezza fino a 32 | Il 100% su un test iniziale era fuorviante: i negativi si distinguevano contando le parentesi. |
| Benchmark | Sette categorie strutturali, 4.000 esempi ciascuna | Ha rivelato differenze tra IID, profondità, errori prematuri, finali e multipli. |
| Curriculum | Sequenze più lunghe nelle fasi successive | Non ha generalizzato automaticamente a lunghezze OOD; il progetto si concentra sulle lunghezze viste. |
| Relative bias | Informazione di distanza relativa negli score Q-K | Rimosso dopo un risultato negativo; non risolve da solo il conteggio illimitato. |
| Multi-errori | Più tipi e posizioni della prima violazione | Le sequenze con conteggi uguali erano il sottogruppo più difficile. |
| Deep-balanced | A ogni positivo profondo aggiunto un negativo abbinato | Deep arrivò a 4.000/4.000, ma `multiple_errors` restò a 3.806/4.000. |
| Coppie swap | Coppie valida/invalida che differiscono in due posizioni, a conteggi uguali | Modello sorgente: benchmark 27.772/28.000; multi-error 3.835/4.000. |
| Oversampling ×1/×2 | Ripetere entrambi i membri delle coppie con prima violazione centrale | ×2 portò multi-error a 3.922/4.000; ×1 a 3.872/4.000. |

La generazione dei negativi per swap controlla l'invalidità con un oracolo; uno
scambio di due parentesi non rende sempre invalida la sequenza. Coppie dello
stesso split hanno lunghezza e massimo bilancio di prefisso uguali. Il training
e validation restano bilanciati per classe.

## Confronto finale ×1/×2

Le due continuazioni partirono dai pesi migliori della run swap (epoca 44), con
Momentum azzerato, stessi dati, shuffle riproducibile e validation non pesata.
×1 ripresenta ogni esempio una volta; ×2 ripresenta due volte i 1.280 esempi
selezionati (640 coppie centrali). Il confronto non ha lo stesso numero di
aggiornamenti fino al checkpoint migliore e deriva da una sola inizializzazione.

| Metrica | ×1 | ×2 |
|---|---:|---:|
| Test standard | 3.973/4.000 | 3.972/4.000 |
| Benchmark | 27.777/28.000 | 27.777/28.000 |
| Multiple errors | 3.872/4.000 | 3.922/4.000 |
| Negativi a conteggi uguali | 545/662 | 600/662 |
| Negativi centrali a conteggi uguali | 278/372 | 329/372 |

×2 supera il 97% in tutte le sette categorie aggregate (minimo 98,05%), ma
resta sotto il 97% nei negativi a conteggi uguali (90,63%) e centrali (88,44%).
Il benchmark complessivo è pari a ×1; il guadagno sul gruppo mirato è
compensato da regressioni altrove. ×2 ha richiesto 1.013.760 aggiornamenti fino
al migliore, contro 552.704 per ×1. Non si conclude che ×2 sia universalmente
migliore né che il problema sia risolto per ogni stringa possibile.

## Modello predefinito e conservazione

Il checkpoint ×2 è stato promosso in `models/`: `predict` lo carica senza
`--model-dir`, e `train --resume` riparte dal relativo checkpoint latest.
La configurazione del modello è descritta nel README e i risultati sono
registrati in questo log.

Si conserva il checkpoint migliore della run swap, richiesto per riprodurre il
confronto. Le copie ×2 e baseline single-head, il controllo ×1, il checkpoint
latest della sorgente, il backup storico e i log temporanei sono stati rimossi;
risultati e decisioni restano qui e nel README.

## Limiti e prossime prove possibili

- Il benchmark è stato consultato durante lo sviluppo: non è un test vergine.
- Lunghezze brevi e dispari non hanno una misura strutturata completa.
- Le sette categorie aggregate nascondono sottogruppi difficili; consultarne
  l'analisi prima di dichiarare un miglioramento.
- Per conclusioni più solide servono più seed, budget di aggiornamenti
  comparabili e un holdout indipendente.
- AdamW, mini-batch e scheduler restano alternative future; nessuna è stata
  implementata in questa linea di esperimenti.
