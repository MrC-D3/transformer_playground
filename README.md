# Transformer Playground

Laboratorio didattico per comprendere i Transformer attraverso implementazioni
in C++17, dalle operazioni matematiche fondamentali al training e alle
ottimizzazioni computazionali. I compiti di classificazione sono utilizzati come
esercizi per osservare il comportamento del modello e verificarne l'apprendimento.

## Percorso didattico

| Esempio | Argomenti |
| --- | --- |
| [Basic](basic/README.md) | Embedding, positional encoding, single-head self-attention, residual connection, LayerNorm, feed-forward, mean pooling, loss e backpropagation manuale. |
| [Optimized](optimized/README.md) | Multi-head attention, più blocchi encoder, token `[CLS]`, Momentum, checkpoint, verifiche numeriche, prestazioni e sperimentazione con i dataset. |

La versione Basic usa parole ASCII e raccoglie le operazioni essenziali in
un unico file C++. La versione Optimized usa sequenze di parentesi per esplorare
la capacità del modello di apprendere relazioni tra token e per approfondire
validazione sperimentale, generalizzazione e analisi degli errori. Entrambi gli
esempi includono i dati e gli strumenti necessari ai rispettivi esperimenti.

## Documentazione

- [Teoria del Transformer e del training](basic/theory.md) — introduzione
  dettagliata, dalla rappresentazione dei token alla discesa del gradiente.
- [Teoria della versione avanzata](optimized/_docs/theory.md) — attenzione,
  profondità, ottimizzatori e concetti usati negli esperimenti successivi.
- [Diario di design](optimized/_docs/desing_log.md) — scelte architetturali,
  risultati, limiti e lezioni apprese dai confronti sperimentali.
- [Prestazioni e correttezza numerica](optimized/_docs/performance.md) —
  ottimizzazioni per Apple M1 e Raspberry Pi 1 B+, benchmark e differenze finite.
- [Possibili sviluppi](optimized/_docs/todos.md).

Per approfondire la letteratura, sono disponibili le letture su
[Attention Is All You Need](optimized/_docs/attention_is_all_you_need.md),
[contesto e terminologia](optimized/_docs/context.md),
[Neural Machine Translation by Jointly Learning to Align and Translate](optimized/_docs/neural_machine_translation_by_jointly_learning_to_align_and_translate.md),
[Recurrent Neural Network Grammars](optimized/_docs/recurrent_neural_network_grammars.md) e
[Kimi K3](optimized/_docs/kimi_k3.md).

## Esecuzione

Ogni esempio è autonomo. Serve un compilatore C++17; l'esempio avanzato usa
anche `make` e Python 3 per gli strumenti e i test.

Questi comandi avviano l'implementazione minimale dalla root del repository.

```sh
cd basic
c++ -std=c++17 -O2 -Wall -Wextra -pedantic main.cpp -o transformer_encoder
./transformer_encoder train --limit 10 --epochs 2 --validation datasets/validation_set.txt
./transformer_encoder predict --limit 10
```

Questi comandi avviano l'implementazione avanzata dalla root del repository.

```sh
cd optimized
make
make test
./build/portable-float/transformer_encoder predict --limit 10 --quiet
```

Le run brevi servono a verificare il flusso di esecuzione. Le istruzioni per
addestramento, checkpoint, riproduzione degli esperimenti e benchmark sono nei
README dei due esempi. Per addestrare la versione avanzata da zero, usare una
directory di checkpoint dedicata con `--model-dir` per conservare i pesi forniti.
