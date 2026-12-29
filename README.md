# Transformer Playground

Laboratorio didattico per comprendere i Transformer attraverso implementazioni
in C++17, dalle operazioni matematiche fondamentali al training e alle
ottimizzazioni computazionali. Tutte le demo e le verifiche numeriche usano
sequenze e valori sintetici definiti direttamente nel codice.

## Struttura

| Livello | Contenuto |
| --- | --- |
| [common/](common/token_sequence.hpp) | Identificativi numerici dei token e sequenze. |
| [basic/](basic/transformer.hpp) | Matrici semplici, embedding, positional encoding, un blocco encoder, single-head attention e backpropagation. |
| [optimized/](optimized/transformer.hpp) | Matrici contigue, multi-head attention, più blocchi encoder, prefisso apprendibile, Momentum e buffer riutilizzabili. |
| [docs/](docs/theory.md) | Teoria generale, letteratura e ottimizzazione computazionale. |

## Il Transformer come componente

Entrambe le implementazioni ricevono una `TokenSequence`, cioè una sequenza
ordinata di `TokenId`. `TokenEmbedding` associa ciascun ID a una riga di una
tabella apprendibile; l'encoder elabora le rappresentazioni con le informazioni
posizionali e produce un vettore per token. Durante il backward, il gradiente
in ingresso proviene dal componente che usa l'output dell'encoder.

```text
TokenSequence -> TokenEmbedding -> positional encoding -> Encoder -> Matrix
                       ^                                  |
                       |------------- backward -----------|
```

Il significato degli ID, il vocabolario, la tokenizzazione e i target sono
scelte dell'applicazione. I classificatori, il pooling e la cross-entropy
sono disponibili negli header `classification.hpp` delle due implementazioni.

## Demo

- [`basic/demo.cpp`](basic/demo.cpp) — forward e backward con una sequenza di ID numerici.
- [`optimized/demo.cpp`](optimized/demo.cpp) — stessi ID, due blocchi encoder e due head.
- [`basic/training_demo.cpp`](basic/training_demo.cpp) — un singolo esempio sintetico
  ripetuto per osservare la cross-entropy e l'aggiornamento dei pesi lungo tutto il modello.

La demo di training serve a osservare il flusso dei gradienti e la variazione della
loss in memoria. La valutazione della generalizzazione richiederebbe esempi indipendenti.

## Compilazione ed esecuzione

Servono un compilatore C++17 e `make`. Dalla root del repository si possono
compilare ed eseguire le demo.

```sh
make
./build/portable-float/basic_demo
./build/portable-float/optimized_demo
./build/portable-float/training_demo
```

Le verifiche numeriche sono eseguibili con `make test`.

Sono disponibili anche i profili `make m1` per Apple M1 e `make pi1 CXX=g++`
per Raspberry Pi 1 B+ (compilazione sul dispositivo). Impostando `PRECISION=double`
si usa la doppia precisione anche nell'implementazione Optimized.

## Documentazione generale

- [Teoria del Transformer e del training](docs/theory.md) — dai token alla
  discesa del gradiente e alle funzioni di loss.
- [Teoria avanzata](docs/advanced_theory.md) — multi-head attention, profondità,
  ottimizzatori, generalizzazione e alternative architetturali.
- [Prestazioni e correttezza numerica](docs/performance.md) — ottimizzazioni
  delle matrici e dei buffer, precisione, differenze finite e profili hardware.

Per approfondire la letteratura, sono disponibili le letture su
[Attention Is All You Need](docs/attention_is_all_you_need.md),
[contesto e terminologia](docs/context.md),
[Neural Machine Translation by Jointly Learning to Align and Translate](docs/neural_machine_translation_by_jointly_learning_to_align_and_translate.md),
[Recurrent Neural Network Grammars](docs/recurrent_neural_network_grammars.md) e
[Kimi K3](docs/kimi_k3.md).
