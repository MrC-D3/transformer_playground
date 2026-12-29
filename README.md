# Transformer Playground

Laboratorio didattico per comprendere i Transformer attraverso implementazioni
in C++17, dalle operazioni matematiche fondamentali al training e alle
ottimizzazioni computazionali.

## Struttura

| Livello | Contenuto |
| --- | --- |
| [common/](common/token_sequence.hpp) | Identificativi numerici dei token e sequenze. |
| [basic/](basic/transformer.hpp) | Matrici semplici, embedding, positional encoding, un blocco encoder, single-head attention e backpropagation. |
| [optimized/](optimized/transformer.hpp) | Matrici contigue, multi-head attention, più blocchi encoder, prefisso apprendibile, Momentum e buffer riutilizzabili. |
| [docs/](docs/theory.md) | Teoria generale, letteratura e ottimizzazione computazionale. |
| [examples/](examples/) | Casi di studio, dataset, training, checkpoint e valutazione. |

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
L'adattatore [ASCII per i dataset](examples/ascii_dataset.hpp) viene usato solo
dai casi di studio.

## Esperimenti con sequenze numeriche

Le due demo usano la stessa sequenza `{257, 3, 257, 42}`, un vocabolario di
300 token e embedding di dimensione 4. Stampano le rappresentazioni dell'encoder
e mostrano un aggiornamento dei pesi mediante il gradiente di una coordinata
in uscita. Serve un compilatore C++17.

Dalla root del repository si può eseguire la versione minimale.

```sh
c++ -std=c++17 -O2 -Wall -Wextra -pedantic basic/demo.cpp -o basic/transformer_demo
./basic/transformer_demo
```

La versione avanzata usa due blocchi encoder e due head.

```sh
c++ -std=c++17 -O2 -Wall -Wextra -pedantic optimized/demo.cpp -o optimized/transformer_demo
./optimized/transformer_demo
```

## Documentazione generale

- [Teoria del Transformer e del training](docs/theory.md) — dai token alla
  discesa del gradiente e alle funzioni di loss.
- [Teoria avanzata](docs/advanced_theory.md) — multi-head attention, profondità,
  ottimizzatori, generalizzazione e alternative architetturali.
- [Prestazioni e correttezza numerica](docs/performance.md) — ottimizzazioni
  per Apple M1 e Raspberry Pi 1 B+, benchmark e differenze finite.

Per approfondire la letteratura, sono disponibili le letture su
[Attention Is All You Need](docs/attention_is_all_you_need.md),
[contesto e terminologia](docs/context.md),
[Neural Machine Translation by Jointly Learning to Align and Translate](docs/neural_machine_translation_by_jointly_learning_to_align_and_translate.md),
[Recurrent Neural Network Grammars](docs/recurrent_neural_network_grammars.md) e
[Kimi K3](docs/kimi_k3.md).

## Casi di studio riproducibili

- [Words](examples/words/README.md) — applicazione del core Basic alla
  classificazione di parole ASCII, con mean pooling e dataset Morph-it!.
- [Parentheses](examples/parentheses/README.md) — applicazione del core Optimized
  a sequenze di parentesi, con pooling tramite `[CLS]`, checkpoint e
  [diario degli esperimenti](examples/parentheses/docs/desing_log.md).

I README dei casi di studio descrivono compilazione, training, dataset e
riproduzione delle misure. Gli esperimenti avanzati includono la suite di test
numerici, dei dataset e della CLI (`make test` dalla cartella
`examples/parentheses/`), e i checkpoint originali.
