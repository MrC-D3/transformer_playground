# Transformer Playground

Laboratorio didattico per comprendere i Transformer in C++17, dalle operazioni
matematiche fondamentali al training e alle ottimizzazioni computazionali.
Tutte le demo e le verifiche numeriche usano sequenze e valori sintetici definiti
nel codice.

## Struttura

| Livello | Contenuto |
| --- | --- |
| [include/](include/) | Interfaccia matriciale, token, embedding, positional encoding, encoder, backpropagation e classificazione. |
| [include/backends/](include/backends/) | Due implementazioni delle operazioni matriciali, selezionabili durante la compilazione. |
| [demos/](demos/) | Forward, backward e training su dati sintetici. |
| [tests/](tests/) | Verifiche numeriche e controllo delle allocazioni. |
| [docs/](docs/theory.md) | Teoria generale, letteratura e ottimizzazione computazionale. |

## Backend numerici

Il [modello Transformer](include/transformer.hpp), il [classificatore](include/classification.hpp)
e le demo sono condivisi. Le architetture, il numero di head, l'inizializzazione
e l'aggiornamento dei parametri seguono le stesse operazioni con entrambi i
backend. La precisione è un'opzione di compilazione indipendente.

| Backend | Implementazione |
| --- | --- |
| `basic` (predefinito) | [Matrici per righe](include/backends/basic.hpp), triplo ciclo del prodotto matriciale e trasposte esplicite. |
| `optimized` | [Memoria contigua](include/backends/optimized.hpp), accessi sequenziali, prodotti con trasposte implicite e buffer riutilizzabili. |

[`matrix.hpp`](include/matrix.hpp) seleziona il backend in fase di compilazione
ed espone la stessa interfaccia al modello.

## Il Transformer come componente

Una [`TokenSequence`](include/token_sequence.hpp) è una sequenza ordinata di
`TokenId`. `TokenEmbedding` associa ciascun ID a una riga di una tabella
apprendibile; l'encoder elabora le rappresentazioni con le informazioni
posizionali e produce un vettore per token. Durante il backward, il gradiente
in ingresso proviene dal componente che usa l'output dell'encoder.

```text
TokenSequence -> TokenEmbedding -> positional encoding -> Encoder -> Matrix
                       ^                                  |
                       |------------- backward -----------|
```

Il significato degli ID, il vocabolario, la tokenizzazione e i target sono
scelte dell'applicazione. Il classificatore generico supporta mean pooling e
pooling tramite prefisso apprendibile, con cross-entropy e backpropagation.

## Compilazione ed esecuzione

Servono un compilatore C++17 e `make`. Dalla root del repository si può
compilare ed eseguire il backend leggibile.

```sh
make BACKEND=basic
./build/basic-portable-float/transformer_demo
./build/basic-portable-float/training_demo
```

Gli stessi programmi possono essere compilati con il backend efficiente.

```sh
make BACKEND=optimized
./build/optimized-portable-float/transformer_demo
./build/optimized-portable-float/training_demo
```

[`demos/demo.cpp`](demos/demo.cpp) mostra forward e backward attraverso due
blocchi encoder e due head. [`demos/training_demo.cpp`](demos/training_demo.cpp)
usa un blocco con una head e ripete un esempio sintetico per osservare la
cross-entropy e la propagazione dei gradienti. Per confrontare i due backend
si usano gli stessi programmi, input e opzioni di compilazione.

`PRECISION=double` seleziona FP64 per entrambi i backend. `PROFILE=m1` e
`PROFILE=pi1` selezionano rispettivamente Apple M1 e Raspberry Pi 1 B+.
La compilazione per Pi va eseguita sul dispositivo.

## Verifiche numeriche

```sh
make BACKEND=basic test
make BACKEND=optimized test
```

`make test-all` esegue entrambe le versioni della stessa suite numerica in FP64.
I test verificano prodotti matriciali, positional encoding, embedding,
LayerNorm, gradienti del modello con una e due head e round-trip dei parametri
in memoria. I test delle allocazioni misurano il costo dei temporanei e il
riuso dei buffer dopo il warm-up.

## Documentazione generale

- [Teoria del Transformer e del training](docs/theory.md) — dai token alla
  discesa del gradiente e alle funzioni di loss.
- [Teoria avanzata](docs/advanced_theory.md) — multi-head attention, profondità,
  ottimizzatori, generalizzazione e alternative architetturali.
- [Prestazioni e correttezza numerica](docs/performance.md) — backend matriciali,
  precisione, differenze finite e profili hardware.

Per approfondire la letteratura, sono disponibili le letture su
[Attention Is All You Need](docs/attention_is_all_you_need.md),
[contesto e terminologia](docs/context.md),
[Neural Machine Translation by Jointly Learning to Align and Translate](docs/neural_machine_translation_by_jointly_learning_to_align_and_translate.md),
[Recurrent Neural Network Grammars](docs/recurrent_neural_network_grammars.md) e
[Kimi K3](docs/kimi_k3.md).
