# Caso di studio — sequenze di parentesi

Progetto didattico in C++17: classifica stringhe ASCII come parentesi
bilanciate (`1`) o non bilanciate (`0`). Include forward pass, backpropagation,
training, checkpoint e strumenti per generare e analizzare i dati.

Questo caso di studio usa il [core Optimized](../../optimized/transformer.hpp)
del [Transformer Playground](../../README.md) e il suo
[classificatore lineare](../../optimized/classification.hpp). L’adattatore
[ASCII](../ascii_dataset.hpp) converte le sequenze in ID numerici per studiare
capacità del modello, dati di training e ottimizzazioni computazionali.

Il modello predefinito è il checkpoint a due head con oversampling ×2 in
`models/transformer_model.txt`. Sul benchmark di sviluppo raggiunge 27.777/28.000
(99,20%) e sul test standard 3.972/4.000 (99,30%). Tutte le sette categorie
aggregate superano il 97%; i sottogruppi più difficili non tutti. Il benchmark
è stato usato per guidare le prove e non è un test vergine. Vedi
[diario di design](docs/desing_log.md) per risultati e limiti.

## Compilazione

Dalla cartella `examples/parentheses/` serve un compilatore C++17 e `make`; Python 3 è necessario solo per tool e test.

```sh
make m1                         # MacBook Air M1
make pi1 CXX=g++                # Raspberry Pi 1 B+ V1.2, compilare sul Pi
make                             # profilo CPU portabile
```

Gli eseguibili sono in `build/m1-float/`, `build/pi1-float/` e
`build/portable-float/`.

## Usare il modello predefinito

```sh
./build/m1-float/transformer_encoder predict
./build/m1-float/transformer_encoder predict \
  datasets/parentheses_benchmark_all_test_set.txt --quiet
```

Senza `--model-dir`, `predict` legge il modello migliore da `models/`.
L'opzione `--quiet` evita una riga di output per ogni esempio.

Risultati del checkpoint ×2:

| Misura | Corrette |
|---|---:|
| Test standard | 3.972/4.000 (99,30%) |
| Benchmark completo | 27.777/28.000 (99,20%) |
| IID | 3.940/4.000 (98,50%) |
| Deep | 3.997/4.000 (99,93%) |
| Flat | 3.994/4.000 (99,85%) |
| Mixed | 3.966/4.000 (99,15%) |
| Premature error | 3.981/4.000 (99,53%) |
| Unfinished error | 3.977/4.000 (99,43%) |
| Multiple errors | 3.922/4.000 (98,05%) |

`deep` è una categoria del benchmark con negativi a conteggi diversi; il suo
risultato non dimostra da solo che il modello abbia imparato ogni regola di
validità. Negativi a conteggi uguali e violazioni centrali restano sotto il
97% in sottogruppi separati.

## Training e checkpoint

Training da zero sui dataset correnti, salvando in una directory separata:

```sh
./build/m1-float/transformer_encoder train \
  datasets/parentheses_training_set.txt \
  --validation datasets/parentheses_validation_set.txt \
  --epochs 100 --patience 10 --learning-rate 0.003 --momentum 0.9 \
  --heads 2 --model-dir models/new_run
```

Per continuare dalla run predefinita, aggiungere `--resume`; usare le stesse
opzioni di shuffle/oversampling della run originale:

```sh
./build/m1-float/transformer_encoder train \
  datasets/parentheses_training_set.txt \
  --validation datasets/parentheses_validation_set.txt \
  --epochs 10 --patience 5 --resume
```

Il modello migliore (`transformer_model.txt`) è quello con validation loss
minima; `transformer_model_latest.txt` conserva l'ultima epoca, i buffer di
Momentum e i metadati per il resume. Senza `--resume`, un training nella stessa
directory sovrascrive i checkpoint. Per prove brevi usare una directory
separata: `--limit 10 --epochs 2 --model-dir models/smoke`.

Opzioni principali:

- `--epochs N`: limite massimo di epoche (default 1000);
- `--patience N`: early stopping dopo N epoche senza miglioramento validation;
- `--learning-rate X`: passo del gradiente (default 0.003);
- `--momentum X`: memoria del gradiente (default 0.9; `0` disabilita Momentum);
- `--heads N`: numero di head in un training nuovo (default 1; il modello finale usa 2);
- `--model-dir DIR`: directory di checkpoint;
- `--limit N`: legge al massimo N esempi da ciascun file.

La validation guida l'early stopping. Il test va usato per valutare, non per
scegliere epoche o iperparametri. Spiegazioni in [teoria avanzata](../../docs/advanced_theory.md).

### Riprodurre il confronto ×1/×2

Il confronto controllato parte dal checkpoint sorgente
`models/experiment_two_heads_swap/` e genera run isolate:

```sh
python3 tools/compare_oversampling.py --output-dir build/regen_x2
```

Il tool esegue entrambe le continuazioni; il benchmark serve solo alla
valutazione finale. Per promuovere il risultato ×2 al modello predefinito,
dopo il completamento copiare entrambi i checkpoint:

```sh
cp build/regen_x2/factor_2/transformer_model.txt models/transformer_model.txt
cp build/regen_x2/factor_2/transformer_model_latest.txt models/transformer_model_latest.txt
```

Il controllo ×1 serve al confronto; i suoi pesi e la copia archivistica del ×2
sono stati rimossi. Risultati e protocollo sono nel log.

Per preparare soltanto il selettore delle coppie centrali:

```sh
python3 tools/compare_oversampling.py --prepare-only \
  --output-dir build/oversampling_inputs
```

Il training accetta `--oversample FILE --oversample-factor N`. Gli esempi
selezionati devono essere già presenti nel training; sono ripetuti nello stesso
ordine mescolato per epoca. Il selettore e `--shuffle-seed` vanno ripassati al
resume.

## Dataset

Il formato è un numero di righe, poi `label sequenza` per riga. I dataset attivi:

- `parentheses_training_set.txt`: 32.512 esempi, classi bilanciate;
- `parentheses_validation_set.txt`: 6.502 esempi, classi bilanciate;
- `parentheses_test_set.txt`: 4.000 esempi;
- `parentheses_benchmark_all_test_set.txt`: sette categorie, 28.000 esempi;
- `parentheses_swap_pairs.jsonl`: provenienza delle coppie usate nel rinforzo.

Per rigenerare training, validation, test e manifest correnti:

```sh
python3 tools/generate_parentheses_dataset.py --swap-pairs
```

Questo comando sovrascrive i dataset correnti ma non i checkpoint. La lunghezza
massima è 32; gli split escludono il benchmark. Altre ricette sono disponibili
con `python3 tools/generate_parentheses_dataset.py --help`.

## Analisi e verifiche

Analisi degli errori per categoria, lunghezza, profondità e prima violazione:

```sh
python3 tools/analyze_parentheses_errors.py \
  ./build/m1-float/transformer_encoder \
  datasets/parentheses_benchmark_all_test_set.txt \
  --benchmark-categories --target-accuracy 97
```

Suite di test: `make PROFILE=m1 test`.

## Architettura e file

Il checkpoint finale usa embedding ASCII 128×16, due blocchi encoder, due head
da 8 dimensioni, FFN 16→20→16, LayerNorm, residual connection e pooling `[CLS]`.
Un training nuovo usa una head per default: specificare `--heads 2` per la
configurazione finale. La classificazione produce due logits.

- `main.cpp`: CLI, dataset, training e checkpoint;
- `../ascii_dataset.hpp`: adattatore dei dataset testuali;
- `../../optimized/transformer.hpp`: embedding, encoder e backpropagation;
- `../../optimized/classification.hpp`: pooling e classificazione;
- [Teoria avanzata](../../docs/advanced_theory.md): concetti Transformer e training;
- `docs/todos.md`: possibili sviluppi dell’esperimento;
- `docs/desing_log.md`: decisioni e risultati sperimentali;
- [Prestazioni](../../docs/performance.md): misure e benchmark prestazionale;
- `tools/`: generatori, analisi, benchmark e riproduzione del confronto;
- `tools/tests/`: verifiche dei dataset e della CLI;
- `../../optimized/tests/numerics.cpp`: verifiche numeriche, gradienti e riuso dei buffer.

Il programma è didattico: usa caratteri ASCII, training sequenziale e dataset
caricati in RAM. L'attenzione ha costo quadratico nella lunghezza della sequenza.
