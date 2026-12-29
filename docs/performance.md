# Prestazioni su M1 e Raspberry Pi 1 B+

Questa pagina documenta la prima fase di ottimizzazione, condotta sul modello
con embedding di dimensione 10. La configurazione successiva a due blocchi e
due head e i relativi risultati sono descritti nel [diario di design](../examples/parentheses/docs/desing_log.md).

## Che cosa è cambiato

L'architettura resta la stessa: embedding ASCII `128 × 10`, una testa di
self-attention, feed-forward `10 → 20 → 10`, due LayerNorm, mean pooling e
classificatore binario. Resta un aggiornamento per parola, ora con Momentum:
nessun cambio silenzioso di batch size, learning rate, Momentum o dataset.

Le ottimizzazioni sono nel modo in cui i calcoli vengono eseguiti:

- matrici contigue, anziché un vettore separato per ogni riga;
- pesi, attivazioni e gradienti in `float` (32 bit); la somma delle loss
  dell'epoca rimane in `double`;
- buffer di forward e backward riutilizzati: dopo aver visto una parola
  abbastanza lunga, le parole di lunghezza minore o uguale non richiedono
  nuove allocazioni nel percorso numerico;
- prodotti con matrici trasposte senza costruire copie delle trasposte;
- positional encoding calcolato solo per le nuove posizioni incontrate;
- normalizzazione e trasformazione affine fuse, con inversa della deviazione
  standard conservata per il backward;
- aggiornamento delle sole righe di embedding dei caratteri presenti nella
  parola, accumulando correttamente i contributi dei caratteri ripetuti;
- caricamento dei dataset senza vettori intermedi copiati;
- `predict --quiet` per evitare una stampa per ogni parola;
- compilazione con `-O3`, LTO e opzioni specifiche per la CPU.

Non sono necessarie librerie numeriche esterne. Non si usa `-ffast-math`,
che potrebbe compromettere le verifiche sui valori non finiti.

## Perché un profilo specifico per il Pi B+

Il target è il **Raspberry Pi 1 Model B+**, non il Pi 3 B+. Il suo BCM2835
contiene un singolo core ARM1176JZF-S: le ottimizzazioni privilegiano memoria,
allocazioni e lavoro evitabile, anziché il parallelismo tra core.
Fonte: [documentazione Raspberry Pi](https://www.raspberrypi.com/documentation/computers/processors.html).

Su Raspberry Pi OS a 32 bit, compilando direttamente sul Pi:

```sh
make pi1 CXX=g++
./build/pi1-float/transformer_encoder train \
  --validation datasets/parentheses_validation_set.txt --epochs 1
```

Il profilo usa `-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard`: non richiede
NEON o istruzioni ARMv7/ARMv8. Queste opzioni presuppongono il compilatore e
le librerie hard-float del sistema; non rendono il compilatore del Mac un
cross-compiler Linux. Per il significato delle opzioni vedere il
[manuale GCC](https://gcc.gnu.org/onlinedocs/gcc/ARM-Options.html).

Sul Mac M1:

```sh
make m1
./build/m1-float/transformer_encoder train \
  --validation datasets/parentheses_validation_set.txt --epochs 1
```

Su entrambe le macchine aggiungere `--resume` per proseguire dall'ultima
epoca salvata. I binari non sono intercambiabili tra macOS e Linux; i
checkpoint testuali sì, a parità di architettura del modello.

## Misure ripetibili

I comandi di compilazione, benchmark e test di questa guida si eseguono dalla
cartella `examples/parentheses/`, dove si trovano i dataset e i checkpoint.

Il benchmark usa directory temporanee e non modifica `models/`. Misura
l'intero processo: lettura dei dataset, training, validation e salvataggio.
Riporta tempo reale (*wall*) e tempo di CPU, con la mediana di più run.
Python 3 serve per il benchmark, non per eseguire il modello.

```sh
make PROFILE=m1 benchmark
```

Sul Pi iniziare con un campione piccolo:

```sh
make PROFILE=pi1 CXX=g++ benchmark BENCH_ARGS="--limit 1000 --epochs 1 --repeats 3"
```

`--limit` si applica separatamente a training e validation. Per confrontare
due versioni, conservare il vecchio eseguibile e compilarle con le stesse
opzioni di ottimizzazione:

```sh
python3 tools/benchmark.py build/m1-float/transformer_encoder \
  --reference /percorso/vecchio_eseguibile --limit 20000 --epochs 2 --repeats 3
```

Misura locale del 1 ottobre 2026, Mac ARM64, Apple Clang 17, profilo M1:
20.000 esempi di training e 20.000 di validation, due epoche, tre run.
Entrambe le versioni compilate con `-O3 -DNDEBUG -flto -fno-math-errno
-mcpu=apple-m1`.

| Versione | Mediana tempo reale | Mediana tempo CPU |
|---|---:|---:|
| Codice precedente, compilato in release | 3,727 s | 3,168 s |
| Codice ottimizzato, `float` + Momentum | 1,036 s | 0,971 s |
| Rapporto precedente / ottimizzato | 3,60× | 3,26× |

Sono misure locali, non una promessa sui tempi del Pi né sul tempo di
un'epoca completa. Il confronto è contro il vecchio codice **già ottimizzato
dal compilatore**, non contro un eseguibile compilato senza `-O3`.
Questi campioni servono a misurare il costo di esecuzione, non l'accuratezza.
Il Raspberry Pi non è stato disponibile per una prova hardware.

## Correttezza e compatibilità

I checkpoint V2, V3 e V4 mantengono struttura e ordine dei parametri. V4 salva
anche i buffer Momentum necessari per un resume fedele. Caricando un vecchio
checkpoint V2/V3, i buffer vengono inizializzati a zero; i numeri vengono
arrotondati a `float`; per il
confronto in doppia precisione si può usare:

```sh
make PROFILE=m1 PRECISION=double
```

È stato inoltre corretto un errore nel backward della LayerNorm: mancava
il fattore `1 / sqrt(varianza + epsilon)`. Questo e il passaggio a `float`
possono cambiare il percorso di training. I benchmark confrontano il costo
della stessa architettura e dello stesso carico di lavoro, non affermano che
le sequenze delle loss siano identiche. La formula posizionale preesistente
è invece conservata per non reinterpretare gli input dei vecchi modelli.

```sh
make PROFILE=m1 test
```

I test verificano i prodotti matriciali, tutti i 2.042 gradienti tramite
differenze finite in `double`, il riuso dei buffer senza nuove allocazioni,
il round-trip dei pesi, il resume, il conteggio delle epoche, l'early stopping,
gli input multipli e i limiti per file. I test CLI usano directory temporanee.
È stato anche verificato un checkpoint prodotto dal vecchio programma:
nessuna classificazione diversa su 20.000 esempi di validation con il nuovo
eseguibile. Non è una garanzia di equivalenza bit per bit per ogni input.

## Limiti che restano

Il training è sequenziale e i dataset sono ancora interamente in RAM.
L'attenzione ha costo quadratico rispetto alla lunghezza della parola; il
modello è piccolo, ma centinaia di migliaia di parole restano molto lavoro
per il Pi B+. I tempi reali vanno misurati su quel dispositivo. Non è stata
ridotta la frequenza della validation né il numero di esempi del training
normale per ottenere il miglioramento di prestazioni.

`train` crea `models/` quando manca. Il salvataggio su macOS/Linux passa per
un file temporaneo e una sostituzione tramite rename: riduce il rischio di
lasciare un checkpoint troncato se il processo termina durante la scrittura.
Non è una garanzia contro guasti della scheda SD o perdita di alimentazione.
