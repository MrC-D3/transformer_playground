# Prestazioni e correttezza numerica

La versione [Optimized](../optimized/transformer.hpp) permette di studiare il
costo computazionale dei Transformer, la precisione numerica e il riuso della
memoria. Le verifiche si concentrano sulle operazioni del modello, usando
sequenze sintetiche definite nel codice.

## Rappresentazione delle matrici

La versione Basic rappresenta una matrice come un vettore di vettori. In
Optimized, i valori sono contigui in memoria e ordinati per riga (*row-major*
layout). Questa organizzazione facilita gli accessi sequenziali alla memoria e
la vettorizzazione dei cicli interni dei prodotti matriciali.

Le principali tecniche applicate nella versione Optimized sono le seguenti.

- Uso di `float` a 32 bit per pesi, attivazioni e gradienti, con la possibilità
  di compilare in `double` per confronti numerici.
- Riuso dei buffer del forward e backward, dimensionati alla massima sequenza
  osservata nel percorso numerico.
- Prodotti con matrici trasposte calcolati direttamente, evitando copie.
- Memorizzazione del positional encoding sinusoidale e calcolo delle sole nuove
  posizioni quando la sequenza cresce.
- Fusione della normalizzazione e della successiva trasformazione affine, con
  conservazione dell'inversa della deviazione standard per il backward.
- Aggiornamento delle sole righe di embedding corrispondenti agli ID presenti
  nella sequenza. I gradienti di ID ripetuti vengono accumulati.

Il Momentum utilizza buffer della stessa dimensione dei parametri. È quindi
un costo aggiuntivo in termini di memoria e di operazioni per aggiornamento.
La self-attention standard costruisce una matrice di punteggi per ogni coppia
di posizioni e ha costo quadratico rispetto alla lunghezza della sequenza.

## Profili di compilazione

Il `Makefile` include un profilo portabile (`make`) e profili per due target ARM.
Le compilazioni delle demo usano C++17, `-O3`, LTO e opzioni specifiche per la CPU.
I test numerici usano `-O2` e la doppia precisione.

Per Apple M1 si può compilare dalla root del repository ed eseguire la demo
avanzata.

```sh
make m1
./build/m1-float/optimized_demo
```

Il profilo M1 usa `-mcpu=apple-m1`.

Il Raspberry Pi 1 Model B+ usa un singolo core ARM1176JZF-S. Le ottimizzazioni
privilegiano quindi la memoria, le allocazioni e le operazioni evitabili.
Su Raspberry Pi OS a 32 bit si compila direttamente sul dispositivo.

```sh
make pi1 CXX=g++
./build/pi1-float/optimized_demo
```

Il profilo usa `-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard` e richiede il
compilatore e le librerie hard-float del sistema. [Manuale GCC](https://gcc.gnu.org/onlinedocs/gcc/ARM-Options.html)
· [Documentazione Raspberry Pi](https://www.raspberrypi.com/documentation/computers/processors.html)

Per esaminare la versione Optimized in doppia precisione si usa
`make PRECISION=double`. Basic usa `double` in entrambi i profili.

## Verifiche numeriche

```sh
make test
```

La suite Basic verifica l'encoding posizionale, l'accumulo dei gradienti degli
embedding e il backward della LayerNorm rispetto alle differenze finite.
La suite Optimized verifica anche i prodotti matriciali, i gradienti del
modello con una e due head, il riuso dei buffer senza nuove allocazioni e il
round-trip dei parametri serializzati in memoria.

Le differenze finite stimano un gradiente rispetto a un parametro `w` usando
due valutazioni della funzione obiettivo `L`.

```text
g ≈ (L(w + ε) - L(w - ε)) / (2ε)
```

Confrontando questo risultato con quello della backpropagation si possono
individuare errori nell'implementazione dei gradienti. Per LayerNorm, ad
esempio, è essenziale il fattore `1 / sqrt(varianza + epsilon)`.

Anche la precisione influenza la sequenza degli aggiornamenti. I confronti
numerici richiedono tolleranze adeguate e una scelta di `ε` compatibile con
la precisione dei calcoli. Per indagare le prestazioni, occorre invece fissare
architettura, precisione, carico di lavoro e opzioni di compilazione, ripetere
le misure e confrontare statistiche come il tempo mediano.
