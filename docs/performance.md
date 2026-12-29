# Prestazioni e correttezza numerica

Il [modello Transformer](../include/transformer.hpp) è condiviso dai due
backend numerici. La scelta in fase di compilazione consente di confrontare
le implementazioni mantenendo uguali architettura, precisione, input,
inizializzazione dei parametri e algoritmo di aggiornamento.

## Rappresentazione delle matrici

Il backend [Basic](../include/backends/basic.hpp) rappresenta una matrice come
un vettore di vettori. Il prodotto calcola ciascun elemento del risultato con
un triplo ciclo esplicito; le trasposte sono matrici temporanee costruite
seguendo la formula matematica.

Nel backend [Optimized](../include/backends/optimized.hpp), i valori sono
contigui in memoria e ordinati per riga (*row-major* layout). Questa
organizzazione facilita gli accessi sequenziali e la vettorizzazione dei cicli
interni dei prodotti matriciali. I prodotti con trasposte sono calcolati
direttamente, riutilizzando i buffer di destinazione.

Entrambi realizzano le stesse operazioni e accettano la stessa interfaccia
`Matrix`, selezionata da [`matrix.hpp`](../include/matrix.hpp). Il modello
condivide le seguenti tecniche:

- Precisione `float` (32 bit) o `double` (64 bit), configurabile durante la build.
- Cache delle attivazioni di forward e backward.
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

Il `Makefile` include un profilo portabile (`PROFILE=portable`) e due profili
ARM. Le compilazioni delle demo usano C++17, `-O3`, LTO e opzioni specifiche per
la CPU. I test numerici usano `-O2` e la doppia precisione.

Per Apple M1 si può compilare dalla root del repository ed eseguire una demo
con il backend scelto.

```sh
make BACKEND=optimized PROFILE=m1
./build/optimized-m1-float/transformer_demo
```

Il profilo M1 usa `-mcpu=apple-m1`.

Il Raspberry Pi 1 Model B+ usa un singolo core ARM1176JZF-S. Le ottimizzazioni
privilegiano quindi la memoria, le allocazioni e le operazioni evitabili.
Su Raspberry Pi OS a 32 bit si compila direttamente sul dispositivo.

```sh
make BACKEND=optimized PROFILE=pi1 CXX=g++
./build/optimized-pi1-float/transformer_demo
```

Il profilo usa `-mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard` e richiede il
compilatore e le librerie hard-float del sistema. [Manuale GCC](https://gcc.gnu.org/onlinedocs/gcc/ARM-Options.html)
· [Documentazione Raspberry Pi](https://www.raspberrypi.com/documentation/computers/processors.html)

La precisione è indipendente dal backend e si abilita con `PRECISION=double`.

## Verifiche numeriche

```sh
make test-all
```

La stessa suite verifica prodotti matriciali, encoding posizionale,
accumulo dei gradienti degli embedding, backward della LayerNorm rispetto alle
differenze finite, gradienti di tutto il modello con una e due head e
round-trip dei parametri serializzati in memoria. Misura anche le allocazioni
successive al warm-up: il backend Basic costruisce matrici temporanee, mentre
il backend Optimized deve riutilizzare i buffer esistenti.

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
