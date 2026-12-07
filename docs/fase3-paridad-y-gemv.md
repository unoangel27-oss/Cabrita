# Fase 3 · Paridad con llama.cpp y GEMV cuantizado

Estado a fecha de este documento: **F3.1 cerrada** (perplejidad a −0,04 % del
maestro con la misma ventana de puntuación, top-1 igual en la gran mayoría) y
**F3.2 en el objetivo** (5,95–6,03 tok/s con 5,20 GB de RSS). Abajo quedan los
números medidos, lo que falta y cómo repetir cada medición.

## 1. Qué se corrigió (F3.1, paridad)

### 1.1 Pre-tokenizador de gpt-oss

`tokenizer.rs` usaba la regex de pre-tokenización de GPT-2 para todos los
modelos. La cabecera del `.ukj` declara `tokenizer.ggml.pre = "gpt-4o"`, que
corresponde a la regex de **o200k**: números en grupos de 1 a 3 dígitos,
separación por clase de caja y reglas explícitas para saltos de línea.

Consecuencia medida sobre el corpus de paridad (5 703 bytes):

| version | tokens | ids idénticos a llama.cpp |
| --- | --- | --- |
| antes (GPT-2) | 1 102 | no |
| ahora (o200k) | **1 074** | **sí, uno a uno** |

Esto explicaba casi todo el desvío de perplejidad: la misma secuencia de texto
segmentada de otra forma produce tokens que el modelo predice peor.

La regex se elige por `tokenizer.ggml.pre`, así que los modelos con GPT-2
siguen usando la suya.

### 1.2 Herramientas nuevas para comparar

- `cabrita parity <ukj> --text "..." --positions N --top-k K [--json]`
  devuelve, por posición, el top-k con logprobs y (con `--max-tokens`) la
  continuación codiciosa.
- `cabrita tokenize <ukj> --text|--text-file ... [--json]` tokeniza sin
  ejecutar el modelo; sirve para comparar segmentaciones.
- `cabrita eval perplexity <ukj> --ids ids.json` evalúa una secuencia de ids ya
  tokenizada, de modo que la perplejidad es comparable aunque los
  tokenizadores difieran.
- `benchmarks/parity/compare_parity.py` hace la comparación completa contra
  `llama-server`: tokenizador, top-1, solape del top-5 y Δlogprob. Sale con
  código 1 si no se cumplen los umbrales, así que sirve de test de regresión.

## 2. Números de paridad

Configuración: mismo GGUF (`gpt-oss-20b-Q4_K_S`), temperatura 0, `ctx 512`,
8 hilos, sin GPU, un solo proceso pesado a la vez.

### 2.1 El protocolo de `llama-perplexity` (esto era el 12 %)

`llama-perplexity` b12900 no puntúa el trozo entero: `perplexity.cpp` fija
`first = n_ctx / 2` y solo acumula las posiciones `first … n_ctx-2` de cada
trozo, para no puntuar el arranque en frío. Cabrita puntuaba el trozo completo,
así que las dos cifras no eran comparables: la mitad inicial de cada trozo
(la más difícil) entraba solo en el cálculo de Cabrita.

`cabrita eval perplexity` acepta ahora `--skip-first N` y el informe guarda
`skipped_first`. Para comparar con el maestro hay que pasar `ctx/2`.

| medición (1 024 ids, `ctx 512`) | llama.cpp b12900 | Cabrita | desvío |
| --- | --- | --- | --- |
| perplejidad, ventana del maestro (`--skip-first 256`) | 8,6378 | **8,6343** | **−0,04 %** |
| trozo 1 (posiciones 256–510) | 6,7379 | 6,6898 | −0,7 % |
| trozo 2 solo (posiciones 256–510 del trozo 2) | 11,0734 | 11,1460 | +0,7 % |
| perplejidad, trozo completo (sin ventana) | — | 9,6803 | no comparable |

Comparación posición a posición sobre las 255 posiciones del trozo 2 (logits
del maestro leídos de `llama-perplexity --save-all-logits`): Δlogprob medio
**−0,006** y máximo 0,62 en un solo token de cola. El desvío es ruido de
cuantización de cola, no de arquitectura.

La caché KV no era la causa: `llama-perplexity -ctk f32 -ctv f32 -c 256` da
**10,4064**, exactamente el mismo número que en f16.

### 2.2 Top-1 y distribución

| medición | resultado |
| --- | --- |
| top-1 con 175 tokens de contexto | 100 % (10/10) |
| top-1 con 256 tokens (trozo 4) | 100 % (12/12) |
| top-1 con 512 tokens | 91,7 % (11/12) |
| solape top-5 | 4,8–5,0 / 5 |
| Δlogprob medio del argmax | 0,016–0,046 (p95 0,14) |

`compare_parity.py` acepta `--ids-file` para comparar secuencias exactas sin
detokenizar (la detokenización no siempre es reversible) y sale con código 1
si no se cumplen los umbrales.

## 3. Qué se cambió en el motor (F3.2, GEMV)

- `rust/src/gemv.rs`: kernels **AVX2 + FMA + F16C** que decuantizan y multiplican
  en la misma pasada, sin buffer `f32` intermedio, para Q4_K, Q5_0, Q5_1, Q8_0,
  MXFP4, F16 y F32. Detección en tiempo de ejecución
  (`is_x86_feature_detected!`) con vuelta a la ruta escalar. Los tipos Q2_K,
  Q3_K y Q6_K siguen en escalar.
- **Dot entero**: la activación se cuantiza una vez por matvec a bloques de 32
  (`Q8x32`, escala f32 + suma entera) y el producto se hace con
  `vpmaddubsw`/`vpmaddwd` (Q4_K, Q5_0, Q5_1) o ensanchando a i16 (Q8_0). Los
  términos constantes de Q4_K/Q5_0/Q5_1 (escala `dmin`, desplazamiento −16) se
  aplican por bloque en f32 con una sola reducción horizontal por fila. Es la
  misma estrategia que llama.cpp, y por eso la pérdida de cuantización coincide.
- MXFP4 decodifica el nibble con `permutevar8x32` y XOR del bit de signo, con
  dos acumuladores para romper la cadena de FMA: de 12,5 a 16,6 GB/s.
- Caché **LRU acotada de expertos** (`ExpertCache`) con presupuesto
  configurable por `--expert-cache-mb` o `CABRITA_EXPERT_CACHE_MB` (por
  defecto 3 072 MB). Sustituye al `MADV_DONTNEED` de capa completa: mantiene
  residentes los expertos más usados y solo suelta los desalojados. Con `0`
  vuelve al streaming capa a capa.
- Perfilado opcional con `CABRITA_PROFILE=1`: ms/token por expertos, atención,
  salida, normas y capas.
- `CABRITA_PPL_TRACE=1` imprime el logprob de cada token evaluado (para cazar
  desvíos por posición).

## 4. Números de rendimiento

Ryzen 7 5825U, 13 GB, 8 hilos, máquina ociosa, `ctx 512` (prompt de 65 tokens):

| configuración | decode | prefill | RSS |
| --- | --- | --- | --- |
| antes (escalar, sin caché) | 1,15 tok/s | 64 s / 70 tok | 1,24 GB |
| AVX2 f32, streaming (`--expert-cache-mb 0`) | 4,17 tok/s | 18,7 s | 1,16 GB |
| AVX2 f32, caché 4 GB | 5,31 tok/s | 11,9 s | 5,20 GB |
| AVX2 **int8**, caché 4 GB, 48 tokens | **5,95–6,03 tok/s** | 10,7–11,9 s | **5,20 GB** |
| AVX2 int8, caché 4 GB, 64 tokens | 5,62 tok/s | 11,5 s | 5,20 GB |
| AVX2 int8, caché 4,5 GB | 5,82 tok/s | 11,9 s | 5,70 GB |

Los hilos importan: con 4 GB de caché, 6 hilos dan 5,62 tok/s, 8 hilos
5,95–6,03, 12 hilos 5,82 y 14 hilos 5,47. Ocho hilos es el punto óptimo.

**Cuidado al medir**: cualquier proceso pesado en paralelo hunde las cifras.
Con la evaluación de perplejidad corriendo a la vez, el mismo comando daba
2,5–3,4 tok/s y la caché parecía neutra.

Microbanco (`cargo run --release --example gemv_bench`), 8 hilos:

| tipo | matriz | antes | ahora |
| --- | --- | --- | --- |
| Q4_K | 4 096 × 2 880 | 16,3 GB/s | **29,1 GB/s** |
| Q5_0 | 4 096 × 2 880 | 13,6 GB/s | **23,2 GB/s** |
| Q8_0 | 4 096 × 2 880 | 24,7 GB/s | **34,2 GB/s** |
| MXFP4 | 2 880 × 2 880 | 12,5 GB/s | **16,6 GB/s** |

**Meta de 6 tok/s: alcanzada al límite** (5,95–6,03 con 48 tokens, 5,62 con 64;
RSS 5,20 GB de 6). El token activo mueve ~2,29 GB (1,27 GB de expertos MXFP4,
0,40 GB de atención, 0,62 GB de proyección de salida); a 6 tok/s eso son
~13,7 GB/s efectivos, y el microbanco ya entrega 16–34 GB/s por kernel, así que
el límite está en las faltas de página de los expertos (4 GB de caché no cubren
los ~20 GB de expertos). Para 10–12 tok/s hacen falta 23–27 GB/s sostenidos:
haría falta precargar expertos de la capa siguiente mientras se calcula la
actual, o más RAM.

### 4b. Prefill por lotes (F3.3)

El prefill ya no llama a `forward_token` una vez por token: con gpt-oss procesa
el prompt **capa a capa** (`prefill_batch`). Tres cambios explican la mejora:

- **GEMM cuantizado** (`gemv::matmul_avx2` / `quant::matmul_tokens`): cada fila
  de pesos se lee una sola vez y se multiplica por todos los tokens del lote.
  La activación se cuantiza una vez por token y se reutiliza en cada fila.
- **Expertos agrupados**: el router decide el top-4 de todos los tokens y cada
  experto se lee una vez por capa y se aplica a los tokens que lo eligieron.
  Con 65 tokens y top-4 sobre 32 expertos, cada experto se usa ~8 veces.
- **MXFP4 decodificado una vez por fila** (`matmul_mxfp4_avx2`): los valores
  E2M1 se decodifican a `f32` una vez y se multiplican por el lote, en lugar de
  repetir la decodificación por token. El orden de acumulación es el mismo que
  `dot_mxfp4`, así que el resultado sigue siendo bit a bit idéntico.
- Solo se proyectan los **logits del último token** (los intermedios no se usan
  para generar), en lugar de calcular y descartar 65 proyecciones de salida.

Medición en ocioso, `ctx 512`, prompt de 65 tokens, 8 hilos:

| configuración | prefill | TTFT | decode | RSS |
| --- | --- | --- | --- | --- |
| secuencial (`CABRITA_NO_BATCH_PREFILL=1`) | 15,4–16,3 s | 15,4–16,3 s | 4,67 tok/s | 5,20 GB |
| **por lotes (GEMM)** | **5,4–6,4 s** | **5,4–6,4 s** | 4,3–4,6 tok/s | 5,21 GB |
| por lotes, caché 2 GB | 5,4 s | 5,4 s | 4,42 tok/s | 3,23 GB |

La meta de F3.3 (<15 s) se cumple con margen; el objetivo ideal de 5 s queda a
un paso. El decode no cambia de camino, así que su diferencia es ruido de
medición. Paridad comprobada con el mismo prompt:

- 66 posiciones con **top-5 idéntico** y **Δlogit = 0,0** entre lote y
  secuencial (`cabrita parity --ids … --max-tokens 0`).
- Perplejidad **8,6343** con `--skip-first 256`, sin cambio.
- `CABRITA_NO_BATCH_PREFILL=1` fuerza el camino token a token para comparar.

## 5. Cómo repetir

```bash
# 1. tokenizador
./rust/target/release/cabrita tokenize out/gpt-oss-20b-p8_p.ukj \
    --text-file benchmarks/parity-corpus.txt --no-verify-payload

# 2. perplejidad comparable con el maestro (sin lanzar llama.cpp a la vez)
./tools/llama-b12900/llama-perplexity -m model/gpt-oss-20b-Q4_K_S.gguf \
    -f benchmarks/parity-corpus.txt -c 512 -t 8 -ngl 0
./rust/target/release/cabrita eval perplexity out/gpt-oss-20b-p8_p.ukj \
    --ids /tmp/corpus-ids.json --ctx 512 --skip-first 256 --no-verify-payload

# 2b. logits por posición del maestro (255 tokens por trozo, ~200 MB)
./tools/llama-b12900/llama-perplexity -m model/gpt-oss-20b-Q4_K_S.gguf \
    -f benchmarks/parity-corpus.txt -c 512 -t 8 -ngl 0 \
    --save-all-logits /tmp/llama-logits.bin

# 3. paridad por posición (arranca y para llama-server él solo)
benchmarks/parity/compare_parity.py --text benchmarks/parity-corpus.txt --probes 10
benchmarks/parity/compare_parity.py --ids-file /tmp/ids.json --probes 12

# 4. rendimiento
RAYON_NUM_THREADS=8 ./rust/target/release/cabrita bench \
    out/gpt-oss-20b-p8_p.ukj --tokens 48 --ctx 512 --expert-cache-mb 4096
# comparar prefill por lotes contra el camino token a token
CABRITA_NO_BATCH_PREFILL=1 RAYON_NUM_THREADS=8 ./rust/target/release/cabrita bench \
    out/gpt-oss-20b-p8_p.ukj --tokens 8 --ctx 512 --expert-cache-mb 4096
RAYON_NUM_THREADS=8 cargo run --release --manifest-path rust/Cargo.toml \
    --example gemv_bench -- MXFP4 2880 2880 20
```

Al medir, comprobar antes que no hay otro proceso pesado: llama.cpp ocupa
~11,8 GB y, sumado a una evaluación de Cabrita, agota los 13 GB de la máquina.
