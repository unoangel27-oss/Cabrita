# Fase 3 · Paridad con llama.cpp y GEMV cuantizado

Estado a fecha de este documento: **F3.1 cerrada en lo esencial y F3.2 a
medias**. Abajo quedan los números medidos, lo que falta y cómo repetir cada
medición.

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
8 hilos, sin GPU.

| medición | llama.cpp b12900 | Cabrita |
| --- | --- | --- |
| tokens del corpus | 1 074 | 1 074 (ids idénticos) |
| perplejidad, mismos 1 024 ids | 8,6378 | 9,6803 |
| top-1 a 175 tokens de contexto | — | 100 % (10/10) |
| solape top-5 | — | 4,8 / 5 |
| Δlogprob medio del argmax | — | 0,019 (p95 0,058) |

Lectura: el **top-1 y la forma de la distribución coinciden** con el maestro;
el residuo de perplejidad (+12 %) está en la cola de la distribución, que no
aparece en un top-5. La explicación más probable es la caché KV en f16 del
maestro (Cabrita acumula en f32) y el orden de acumulación, no un fallo de
arquitectura. Queda pendiente comprobarlo ejecutando `llama-perplexity` con
`-ctk f32 -ctv f32`: en esta máquina (13 GB) ese proceso necesita ~11,8 GB y no
puede convivir con otra carga, así que la prueba debe hacerse en solitario.

## 3. Qué se cambió en el motor (F3.2, GEMV)

- `rust/src/gemv.rs`: kernels **AVX2 + FMA + F16C** que decuantizan y multiplican
  en la misma pasada, sin buffer `f32` intermedio, para Q4_K, Q5_0, Q5_1, Q8_0,
  MXFP4, F16 y F32. Detección en tiempo de ejecución
  (`is_x86_feature_detected!`) con vuelta a la ruta escalar. Los tipos Q2_K,
  Q3_K y Q6_K siguen en escalar.
- `quant::matvec` envía a esos kernels cuando la CPU los soporta; `matmul` y la
  ruta Vulkan no cambian.
- MXFP4 decodifica el nibble con `permutevar8x32` y XOR del bit de signo en vez
  de `gather`: de 1,3 a 7,5 Gparam/s por hilo.
- Caché **LRU acotada de expertos** (`ExpertCache`) con presupuesto
  configurable por `--expert-cache-mb` o `CABRITA_EXPERT_CACHE_MB` (por
  defecto 3 072 MB). Sustituye al `MADV_DONTNEED` de capa completa: mantiene
  residentes los expertos más usados y solo suelta los desalojados. Con `0`
  vuelve al streaming capa a capa.
- Perfilado opcional con `CABRITA_PROFILE=1`: ms/token por expertos, atención,
  salida, normas y capas.

## 4. Números de rendimiento

Ryzen 7 5825U, 13 GB, 8 hilos, máquina ociosa, `--tokens 24 --ctx 512`
(prompt de 65 tokens):

| configuración | decode | prefill | RSS |
| --- | --- | --- | --- |
| antes (escalar, sin caché) | 1,15 tok/s | 64 s / 70 tok | 1,24 GB |
| AVX2, streaming (`--expert-cache-mb 0`) | 4,16 tok/s | 15,3 s | 1,16 GB |
| AVX2, caché 3 GB (por defecto) | 5,18 tok/s | 12,4 s | 4,21 GB |
| AVX2, caché 4 GB | **5,31 tok/s** | 11,9 s | **5,20 GB** |
| AVX2, caché 4 GB + 16 hilos | 4,01 tok/s | 16,6 s | 5,20 GB |

Los hilos importan: con 4 GB de caché, 6 hilos dan 5,00 tok/s, 8 hilos
5,31, 12 hilos 5,02 y 16 hilos (SMT) 4,01. Ocho hilos es el punto óptimo.

**Cuidado al medir**: cualquier proceso pesado en paralelo hunde las cifras.
Con la evaluación de perplejidad corriendo a la vez, el mismo comando daba
2,5–3,4 tok/s y la caché parecía neutra. La caché sí ayuda (4,16 → 5,31 tok/s)
cuando la página cache no compite con otra carga.

Microbanco (`cargo run --release --example gemv_bench`), 8 hilos:

| tipo | matriz | GB/s |
| --- | --- | --- |
| MXFP4 | 2 880 × 2 880 | 20,7 |
| MXFP4 | 28 800 × 2 880 | 22,5 |
| Q4_K | 4 096 × 2 880 | 8,4 |
| Q5_0 | 4 096 × 2 880 | 9,4 |
| Q8_0 | 201 088 × 2 880 | 24,7 |

**Meta de 6 tok/s: a un 12 % (5,31 medidos), con el RSS dentro del límite
(5,20 GB de 6 GB).** El token activo mueve ~2,29 GB (1,27 GB de expertos MXFP4,
0,40 GB de atención, 0,62 GB de proyección de salida); a 5,31 tok/s eso son
~12,2 GB/s efectivos. Para 6 tok/s hacen falta ~13,7 GB/s sostenidos y para
10–12 tok/s, entre 23 y 27 GB/s. Los dos caminos que quedan:

1. **Dot entero tipo `q8_K`**, como llama.cpp: cuantizar la activación una vez
   por matvec y multiplicar con `vpmaddubsw`/`vpmaddwd`. Debería reducir a la
   mitad o un tercio las operaciones de decodificación del kernel actual, que
   es lo que limita por debajo de ~15 GB/s.
2. **Prefill por lotes (F3.3)**: procesar el prompt capa a capa con GEMM en vez
   de token a token. Es independiente y ataca los 20 s de prefill.

La caché LRU cumple su parte y acelera: mantener residentes los expertos
reutilizados ahorra faltas de página y, sobre todo, el `MADV_DONTNEED` de capa
completa de cada token. Su presupuesto acota el RSS, que es lo que permite
quedarse dentro de los 6 GB.

## 5. Cómo repetir

```bash
# 1. tokenizador
./rust/target/release/cabrita tokenize out/gpt-oss-20b-p8_p.ukj \
    --text-file benchmarks/parity-corpus.txt --no-verify-payload

# 2. perplejidad comparable con el maestro (sin lanzar llama.cpp a la vez)
./tools/llama-b12900/llama-perplexity -m model/gpt-oss-20b-Q4_K_S.gguf \
    -f benchmarks/parity-corpus.txt -c 512 -t 8 -ngl 0
./rust/target/release/cabrita eval perplexity out/gpt-oss-20b-p8_p.ukj \
    --ids /tmp/corpus-llama-ids.json --ctx 512 --no-verify-payload

# 3. paridad por posición (arranca y para llama-server él solo)
benchmarks/parity/compare_parity.py --text benchmarks/parity-corpus.txt --probes 10

# 4. rendimiento
RAYON_NUM_THREADS=8 ./rust/target/release/cabrita bench \
    out/gpt-oss-20b-p8_p.ukj --tokens 16 --ctx 512
RAYON_NUM_THREADS=8 cargo run --release --manifest-path rust/Cargo.toml \
    --example gemv_bench -- MXFP4 2880 2880 20
```

Al medir, comprobar antes que no hay otro proceso pesado: llama.cpp ocupa
~11,8 GB y, sumado a una evaluación de Cabrita, agota los 13 GB de la máquina.
