# Fase 4.1 — contabilidad de bytes y presupuesto de RAM

Cierra el primer punto de la Fase 4: saber **dónde van los 2,29 GB por token**,
medir `Cached` además del RSS y poder rechazar en carga una configuración que no
quepa. Medido en el Ryzen 7 5825U (13 GB), máquina ociosa, `RAYON_NUM_THREADS=8`,
`gpt-oss-20b-p8_p.ukj` (11,61 GB), ctx 512 y un prompt de 122 tokens reales
(plantilla harmony incluida).

## Qué se añadió

| Pieza | Qué hace |
|---|---|
| `cabrita budget <ukj>` | Informe de bytes por grupo, por token, tensor a tensor (`--tensors`) y plan de RAM (`--ram-budget`). `--json` para scripts. |
| `cabrita bench --ram-budget MB` / `cabrita chat --ram-budget MB` | Techo duro comprobado **antes** de generar. Si el residente no cabe, sale con código 3 y dice cuánto falta. |
| `cabrita bench --drop-page-cache` | Expulsa el `.ukj` de la page cache con `posix_fadvise(DONTNEED)` + `MADV_DONTNEED`, sin privilegios, para medir en frío. |
| Salida de `bench` | Añade `[memoria] pico RSS=… · Cached=… · bytes/token=… · decode … GB/s · prefill … GB/s`. |
| `CABRITA_DEBUG_CACHE=1` | Traza `Cached`/`MemAvailable` antes y después del vaciado (comprobación de que el frío es real). |

Verificado que el vaciado funciona: `Cached` pasa de **10,34 GB a 0,88 GB** antes
del primer turno; al terminar la pasada el archivo vuelve a estar cacheado.

## Dónde van los 2,29 GB

`cabrita budget out/gpt-oss-20b-p8_p.ukj --ctx 512`:

| Grupo | En disco | Por token | Qué incluye |
|---|---:|---:|---|
| Expertos | 10,18 GB | **1,27 GB** | top-4 de 32 expertos × 24 capas × 3 matrices de 141 MB |
| Atención | 404,0 MB | 404,0 MB | q/k/v/o, sinks y normas de las 24 capas |
| Salida | 615,3 MB | 615,3 MB | `output.weight` en Q8_0 |
| Compartido | 407,3 MB | 9,1 MB | una fila del embedding (1,9 KB) + routers f32 (≈8,8 MB) |
| **Pesos/token** | — | **2,30 GB** | suma de lo anterior |
| KV (ctx 512) | — | 48,0 MB | se leen en el peor caso de atención |
| Activaciones | — | 63 MB | buffers f32 de decode + lote de prefill |
| **Total/token** | — | **2,42 GB** | pesos + KV + activaciones |

El desglose tensor a tensor confirma el reparto: 72 tensores de expertos de
141,0 MB, `output.weight` 615,3 MB, `token_embd.weight` 398,2 MB y 24 routers
`ffn_gate_inp` en f32.

## Qué significa “cabe”

El presupuesto distingue dos cosas, porque el RSS solo no cuenta la verdad:

1. **Residente no expulsable** = base (64 MB) + caché de expertos + KV +
   activaciones. Si supera el techo, la carga se **rechaza**.
2. **Page cache del archivo** = lo que queda del techo. Si el `.ukj` no cabe
   entero ahí, el resto se lee de disco en cada pasada y se avisa.

Ejemplos reales con `--ram-budget 2048`:

```
caché 4096 MB → error: no cabe en --ram-budget 2048 MB: faltan 2223 MB
                (residente 4271 MB = expertos 4096 + KV 48 + activaciones 63 + base 64)   [exit 3]

caché 0 MB    → aviso: el archivo no cabe entero en --ram-budget:
                1.97 GB en page cache, 9.64 GB desde disco por pasada                  [continúa]
```

Es la semántica honesta: 4 GB de caché no caben en 2 GB, pero streaming sí cabe
(aunque pague disco). No se rechaza un modelo por ser más grande que el techo,
porque el `mmap` es expulsable; se rechaza por pedir memoria no expulsable de más.

## Medición en frío (el número que decide la Fase 5)

Mismo prompt (122 tokens), 48 tokens generados, ctx 512:

| Configuración | Estado | Prefill | Decode | Pico RSS | GB/s decode |
|---|---|---:|---:|---:|---:|
| caché 4096 MB | caliente | 10,9 s | 4,38 tok/s | 5,59 GB | 10,1 |
| caché 4096 MB | **frío** | 12,8 s | **3,94 tok/s** | 5,59 GB | 9,1 |
| caché 0 (streaming) | caliente | 12,2 s | 3,11 tok/s | 1,34 GB | 7,2 |
| caché 0 (streaming) | **frío** | 13,1 s | **3,46 tok/s** | 1,34 GB | 8,0 |

El frío cuesta poco (7–18 %) porque el archivo vuelve a la page cache tras la
primera pasada: en régimen estable lo que manda no es el disco, son los **bytes
por token**. Tras cada ejecución `Cached` queda en ~10 GB, así que el “1,2 GB de
RSS” del streaming ocupa ~11 GB reales de RAM; por eso el informe lo muestra
siempre al lado del RSS.

## Bisect de decode: F3.2 vs F3.3 vs F4.1

F3.2 midió 5,95–6,03 tok/s y F3.3/F4.1 midieron 4,3–4,6; la caída parecía
demasiado grande para ser ruido. El bisect se hizo con binarios de cada commit
(worktrees en `/tmp/opencode/wt`), la misma máquina ociosa, el mismo `.ukj`
`p8_p`, el mismo prompt (67 tokens), 48 generados, ctx 512, caché de expertos
4096 MB y 8 hilos:

| Commit | Fase | Prefill | Decode | Pico RSS |
|---|---|---:|---:|---:|
| `afa5bb1` | F3.2 | 16,59 s | 5,63 / 5,58 tok/s | 5,20 GB |
| `dd200fe` | F3.3 | 4,47 s | 5,86 tok/s | 5,23 GB |
| `3864f97` | F4.1 | 4,43–4,45 s | 5,90–5,91 tok/s | 5,23 GB |

No hay regresión: el prefill por lotes de F3.3 no tocó el decode (que sigue siendo
el mismo camino token a token) y las tres mediciones caen dentro del 6 % de
F3.2. Los 4,3–4,6 tok/s de F3.3/F4.1 se tomaron con otra carga en la máquina
(bench de llama.cpp/PPL en paralelo), no con una diferencia de código. Conclusión:
no hay nada que arreglar antes de construir encima; el techo de decode lo fija el
ancho de banda y los bytes por token, no un cambio de F3.3.

## Conclusión para la Fase 5

A 2,30 GB/token, 8 tok/s exigen ~18,4 GB/s sostenidos y, sobre todo, un conjunto
de trabajo que no cabe en 2 GB totales: con 11,6 GB de archivo, la page cache se
come el presupuesto entero. Ningún kernel arregla eso. La vía aprobada sigue
siendo **F5.1**: que el `.ukj` declare la arquitectura y sus bytes activos por
token, y que `inspect`/la carga rechacen un contenedor que no cumpla el
presupuesto declarado.

## Reproducir

```bash
cargo build --release --manifest-path rust/Cargo.toml

./rust/target/release/cabrita budget out/gpt-oss-20b-p8_p.ukj \
    --ctx 512 --expert-cache-mb 4096 --tensors
./rust/target/release/cabrita budget out/gpt-oss-20b-p8_p.ukj \
    --ctx 512 --expert-cache-mb 4096 --ram-budget 2048

# frío real
CABRITA_DEBUG_CACHE=1 RAYON_NUM_THREADS=8 ./rust/target/release/cabrita bench \
    out/gpt-oss-20b-p8_p.ukj --tokens 48 --ctx 512 --expert-cache-mb 4096 \
    --drop-page-cache --prompt "…"

# rechazo en carga (exit 3)
RAYON_NUM_THREADS=8 ./rust/target/release/cabrita bench out/gpt-oss-20b-p8_p.ukj \
    --tokens 1 --ctx 512 --expert-cache-mb 4096 --ram-budget 2048 --prompt "hi"
```

Tests: 55 de librería + 4 del CLI + 23 de integración, `cargo fmt --check` limpio.
