# F5.1–F5.2 — manifiesto de arquitectura y densidad por subárbol

Cierra el primer punto de la Fase 5: el `.ukj` declara su arquitectura capa a
capa y el presupuesto de bytes activos por token que necesita. El runtime lo
recalcula y rechaza el contenedor si no lo cumple. Es la base para que la Fase 5
pueda alojar arquitecturas diseñadas para 2 GB sin depender de ningún programa
externo.

## Qué se añadió

| Pieza | Qué hace |
|---|---|
| `architecture` en la cabecera | Objeto opcional (JSON) con `kind`, `hidden`, `layers`, `heads`, `kv_heads`, `head_dim`, `vocab`, `context`, `active_bytes_per_token`, `quant_by_role` y un `layer[]` por bloque. |
| Conversor | `build_architecture_manifest` lo genera desde los metadatos GGUF y los tipos reales de cada tensor. Si faltan metadatos mínimos no lo escribe (contenedor antiguo). |
| `arch.rs` | Recalcula los bytes activos desde los campos estructurales (bloques GGML, top-k, expertos compartidos, router, normas, salida, fila de embedding) y valida. |
| Carga (`OlmoeModel::open`) | Un manifiesto incoherente se rechaza **antes de ejecutar** con el desglose completo. `inspect`/`verify` sí abren el archivo y señalan el fallo. |
| `--ram-budget` | Si el techo es menor que los bytes activos declarados, la carga se rechaza con el desglose (exit 3). |
| `inspect` | Imprime una línea de arquitectura y el presupuesto; con `--json`, `architecture` completo y `checks.architecture`. |
| `cabrita budget` | Añade la línea `manifiesto: … declara … calcula … coherente`. |

## Qué declara el manifiesto

Por capa: ancho, tipo de atención (`full`/`sliding` + ventana), routing
(`experts`, `top_k`, `shared_experts`), anchos de FFN (`intermediate`,
`expert_intermediate`), `post_attention_norm` y cuantización por rol
(`attn_q/k/v/o`, `expert_gate/up/down`, `shared_*`, `router`). Fuera de las capas,
`quant_by_role` declara `output` y `embedding`.

Los bytes activos se calculan con el tamaño de bloque real de cada tipo GGML:
Q8_0 = 34/32 B, Q5_0 = 22/32, Q5_1 = 24/32, Q4_K = 144/256, MXFP4 = 17/32, F32 = 4.
Para gpt-oss-20b Q4_K_S el manifiesto da **2.296.974.780 B/token** (2,297 GB):
atención 402,9 MB · expertos 1.269,0 MB · salida 615,3 MB · router 8,8 MB ·
normas 0,8 MB · embedding 2 KB. La contabilidad de F4.1 daba 2,301 GB porque
también sumaba biases y normas de cada capa; la diferencia es 0,17 %, dentro de
la tolerancia del 1 %.

## Reglas de carga

1. **Manifiesto coherente** (declarado ≈ calculado, tolerancia 1 %): carga normal.
2. **Manifiesto incoherente** (declara menos de lo que calcula): `error:
   manifiesto incoherente: declara … y calcular … (… GB); desglose: atención …
   · expertos …`. Exit 2. `inspect` lo abre y muestra `consistent: false` y
   `checks.architecture: false`; `verify` termina en fallo.
3. **Techo `--ram-budget` menor que los bytes activos**: `error: el manifiesto
   declara 2,30 GB de pesos activos por token y el techo es 0,50 GB: no puede
   cumplirlo (atención … · expertos … · salida … · resto … GB)`. Exit 3.
4. **Sin manifiesto** (`.ukj` convertidos antes de F5.1): carga normal con
   `arquitectura: sin manifiesto (presupuesto desconocido)`.

Consecuencia honesta: un gpt-oss recién convertido **ya no se puede ejecutar con
`--ram-budget 2048`**, porque declara 2,30 GB/token y no puede cumplir 2 GB. Los
`.ukj` antiguos sin manifiesto conservan el modo streaming que midió F4.1
(3,7 tok/s a 2 GB), pero ese modo no cumple el objetivo de la Fase 5; la vía es
una arquitectura que sí quepa (F5.2–F5.6).

## Ejemplo de salida

`cabrita inspect tiny-manifest.ukj` (fixture con el manifiesto de gpt-oss):

```
UKJ v1 · tiny-p3_p · ? · 3 tensores · 0 parámetros
arquitectura: moe · 2880 dim · 24 capas · GQA 64/8x64 · activos 2.14 GB por token · declarado 2.14 GB
payload 256 B · sha256 ?
rutas: 2 · operadores:  · densidad: ? · subparámetros: 8
checks: cabecera OK · trailer OK · payload omitido · arquitectura OK
```

`--json` añade `computed_bytes_per_token`, `declared_bytes_per_token`,
`consistent` y el `breakdown` por rol. El cálculo del conversor (Python) y el del
runtime (Rust) coinciden **exactamente** en ese fixture:
2.296.974.780 B en ambos lados.

## Compatibilidad y límites

- El campo es opcional: cabeceras antiguas deserializan sin él y no cambian.
- El manifiesto es **descriptivo por ahora**: el runtime sigue usando su código
  de atención/MoE. F5.2 ya lo usa para declarar y validar la densidad por
  subárbol (ver más abajo); F5.3 (`.subs` como mapa de ejecución) lo usará para
  precargar de verdad.
- gpt-oss alterna ventana deslizante en las capas pares; el conversor lo declara
  así. Otras arquitecturas con ventana deslizante y patrón distinto se declaran
  `full` hasta que su patrón esté en el manifiesto.
- `shared_experts` se detecta por los tensores `ffn_*_shexp` (o el FFN denso
  `ffn_*` cuando no hay expertos enrutados). Un modelo con expertos compartidos
  de otro nombre quedaría como `dense` en ese campo.
- Si el GGUF no declara `block_count`, `embedding_length` y `head_count`, el
  conversor omite el manifiesto en vez de inventarlo.

## Reproducir

```bash
# conversión real con manifiesto (incluye arquitectura en la cabecera)
./bin/ukj-convert convert model/gpt-oss-20b-Q4_K_S.gguf -p p8_p \
    -o out/gpt-oss-20b-p8_p-manifest.ukj
./rust/target/release/cabrita inspect out/gpt-oss-20b-p8_p-manifest.ukj --json

# rechazo por techo
RAYON_NUM_THREADS=8 ./rust/target/release/cabrita bench \
    out/gpt-oss-20b-p8_p-manifest.ukj --tokens 1 --ctx 512 \
    --expert-cache-mb 0 --ram-budget 2048 --prompt hi

# tests
cargo test --release --manifest-path rust/Cargo.toml
python3 -m unittest discover -s converter/tests -t .
```

Tests: 59 de librería (4 nuevos de `arch`) + 4 CLI + 25 de integración (2 nuevos:
manifiesto válido/techo y manifiesto incoherente), y 36 Python (3 nuevos).

---

# F5.2 — densidad p_p fina por subárbol

F5.1 declaró la arquitectura; F5.2 usa esa declaración para elegir la densidad
`p_p` **por subárbol** (conjunto de roles arquitectónicos), no solo por tensor o
por ruta. La densidad decide cuántos subparámetros se indexan y se validan; no
toca la precisión ni el payload.

## Qué se añadió

| Pieza | Qué hace |
|---|---|
| `densities.subtrees` | Lista opcional de subárboles: `id`, `code` (`pX_p`), `roles` (selectores), `tensors`, `subs` e `index_bytes`. |
| `architecture.density_by_role` | Mapa rol → densidad. El manifiesto F5.1 y los subárboles deben coincidir. |
| Roles | `expert`, `attention`, `router`, `shared`, `embedding`, `output`, `norm`, `other`. Los selectores `experts` y `dense` agrupan roles; un selector exacto gana sobre el grupo. |
| Conversor | `--density-map "experts=p8_p,dense=p1_p"` reparte la densidad por rol y escribe los subárboles con los recuentos reales. Sin la opción, el payload es idéntico al de antes (ni `subtrees` ni `density_by_role`); la cabecera solo cambia el campo `created_at`. |
| `validate_header` | En Rust y en Python: rechaza subárboles duplicados, selectores desconocidos, densidades incoherentes con los `subs` reales, recuentos que no cuadran y manifiestos que contradicen al subárbol. |
| `cabrita loadbench` | Mide, sobre archivos reales, la latencia de apertura, la carga completa (modelo + tokenizer) y el coste del índice por densidad. `--json` para el benchmark. |

## Semántica

- Un tensor pertenece a **un** rol, calculado por su nombre (`*_exps.weight` →
  `expert`, `ffn_gate_inp.weight` → `router`, `*_shexp.weight` → `shared`,
  `attn_*` → `attention`, `token_embd.weight` → `embedding`, `output.weight` →
  `output`, `*_norm.weight` → `norm`, resto → `other`). El sufijo `.cN` de los
  *continue parameters* se ignora al clasificar.
- `--density-map "attention=p2_p,dense=p1_p"` significa: atención a `p2_p` y el
  resto de roles densos a `p1_p`. No es un error que `dense` cubra `attention`;
  la regla de precedencia es explícita y está probada en ambos lados.
- Si un selector acaba produciendo densidades mixtas dentro de sus tensores
  (p. ej. `--continue-irregular` con un tensor irregular), el conversor falla
  con `density-map: el subárbol '…' produce densidades mixtas (…); declara el
  mapa por rol` en vez de escribir un subárbol mentiroso.
- Un rol sin tensores en el modelo puede declararse en `density_by_role` sin
  subárbol; un rol con tensores y densidad declarada exige subárbol coherente.
- Los `.ukj` anteriores no traen `subtrees`: deserializan con la lista vacía y
  conservan su comportamiento.

## Validación (misma regla en Rust y Python)

1. `id` no vacío y único; `roles` no vacío; cada selector conocido.
2. Dos subárboles no pueden cubrir el mismo rol con la misma especificidad.
3. Cada tensor de un rol cubierto declara exactamente el `code` del subárbol;
   si no, `tensor '<nombre>' del subárbol '<id>': densidad <real> no coincide
   con la declarada <code> (<n> subparámetros)`.
4. Todo subárbol declarado cubre al menos un tensor: `tensors=0` o el campo
   ausente se rechazan con `subárbol '<id>': no cubre ningún tensor`.
5. `tensors` y `subs` declarados (si no son 0) deben coincidir con los reales.
6. `index_bytes` debe coincidir con el tamaño medido de las entradas de tensor
   en la cabecera escrita; si no,
   `subárbol '<id>': declara <X> bytes de índice y mide <Y>`.
7. `architecture.density_by_role` debe coincidir con el subárbol que cubre cada
   rol; si el rol tiene tensores y ningún subárbol lo cubre, se rechaza.

## Medición (real, no estimada)

Fuente: `benchmarks/results/density_subtrees.json`, generado con
`cabrita loadbench --json` sobre los `.ukj` de `out/` (payload ya existente, sin
reconvertir) y `out/tiny-olmoe-subtrees.ukj`. Equipo: AMD Ryzen 7 5825U, 16
hilos, 13 GB de RAM. 1 GB = 1e9 bytes (decimal).

| Archivo | Densidad | Tensores | Subs | Índice (B) | Cabecera | `load` mediana | Carga completa |
|---|---|---:|---:|---:|---:|---:|---:|
| `olmoe-q2_k-p1_p.ukj` | p1_p | 195 | 195 | 62.723 | 1,24 MB | 9,43 ms | 53,03 ms |
| `olmoe-q2_k-p3_p.ukj` | p3_p | 195 | 585 | 93.961 | 1,27 MB | 9,31 ms | 49,48 ms |
| `olmoe-q2_k-p5_p.ukj` | p5_p | 195 | 975 | 125.177 | 1,30 MB | 8,77 ms | 48,19 ms |
| `olmoe-q2_k-p8_p.ukj` | p8_p | 195 | 1.560 | 171.476 | 1,35 MB | 7,64 ms | 44,28 ms |
| `gpt-oss-20b-p8_p.ukj` | p8_p | 459 | 3.672 | 395.188 | 9,76 MB | 50,34 ms | 383,79 ms |
| `gpt-oss-20b-p12_p.ukj` | p12_p | 459 | 5.508 | 536.267 | 9,90 MB | 55,82 ms | 380,68 ms |

Payload idéntico en todos los casos del mismo modelo: 2.560.980.992 B (OLMoE) y
11.605.483.776 B (gpt-oss). La densidad solo cambia la cabecera.

Subárboles declarados en `out/tiny-olmoe-subtrees.ukj` (`--density-map
"experts=p8_p,dense=p1_p"`, payload idéntico a `p1_p`):

| Subárbol | Densidad | Tensores | Subs | Índice (B) |
|---|---|---:|---:|---:|
| `experts` | p8_p | 3 | 24 | 2.350 |
| `dense` | p1_p | 12 | 12 | 3.543 |

Lectura honesta:

- El índice crece con los subparámetros: OLMoE p1→p8 pasa de 62.723 a 171.476 B
  (+173 %) y la cabecera de 1,24 a 1,35 MB (+8,8 %). gpt-oss p8→p12 pasa de
  395.188 a 536.267 B (+35,7 %).
- La latencia de apertura **no** empeora de forma medible a estos tamaños: las
  diferencias (7,6–9,4 ms en OLMoE; 50–56 ms en gpt-oss) caben en el ruido de la
  medición. Lo que manda es el tamaño/cache de la cabecera, no el número de
  subparámetros por sí solo.
- El subárbol de expertos a `p8_p` ocupa **menos** índice que el denso a `p1_p`
  en el tiny (2.350 B vs 3.543 B) porque tiene menos tensores: la densidad alta
  se paga donde hay pocos tensores grandes (expertos) y se ahorra donde hay
  muchos tensores pequeños (densos). Esa es la guía arquitectónica que F5.2
  permite declarar y F5.3 usará para precargar.
- La precisión no cambia: mismo payload byte a byte con y sin `--density-map`
  (`payload.sha256` idéntico, comprobado en tests y en la conversión del tiny).
  La cabecera completa sí cambia en `created_at` (67 bytes), como en cualquier
  conversión. Sigue sin top-2, sin Q2/IQ2, sin salida Q4 y con KV sin cuantizar.

## Reproducir

```bash
# densidad por subárbol en un modelo real (payload idéntico a p1_p)
./bin/ukj-convert convert out/tiny-olmoe.gguf -o out/tiny-olmoe-subtrees.ukj \
    --density-map "experts=p8_p,dense=p1_p" --no-subs --force

# reesplit uniforme y sharding retiran subtrees/density_by_role: sus recuentos
# e índice describían el archivo completo, no la densidad nueva ni una parte
python3 converter/tools/resplit_density.py out/tiny-olmoe-subtrees.ukj \
    --density p3_p --out out/tiny-olmoe-p3_p.ukj

# validación y benchmark
./rust/target/release/cabrita verify out/tiny-olmoe-subtrees.ukj
./rust/target/release/cabrita loadbench out/olmoe-q2_k-p*.ukj \
    out/tiny-olmoe-subtrees.ukj --repeat 7 --json

# tests
cargo test --quiet --manifest-path rust/Cargo.toml
python3 -m unittest discover -s converter/tests -t .
```

Tests: 69 de librería + 4 CLI + 28 de integración (101 en Rust) y 45 en Python.
Los nuevos cubren clasificación de roles, precedencia de selectores, payload
idéntico, rechazo de subárboles incoherentes o sin cobertura, índice medido,
`loadbench`, y que reesplit/sharding retiran las declaraciones de subárbol.
