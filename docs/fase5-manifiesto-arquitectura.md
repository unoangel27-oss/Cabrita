# F5.1 — manifiesto de arquitectura en la cabecera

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
   declara 2,14 GB de pesos activos por token y el techo es 0,50 GB: no puede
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
  de atención/MoE. F5.2 (densidad por rol) y F5.3 (`.subs` como mapa de
  ejecución) lo usarán para precargar y validar de verdad.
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
