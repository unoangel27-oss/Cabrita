# F5.4 — Tics como control de arquitectura y presupuesto

Cierra el cuarto punto de la Fase 5 / ISS-40: los tics dejan de ser solo un
operador de parada/continuación y pasan a **controlar la arquitectura en
ejecución** —limitar expertos activos, congelar un subárbol de subparámetros y
apagar o encender grupos contiguos de capas— bajo un presupuesto de RAM. Todo
es estado de ejecución reversible: **los pesos almacenados no se modifican**
ni el `.ukj` se reescribe.

## Términos nuevos

| Término | Qué es | Valores / unidades |
|---|---|---|
| **Tic de arquitectura** (`TicControl`) | Orden que cambia cómo se ejecuta el modelo, no sus pesos. | `cap-experts`, `freeze-subtree`, `layer-group` |
| **Cap de expertos** (`cap-experts`) | Limita el top-k efectivo por capa a `min(top_k, cap)`; se ejecutan y leen menos expertos enrutados por token. | entero `1..=expert_count` |
| **Subárbol congelado** (`freeze-subtree`) | Subárbol de subparámetros que se fija como residente (`MADV_WILLNEED`) y se excluye de offload/evicción. Se identifica por un id de `densities.subtrees` (F5.2) o por un selector de rol/afinidad (`experts`, `dense`, `attention`, `router`, `shared`, `embedding`, `output`, `norm`, `other`). | nombre/s |
| **Grupo de capas** (`layer-group`) | Partición contigua de las `L` capas en `G` grupos (`0..G-1`); un grupo apagado salta sus capas y suelta sus páginas (`MADV_DONTNEED`). | `groups` (`1..=L`), `group` (`0..G-1`), `on` |
| **Estado de tics** (`TicState`) | Estado de ejecución vigente: `cap_experts`, `frozen[]`, `layer_groups{groups, off[]}`. `Default` = modelo completo. | JSON |
| **Plan de presupuesto de tics** (`TicBudget`) | Contabilidad del estado con tics con las mismas unidades decimales de F4.1 (`MB = 1 000 000 B`, `1 GB = 1000 MB`). | bytes / MB |
| **Reversión** (`revert_tic`, `revert_tics`) | Vuelta al estado anterior o al estado base sin tocar pesos; devuelve la salida idéntica bit a bit a la del modelo sin tics. | `TicReport`, `TicState` |
| **Mapa de ejecución** (`.subs` v2, F5.3) | Fuente de validación de los tics por subárbol: rol, afinidad, densidad, `load_order` y tamaño de cada copia. | entradas de `execution_map` |

No hay formato nuevo en el `.ukj` ni en el `.subs` v2: el estado de tics vive
solo en memoria durante la ejecución. El conversor y sus pruebas Python no se
tocaron; la validación de formato sigue siendo la de F5.2/F5.3.

## Qué hace cada tic

| Tic | Efecto en ejecución | Efecto en presupuesto | Salida |
|---|---|---|---|
| `cap-experts { per_layer }` | Trunca el top-k efectivo en las cuatro rutas MoE (secuencial/lote de OLMoE y gpt-oss): `k = min(top_k, disponibles, cap)`. El router sigue puntuando y los pesos no cambian. | Reduce los expertos activos por token; el manifiesto efectivo (`arch::breakdown_controlled`) recalcula `expertos` con el cap. | Cambia si el top-k efectivo baja (es el objetivo). |
| `freeze-subtree { subtree }` | Resuelve los roles del subárbol y aplica `MADV_WILLNEED` a sus tensores. Si incluye expertos, vacía la caché LRU y `touch_expert` deja de evictarlos; `madvise_layer_experts` (DONTNEED) los protege. | Los bytes de expertos congelados se reservan dentro de `--expert-cache-mb`; el exceso y el resto de roles congelados se suman como residente fijo (`frozen_extra_bytes`). | Idéntica bit a bit (la aritmética no cambia). |
| `layer-group { groups, group, on }` | Con `on=false` las capas del grupo se saltan en `forward_token` y `prefill_batch` (y `forward_tokens`), se sueltan todas sus páginas (`MADV_DONTNEED`) y se olvidan sus entradas de caché de expertos. Con `on=true` vuelven a ejecutarse. | El conjunto de trabajo (`working_bytes`) excluye los tensores de las capas apagadas. | Cambia mientras el grupo está apagado; al encender/revertir se restaura bit a bit. |

Reglas de convivencia (Rust y CLI):

- Un `freeze-subtree` no puede solaparse con otro congelado; con `.subs` v2 su
  rol/afinidad/densidad debe cuadrar con las entradas del mapa y la suma de
  bytes del mapa debe coincidir con la de los tensores del subárbol.
- No se puede apagar un grupo que contiene un subárbol ya congelado ni congelar
  un subárbol que cae en un grupo apagado.
- Un `cap-experts` de 0, mayor que `expert_count`, o en un modelo sin expertos
  se rechaza con mensaje claro.
- `revert_tic` y `revert_tics` no aplican comprobaciones de presupuesto: la
  vuelta al estado base siempre debe poder completarse.

## Presupuesto de RAM

`budget::tic_plan` extiende la contabilidad de F4.1 sin cambiar sus unidades:

```
residente = caché_expertos + congelado_extra + kv + activaciones + base(64 MB)
congelado_extra = max(0, congelado_expertos - caché_expertos) + congelado_otros
fits = residente <= techo
page_cache_allowance = techo - residente
working_cached / working_streamed = reparto del conjunto de trabajo del archivo
```

- Si un tic no cabe: salida con código 3 y mensaje del mismo estilo que
  `--ram-budget` de F5.1:
  `no cabe en --ram-budget 512 MB: faltan 2054 MB para el tic congelar subárbol 'expert' (residente planificado 2566 MB = caché de expertos 256 MB + congelado 2076 MB + KV 134 MB + activaciones 36 MB + base 64 MB)`.
- El desglose en MB usa redondeo por mayor resto: la suma de los componentes
  mostrados coincide exactamente con el total redondeado. Así 256 + 2076 + 134
  + 36 + 64 = 2566 MB, sin que el redondeo de cada parte contradiga el total.
  Los bytes exactos siguen siendo los del plan (`2565996800 B` en este caso);
  el redondeo afecta solo a la presentación.
- Si el manifiesto efectivo con tics (cap y/o grupos apagados) supera el techo
  de bytes activos por token, se rechaza con `arch::budget_error_effective`
  (GB decimales y desglose atención/expertos/salida/resto).
- Al encender un grupo y pasar el conjunto de trabajo de la page cache
  permitida, se rechaza con `budget::tic_working_error`.
- Con tics configurados, la CLI sustituye el `budget::enforce` base por
  `apply_tic` + `enforce_tic_budget`, de modo que el presupuesto se evalúa
  sobre el estado efectivo. Sin tics, F4.1/F5.1 quedan igual.

## CLI y API

Flags comunes en `cabrita chat`, `cabrita tics` y `cabrita bench`:

```bash
# Limitar a 1 experto activo por capa
cabrita chat out/olmoe-q2_k-p8_p.ukj \
  --no-memory --no-verify-payload --prompt hi --max-tokens 2 \
  --temperature 0 --seed 42 --ctx 512 --expert-cache-mb 0 --no-stream --json \
  --tics-cap-experts 1

# Congelar un subárbol con id de densities.subtrees o rol/afinidad
cabrita chat out/tiny-olmoe-subtrees.ukj --prompt hi --tics-freeze experts

# Apagar el grupo 0 de 2 grupos de capas
cabrita chat out/olmoe-q2_k-p8_p.ukj --prompt hi \
  --tics-layer-groups 2 --tics-disable-group 0

# Presupuesto + tics + reversibilidad demostrada (aplicar → ejecutar → revertir → ejecutar)
cabrita tics --model out/olmoe-q2_k-p8_p.ukj --ram-budget 512 \
  --expert-cache-mb 256 --tics-freeze expert --prompt hi --max-tokens 2
```

- `--tics-freeze` y `--tics-disable-group` son repetibles o separados por comas.
- `--tics-disable-group` exige `--tics-layer-groups`; el índice debe ser `< G`.
- `cabrita tics --model … --verify-reversal --json` incluye `reversal` con
  `baseline`, `with_tics`, `reverted`, `reversible` y `tic_changed_output`.
  `reversible` significa que `reverted == baseline` (revertir restaura el
  baseline), no que el tic no haya cambiado nada: un cap o un grupo apagado
  pueden cambiar la salida mientras están activos y seguir siendo reversibles.
  `tic_changed_output` informa aparte de si `with_tics != baseline`.
- La salida JSON de `chat`/`tics`/`bench` añade `tic_state`, `tic_reports` y
  `tic_budget` (sin cambiar los campos existentes).
- Los eventos de control se escriben en el log JSONL `.ops.jsonl`
  (`operator: "tic-control"`, `target: "expert"`, `"subtree:<nombre>"`,
  `"layers:<g>/<G>"`) cuando hay log activo.
- API Rust: `OlmoeModel::apply_tic`, `revert_tic`, `revert_tics`, `tic_state`,
  `execution_map`, `enforce_tic_budget`, `current_tic_budget`,
  `effective_active_bytes`; el estado en `TicState` y el tipo `TicControl` en
  `operators.rs`.

## Medida real

`out/olmoe-q2_k-p8_p.ukj` (2,56 GB de payload, 16 capas, 64 expertos, top-k 8,
q2_k/p8_p). Ryzen 7 5825U, 13,5 GB de RAM, NVMe, build release, `cabrita chat`
desde `/tmp` (sin `worlds/olmoe.json`, modelo completo sin máscara de router),
3 repeticiones por caso, `--drop-page-cache` antes de cada ejecución,
`--no-verify-payload` para no leer el fichero entero al abrir, `--ctx 512`,
`--expert-cache-mb 0`, `--prompt hi --max-tokens 2 --temperature 0 --seed 42
--no-stream --json`. Las cifras son medianas medidas (MB decimales de 1e6 B):

| Caso | Pico RSS | Δ RSS vs sin tics | Prefill | Decode |
|---|---:|---:|---:|---:|
| Sin tics | 1377,34 MB | — | 6763,47 ms | 990,87 ms |
| `--tics-cap-experts 1` | 567,64 MB | −809,70 MB (−58,8 %) | 2539,86 ms (−62,5 %) | 422,25 ms |
| `--tics-layer-groups 2 --tics-disable-group 0` | 722,15 MB | −655,19 MB (−47,6 %) | 3767,73 ms (−44,3 %) | 604,71 ms |
| `--tics-freeze attention` | 1377,37 MB | +0,04 MB (0,0 %) | 6578,65 ms (−2,7 %) | 930,97 ms |

Lectura honesta: el cap de expertos y el apagado de capas ahorran memoria y
tiempo de forma grande porque leen y ejecutan menos pesos; el caso congelado
no ahorra por sí mismo (fija páginas para que no se evicten y las reserva en
el presupuesto). Las respuestas cambian al limitar expertos o apagar capas
(`Hello` → `the main` / `alleg alleg`) y vuelven bit a bit a la salida original
al revertir, como cubren los tests. La salida con `freeze attention` es
idéntica (`Hello`). Datos crudos, comandos y rechazo de presupuesto en
[`benchmarks/results/tics_control.json`](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/tics_control.json).

## Pruebas y verificación

- Rust (`cargo test --manifest-path rust/Cargo.toml`): 71 tests de librería,
  4 de CLI y 36 de integración. Los tests F5.4 cubren:
  - `tics_reversibles_no_modifican_pesos_y_conservan_logits`: aplicar freeze,
    cap y grupos; comprobar que cap y apagado cambian de verdad la salida,
    que tras `revert_tics` los logits son idénticos bit a bit a los originales,
    que el SHA-256 del `.ukj` no cambia y que `cabrita verify --quick` da OK.
  - `tics_validan_subarbol_y_coherencia_con_subs_v2_y_f5_2`: con un `.subs` v2
    extraído de un contenedor con `densities.subtrees`, congelar `expert`
    resuelve densidad `p8_p`, contrasta rol/afinidad/bytes/`load_order` contra
    el mapa de ejecución, rechaza subárbol solapado o desconocido y conflictos
    entre grupo apagado y congelado; tras revertir, logits idénticos al `.ukj`.
  - `cli_tics_presupuesto_rechaza_lo_que_no_cabe_y_demuestra_reversibilidad`:
    salida 3 y mensaje decimal `no cabe en --ram-budget 1 MB…`; ejecución con
    `--verify-reversal` donde baseline = con tics = revertido y
    `tic_changed_output: false`; un segundo test CLI con top-k 2 y cap=1
    comprueba el caso en que la salida sí cambia: `reversible: true`,
    `tic_changed_output: true` y `reverted == baseline`; estado JSON,
    `tic_budget`, eventos `tic-control` en el log JSONL y `.ukj` intacto.
  - Tests unitarios en `arch.rs` y `budget.rs`: desglose efectivo con cap y
    grupos apagados, `tic_plan` reservando congelados dentro de la caché,
    mensajes de rechazo y `working` excedido.
- Python: `python3 -m unittest discover -s converter/tests -t converter -q`
  sigue en verde (54 tests; el conversor no necesita cambios porque el formato
  no cambia).
- `cargo fmt --manifest-path rust/Cargo.toml --check` limpio.
- `cabrita verify out/tiny-olmoe-subtrees.ukj` → `OK` (exit 0).
- `cabrita verify out/gpt-oss-20b-p8_p-manifest.ukj` → `OK` (exit 0).
- `rust/src/gemv.rs` (cambio ajeno previo) no se incluye en los commits.
