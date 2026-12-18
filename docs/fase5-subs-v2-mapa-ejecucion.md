# F5.3 — `.subs` v2 como mapa de ejecución

Cierra el tercer punto de la Fase 5: el `.subs` deja de ser una copia de
subparámetros verificable y pasa a ser un **mapa de ejecución**. Con solo ese
archivo, `cabrita chat` y `cabrita serve` abren el modelo y generan tokens, sin
el `.ukj` al lado y sin recorrer la lista de tensores para descubrir qué hay
dentro.

## El problema que resuelve

El `.subs` v1 copiaba cada subparámetro con relleno hasta 64 bytes y guardaba
una lista plana `(tensor, índice, offset, bytes, sha256)`. Para saber qué era
cada copia (¿un experto? ¿una norma?) y en qué orden convenía cargarla, el
runtime tenía que volver al `.ukj` y cruzar índices. Con el `.ukj` ausente, el
`.subs` v1 era inservible para ejecutar.

El v2 guarda esa información **dentro** del `.subs`: el rol de cada copia, la
afinidad de routing que la consume, el orden de carga, y una copia completa de
la cabecera UKJ original (tokenizer, arquitectura, rutas, estructura de
tensores). El payload pasa a ser denso, sin relleno.

## Términos nuevos

| Término | Qué es | Valores |
|---|---|---|
| **Rol** (`role`) | Qué papel arquitectónico cumple la copia dentro del modelo. Sale de la densidad del tensor (`subs.py` → `tensor_role`). | `embedding`, `attention`, `router`, `shared`, `expert`, `norm`, `output`, `other` |
| **Afinidad** (`affinity`) | Destino de routing que consume la copia, es decir, la caja del motor que la necesita. Se deriva del rol, nunca se declara a mano. | `embedding`, `attention`, `router`, `shared`, `experts`, `norm`, `output`, `dense` |
| **Orden de carga** (`load_order`) | Posición de la copia en el orden real de ejecución. Es una permutación `0..n-1`, no una pista: el runtime puede precargar, fijar o streamear en ese orden sin reordenar el archivo. | entero único por entrada |

El orden de carga recorre el modelo como corre: embeddings, capa por capa
(normas, atención, router, expertos compartidos, expertos por índice de
subparámetro) y al final la norma y la proyección de salida. La lista de
`entries` se queda en orden de payload, así que los offsets siguen creciendo;
el orden es una permutación aparte.

Correspondencia rol → afinidad: `expert → experts`, `router → router`,
`shared → shared`, `attention → attention`, `embedding → embedding`,
`output → output`, `norm → norm`, `other → dense`. Rust y Python validan el par,
así que una afinidad que no case con su rol invalida el archivo.

## Qué cambia en el contenedor

| Campo | v1 | v2 |
|---|---|---|
| `version` | 1 | 2 |
| Payload | con relleno a 64 B | **denso**, offsets contiguos desde 0 |
| `entries[].role` | — | rol de la copia |
| `entries[].affinity` | — | afinidad de routing |
| `entries[].density` | — | código `p_p`/`q_k` del tensor |
| `entries[].load_order` | — | posición en la ejecución |
| `entries[].row_start` / `row_count` | — | rango de filas del tensor |
| `execution` | — | resumen: `version`, `payload: "denso"`, `order: "load_order"`, `entries`, `roles`, `affinities` |
| `ukj_header` | — | cabecera UKJ original, con offsets reajustados al payload denso |

El detalle de bytes y el ejemplo de cabecera están en
[`formato-ukj-v1.md`](formato-ukj-v1.md), sección 4.

## Qué gana el runtime

- **Ejecución en solitario**: `OlmoeModel::open` detecta el magic `SUBS` y
  construye el `UkjFile` desde `ukj_header` con los offsets ya retargeteados. Si
  el `.ukj` de origen estaba partido, el `.subs` se abre como un solo archivo.
- **Lo que sí evita y lo que no**: el mapa no recalcula offsets ni orden de
  carga, pero **no evita la verificación ni el recorrido de entradas**: por
  defecto `chat`/`serve` hashean el fichero entero antes de cargar (misma
  verificación que con `.ukj`, y `--no-verify-payload` la salta), y
  `open_primary` recorre las entradas del índice en cada apertura. Ojo con el
  bench: su "load" apertura sin verificar, así que **no representa el arranque
  real** de `chat`/`serve`. La comprobación completa sigue en
  `cabrita subs verify` y en `cabrita verify --subs`.
- **Mapa listo para precargar (F5.3.b)**: el runtime construye un plan por capa
  con los slabs de expertos (`role=expert`) en orden de `load_order`, pide
  `MADV_WILLNEED` para la siguiente capa habilitada y respeta
  `CABRITA_PREFETCH_MB` (64 MB decimales = 64.000.000 B por capa por defecto,
  recortado a la mitad de los bytes de expertos de cada capa). Sigue siendo
  **opt-in** (`CABRITA_SUBS_PREFETCH=1`): en F5.3.b no mejora de forma medible
  ni la ruta real ni el prefill frío (ver abajo).

## Compatibilidad

- Un `.subs` v1 se sigue leyendo y verificando (`subs verify`, `inspect`,
  reparación). No se puede ejecutar en solitario: `standalone_header()` falla
  con un mensaje que pide regenerarlo.
- Regenerar es un comando, y el `.ukj` no se toca (el payload sha256 sigue
  siendo el mismo porque la extracción solo lee):

```sh
cabrita subs extract out/olmoe-q2_k-p8_p.ukj --subs-dir ~/.cabrita/models --force
PYTHONPATH=converter python3 -m ukj_convert subs extract out/olmoe-q2_k-p8_p.ukj --out /tmp/m.subs --force
```

- Los `.subs` v1 que quedan en `~/.cabrita/models/*/subs.subs` no se migran
  solos: hay que regenerarlos una vez.

## Validación

Un v2 se rechaza si:

- los offsets no son contiguos desde 0, o la última entrada no cierra en
  `payload_len`;
- `load_order` no es una permutación exacta de `0..n-1` (duplicados o fuera de
  rango);
- el rol o la afinidad no están en la tabla, o la afinidad no corresponde al rol;
- `execution.entries` o los recuentos `roles`/`affinities` no cuadran con las
  entradas reales;
- falta `ukj_header`.

Rust (`SubsFile::open`) y Python (`_validate_execution`) aplican las mismas
reglas, y la paridad está cubierta por tests en ambos lados.

## Medida

`out/olmoe-q2_k-p8_p.ukj`: 2.560,98 MB decimales de payload (2.560.980.992 B),
1560 subparámetros, p8_p/q2_k. Ryzen 7 5825U, 14,48 GB decimales de RAM
(13,5 GiB), NVMe, build release, caché de páginas expulsada antes de cada
repetición:

| Ejecución | Prefill mediana | Rango | Carga mediana |
|---|---|---|---|
| `.ukj` | 6376,1 ms | 5639–7250 ms | 62,0 ms |
| `.subs` v2 | 6316,3 ms | 5547–6548 ms | 80,5 ms |
| `.subs` v2 + prefetch | 6556,1 ms | 6492–6837 ms | 90,2 ms |

Lectura honesta: el prefill desde el `.subs` es un 0,9 % más rápido, dentro de
la dispersión entre repeticiones (±3 %); el layout solo no mueve la aguja a esta
escala. El prefill de todo el conjunto de expertos de la primera F5.3 (medido con n=3)
costaba un 3,8 % más y quedó sustituido por el prefetch por slab/capa de F5.3.b
(sección siguiente), también opt-in y sin mejora medible. La carga era 18 ms
más lenta; F5.3.b midió por separado el coste de la cabecera embebida y lo
eliminó (ver abajo).

## F5.3.b — carga sin regresión y prefetch por slab/capa (ISS-43)

### Qué cambia

- **Una sola parseada de la cabecera embebida.** `SubsHeader.ukj_header` pasa a
  `Box<RawValue>`: al abrir el `.subs` se parsea una vez a `Header`, en lugar de
  deserializarlo a `Value` dentro de `SubsHeader`, clonarlo y volver a parsearlo
  con `from_value`. `into_standalone_header` consume el `.subs` y evita además
  clonar la cabecera. Con `CABRITA_OPEN_PROFILE=1`, la apertura emite por
  `stderr` el reparto `io_ms`, `hash_ms`, `parse_ms`, `validate_ms`,
  `embedded_ms`, `rest_ms` y `total_ms`.
- **Prefetch por capa con presupuesto.** `PrefetchPlan` agrupa los slabs
  `role=expert` por capa en orden de `load_order`. Al entrar en la capa L se
  pide `MADV_WILLNEED` para los slabs de la siguiente capa habilitada, de modo
  que se solapan con el cálculo de L; la capa 0 no se precarga porque se
  necesita de inmediato. `CABRITA_PREFETCH_MB` fija el presupuesto por capa en
  MB decimales (64 MB = 64.000.000 B por defecto; `0` lo apaga) y el
  presupuesto efectivo de cada capa se recorta a la mitad de sus bytes de
  expertos: se toman slabs en orden de carga y se para en el primero que no
  cabe. Ninguna capa se precarga entera y el total aconsejado nunca alcanza el
  conjunto completo. En OLMoE son 928.604.160 B aconsejados de 2.332.033.024 B
  de expertos (39,8 %). El prefetch sigue siendo opt-in con
  `CABRITA_SUBS_PREFETCH=1`.

### Ruta real: `chat` con hash por defecto

Protocolo y datos crudos: [`benchmarks/f53b_prefetch.py`](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/f53b_prefetch.py)
con `python3 benchmarks/f53b_prefetch.py --n 9`, resultados en
[`benchmarks/results/f53b_subs_prefetch.json`](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/f53b_subs_prefetch.json).
El script deriva `out/olmoe-q2_k-p8_p.subs` de `out/olmoe-q2_k-p8_p.ukj` y lo
regenera con `cabrita subs extract` si no existe; `--baseline-bin` es opcional
(sin ese flag omite la suite `bench_no_hash` del binario previo con un aviso).
Prueba rápida de punta a punta documentada:

```sh
python3 benchmarks/f53b_prefetch.py --n 1 --out /tmp/opencode/f53b_smoke.json
```

Antes de lanzar cada proceso se evacúa el fichero con `mmap` +
`madvise(MADV_DONTNEED)` + `posix_fadvise(POSIX_FADV_DONTNEED)` y se verifica
con `mincore(2)` que quedan 0 páginas residentes (sin root). Comando real:

```sh
rust/target/release/cabrita chat <file> --prompt hi --max-tokens 1 --ctx 64 \
  --no-memory --json --no-stream --temperature 0
```

Hash SHA-256 de payload y trailer activo (no se pasa `--no-verify-payload`);
variantes en orden barajado con semilla fija por repetición; n=9 por variante;
t de Welch aproximada de dos colas, sin recortar atípicos. Hardware: AMD Ryzen
7 5825U, 16 hilos lógicos, 14,48 GB decimales de RAM (13,5 GiB), kernel
6.14.0-37-generic. `serve` usa la misma apertura verificada
(`OlmoeModel::open_with_verify(path, true, true)`, `rust/src/server.rs`); no se
cronometró por separado.

| Variante | n | Carga mediana (rango) ms | Carga media ms | Prefill mediano (rango) ms | Prefill medio ms |
| --- | ---: | --- | ---: | --- | ---: |
| `.ukj` | 9 | 9061,0 (8290,5–9448,1) | 9015,2 | 4969,2 (4447,0–6407,9) | 5208,2 |
| `.subs` v2, prefetch off (defecto) | 9 | 9145,6 (7837,0–9873,9) | 9019,9 | 5105,5 (4303,1–5723,4) | 5061,1 |
| `.subs` v2, prefetch on (64 MB/capa) | 9 | 9171,4 (8558,0–9371,9) | 9069,0 | 4637,0 (4446,2–6238,3) | 4914,6 |

Lectura honesta: la carga de `.subs` con prefetch off frente a `.ukj` difiere
+4,7 ms de media (t=0,021; p=0,983) y el prefill −147,0 ms (t=−0,554;
p=0,588): no hay diferencia significativa. El prefetch on frente a off tampoco
mueve la aguja: carga +49,1 ms (t=0,246; p=0,810), prefill −146,5 ms
(t=−0,547; p=0,593). El hash domina la carga (mediana ~8,97–9,07 s) y deja el
payload en page cache; el prefill posterior ya no lee de disco. En el
desglose de apertura, el parseo+validación+embebida del `.subs` es ~25–26 ms
frente a ~19 ms del `.ukj`, pero el total sigue dominado por el hash y no cambia
de forma significativa. `serve` comparte exactamente el mismo camino de
apertura. La variante `subs_prefetch_off` medida coincide con el
comportamiento por defecto final (prefetch opt-in).

Para forzar pesos fríos después del hash se midió también
`--drop-page-cache` (el flag vacía la page cache interna tras abrir y antes
del prefill):

| Variante con `--drop-page-cache` | n | Prefill mediano (rango) ms | Prefill medio ms |
| --- | ---: | --- | ---: |
| `.subs` v2, prefetch on (64 MB/capa) | 9 | 5953,5 (5864,6–7181,5) | 6180,4 |
| `.subs` v2, prefetch off | 9 | 6227,9 (5770,2–6569,0) | 6230,6 |

Diferencia on − off: −50,2 ms de media (t=−0,301; p=0,768), también no
significativa. Conclusión: el prefetch por slab/capa queda implementado y
acotado, pero no se activa por defecto porque no hay mejora reproducible que
justifique el coste; la ruta real ya está caliente por el hash.

### Carga sin hash: de dónde venía la regresión

Suite `bench_no_hash` del mismo JSON: `cabrita bench <file> --prompt hi --tokens
1 --ctx 64 --json --drop-page-cache` abre sin hashear (`open`, no
`open_with_verify`), así que aísla la carga del parseo y del resto. El binario
viejo es un build previo a F5.3.b desde `3d0cae1` con los cronómetros de
`CABRITA_OPEN_PROFILE`, y se pasa al script con `--baseline-bin <ruta>`; sin
ese flag la suite se omite y el script sigue funcionando. El nuevo es el
binario release actual. Mismo protocolo de evacuación externa que arriba.

| Variante sin hash | n | Carga mediana (rango) ms | Carga media ms | Parseo+validación+embebida mediano ms |
| --- | ---: | --- | ---: | ---: |
| `.ukj` (nuevo) | 9 | 60,0 (49,9–93,5) | 64,8 | 13,3 |
| `.subs` v2 (nuevo) | 9 | 65,9 (41,1–99,2) | 67,6 | 14,2 |
| `.subs` v2 (viejo, antes de F5.3.b) | 9 | 87,4 (57,6–112,8) | 87,3 | 32,6 |

- El `.subs` viejo pagaba +22,5 ms de media frente al `.ukj` (t=2,919;
  p=0,010; +27,3 ms de mediana). La fase de parseo+validación+embebida explicaba
  +20,8 ms (t=7,782; p<0,001), sobre todo `embedded_ms` (16,8 ms frente a 0) y
  el parseo del JSON embebido; el resto no era significativo (−1,3 ms;
  p=0,680). La cabecera embebida mide 1.767.464 B en el `.subs` frente a
  1.348.220 B en el `.ukj` (+419.244 B, leídos del campo de longitud del
  preámbulo).
- El `.subs` nuevo reduce el parseo+validación+embebida en −17,1 ms de media
  frente al viejo (t=−5,413; p=0,0001), con −10,6 ms en `parse_ms` (p<0,001) y
  −6,3 ms en `embedded_ms` (p=0,002); el resto no cambia (−1,0 ms; p=0,790).
  La carga total baja −19,7 ms de media (t=−2,036; p=0,060, justo en el borde
  del 5 %; −21,5 ms de mediana), y frente al `.ukj` queda en +2,8 ms (t=0,313;
  p=0,759): sin regresión significativa.

No hay un resto distinto del JSON que atacar: la regresión de la carga sin hash
venía del doble parseo/clon de `ukj_header`, y las medidas de la ruta real con
hash confirman que el coste de apertura ya es indistinguible del `.ukj`.

Lo que sí es determinista y antes no existía: el modelo corre con el `.subs`
solo, sin `.ukj` y sin recorrer la lista de tensores. Los datos crudos están en
[`benchmarks/results/subs_v2.json`](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/subs_v2.json).

## Pruebas

- Rust: `.subs` solo produce logits idénticos bit a bit a los del `.ukj`
  (`subs_v2_es_un_mapa_de_ejecucion_ejecutable`), `load_order` duplicado, rol
  desconocido y recuento incoherente se rechazan
  (`subs_v2_rechaza_mapas_incoherentes`), un v1 sigue abriéndose y avisando de
  que hay que regenerarlo (`subs_v1_sigue_siendo_legible`), y F5.3.b añade
  `prefetch_plan_agrupa_por_capa_respeta_orden_y_presupuesto` (orden de carga,
  MB decimales, corte por capa y tope de media capa).
- Python: `converter/tests/test_subs_v2.py` (mapa de ejecución, offsets densos,
  permutación de `load_order`, rechazo de mapas corruptos, v1 legible).
- Paridad: `rust/tests/fixtures/tiny-execution-map.json` fija el `load_order`
  canónico del fixture tiny; los tests de Rust y de Python lo comparan contra su
  propia salida, así que un cambio de algoritmo en un solo lado rompe el suyo.
- Validación del mapa: `cabrita subs verify` rechaza el par rol↔afinidad que no
  casa y el rol que no corresponde al tensor, con el mismo mensaje en Rust y en
  Python.
