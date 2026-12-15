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
- **Mapa listo para precargar**: el runtime puede pedir `MADV_WILLNEED` sobre los
  expertos en orden de carga. Está disponible pero **apagado por defecto**,
  porque la medida dice que no compensa (ver abajo).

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

`out/olmoe-q2_k-p8_p.ukj`: 2.562 MB de payload, 1560 subparámetros, p8_p/q2_k.
Ryzen 7 5825U, 13,5 GB de RAM, NVMe, build release, caché de páginas expulsada
antes de cada repetición:

| Ejecución | Prefill mediana | Rango | Carga mediana |
|---|---|---|---|
| `.ukj` | 6376,1 ms | 5639–7250 ms | 62,0 ms |
| `.subs` v2 | 6316,3 ms | 5547–6548 ms | 80,5 ms |
| `.subs` v2 + prefetch | 6556,1 ms | 6492–6837 ms | 90,2 ms |

Lectura honesta: el prefill desde el `.subs` es un 0,9 % más rápido, dentro de
la dispersión entre repeticiones (±3 %); el layout solo no mueve la aguja a esta
escala. El prefetch de todo el conjunto de expertos cuesta un 3,8 % más, así que
queda apagado (`CABRITA_SUBS_PREFETCH=1` lo enciende). La carga es 18 ms más
lenta; la causa más probable es la cabecera embebida: 1.767.464 B en el
`.subs` frente a 1.348.220 B en el `.ukj` (diferencia de 419.244 B, leído del
campo de longitud del preámbulo de `out/olmoe-q2_k-p8_p.ukj` y de un `.subs`
regenerado con `cabrita subs extract`), aunque esa
atribución no está medida por separado.

Lo que sí es determinista y antes no existía: el modelo corre con el `.subs`
solo, sin `.ukj` y sin recorrer la lista de tensores. Los datos crudos están en
[`../benchmarks/results/subs_v2.json`](../benchmarks/results/subs_v2.json).

## Pruebas

- Rust: `.subs` solo produce logits idénticos bit a bit a los del `.ukj`
  (`subs_v2_es_un_mapa_de_ejecucion_ejecutable`), `load_order` duplicado, rol
  desconocido y recuento incoherente se rechazan
  (`subs_v2_rechaza_mapas_incoherentes`), y un v1 sigue abriéndose y avisando de
  que hay que regenerarlo (`subs_v1_sigue_siendo_legible`).
- Python: `converter/tests/test_subs_v2.py` (mapa de ejecución, offsets densos,
  permutación de `load_order`, rechazo de mapas corruptos, v1 legible).
- Paridad: `rust/tests/fixtures/tiny-execution-map.json` fija el `load_order`
  canónico del fixture tiny; los tests de Rust y de Python lo comparan contra su
  propia salida, así que un cambio de algoritmo en un solo lado rompe el suyo.
- Validación del mapa: `cabrita subs verify` rechaza el par rol↔afinidad que no
  casa y el rol que no corresponde al tensor, con el mismo mensaje en Rust y en
  Python.
