# F5.5 — Esquema de arquitectura, validador y puerta de calidad

Cierra el quinto punto de la Fase 5 / ISS-41: cualquier generador de
candidatos pasa antes por un **esquema legible por máquina**, un **validador
con códigos estables** y una **puerta de calidad numérica** que acepta o
rechaza con números. Un manifiesto inválido se rechaza **antes de medir**,
porque no describe al modelo que se está midiendo.

## Términos nuevos

| Término | Qué es | Valores / unidades |
|---|---|---|
| **Espejo declarativo** | JSON Schema draft 2020-12 del manifiesto, para editores, CI y otros lenguajes. | `docs/schema/architecture-manifest.schema.json` |
| **Validador normativo** | Implementación en Rust que manda si el espejo y el código discrepan. | `rust/src/schema.rs` → `cabrita schema` |
| **Código estable** | Identificador de fallo que no cambia entre versiones; el mensaje puede mejorar, el código no. | `UKJ-SCHEMA-001`, `101`…`106`, `201`…`207` |
| **Puerta de calidad** | Evaluación binaria de un candidato: esquema + perplejidad + acuerdo top-1 con el maestro + suite de tareas. | `rust/src/gate.rs` → `cabrita gate` |
| **Umbrales** | Límite por métrica, ajustable por flag; una métrica que no se puede medir cuenta como rechazo con nota. | `--perplexity-max` (30), `--top1-min` (0,9), `--qa-min` (0,5) |
| **Veredicto** | Resultado binario de la puerta, con código de salida fijo. | `accepted` → 0 · `rejected` → 1 · uso/E-S → 2 |

No hay formato nuevo en el `.ukj`: el manifiesto sigue siendo el de F5.1 y el
`.subs` el de F5.3. El conversor y sus pruebas Python no se tocaron.

## El espejo y el validador

El espejo (`docs/schema/architecture-manifest.schema.json`) declara el juego de
propiedades de raíz, capa y cuantización, el enum de cuantizaciones conocidas y
el patrón de densidad `^p([1-8])_p$`. Un test unitario,
`espejo_json_y_validador_no_divergen`, **lee el fichero** y falla si el
`required` de la raíz, las claves de `ROOT_KEYS`/`LAYER_KEYS`/`QUANT_KEYS`, el
enum de cuantizaciones (`known_quants()`), `density_by_role`, `quant_by_role`
o el patrón de densidad se separan del validador. Si aun así discrepan, manda
el Rust.

`cabrita schema <fichero>` valida el manifiesto incrustado y devuelve 14
códigos estables (tabla completa en
[`formato-ukj-v1.md`](formato-ukj-v1.md#architecture-schema-and-quality-gate-f55)):

- **Aviso, no error:** `001` (manifiesto ausente — F5.1 lo permite) y `106`
  (versión de manifiesto futura). `--require-manifest` convierte el `001` en
  error.
- **Forma y contenido:** `101` campo obligatorio, `102` tipo, `103`
  enum/patrón (propiedad desconocida, `kind`, densidad), `104` forma
  (`layers` ≠ `layer`, `index` desalineado), `105` fuera de rango (`hidden`
  cero, `sliding` sin `window`).
- **Coherencia con el contenido:** `201` bytes declarados ≠ calculados (>1 %),
  `202` cuantización desconocida, `203` manifiesto ≠ contenedor (`layers`,
  `hidden`, `heads`, `context`, `vocab`, matrices), `204` subárboles,
  `205` densidad de tensor vs `density_by_role`, `206` `.subs` v2,
  `207` no cabe en `--ram-budget` (MB decimales).

Salidas: `0` válido (los avisos no lo bajan), `1` inválido, `2` uso/E-S.
`--json` publica `checks`, `issues[]` (código, severidad, ruta, mensaje),
`declared_bytes_per_token`, `computed_bytes_per_token` y `ram_budget_mb`.

## La puerta

```bash
cabrita gate <candidato> --text <corpus> --master <referencia> \
  [--ids <tokens.json>] [--qa <tareas.jsonl>] [--subs <mapa>] \
  [--ctx 512] [--ram-budget MB] [--perplexity-max 30] [--top1-min 0.9] [--qa-min 0.5] \
  [--json]
```

Orden de ejecución (cada paso puede rechazar):

1. Umbrales coherentes (`Thresholds::check`) — mal rango → salida 2.
2. Esquema (`schema::validate_ukj`): inválido → rechazo **sin medir**
   (`executed: false`), salida 1.
3. Corpus: texto tokenizado con el tokenizador del candidato
   (`Corpus::from_text`) o ids ya tokenizados (`--ids`, misma tokenización
   que el maestro). Error de E/S → salida 2.
4. **Maestro primero**: `master_top1` deja solo sus ids argmax y se suelta,
   para que en 13 GB no quepan dos gpt-oss de 11,6 GB a la vez.
5. `measure`: perplejidad (`eval::perplexity_tokens_window`, con
   `--skip-first` para poder comparar con `llama-perplexity`), paridad del
   candidato y QA (`eval::qa`) si se dio `--qa`.
6. `evaluate`: binario. Acepta solo con esquema válido, las tres métricas
   medidas y por encima/por debajo de su umbral según el sentido. Un fallo
   nombra la métrica, la medida, el umbral y la fuente (fichero candidato y
   maestro), de modo que se pueda reproducir.

Sin `--qa` la métrica `qa` falla con nota «sin conjunto QA no se pudo medir»
y la puerta rechaza; sin `--master`/`--ids` la propia CLI lo exige (salida 2).

## Divergencia doc ↔ código (reportada, no escondida)

La especificación dice que las densidades del manifiesto son `p1_p`…`p8_p`.
La implementación de F5.2 (`parse_density`) también acepta el alias `p_p` y
`p9_p`…`p12_p`, que son densidades reales que el conversor puede escribir. El
validador y el espejo **rechazan lo no canónico** con `UKJ-SCHEMA-103` para que
un manifiesto solo declare `p1_p`…`p8_p`; el patrón del espejo lo deja explícito
en su `description`. El formato de tensor no cambia: la restricción es del
manifiesto.

## Medida real

*(sección completada con las mediciones de `benchmarks/results/schema_gate.json`)*

## Pruebas y verificación

- Rust (`cargo test --manifest-path rust/Cargo.toml --locked`): **103 tests de
  librería, 4 de CLI y 46 de integración** (línea base 113 → 153). Los tests
  F5.5 cubren:
  - `rust/src/schema.rs` (20): tabla de 14 códigos únicos, espejo JSON sin
    divergencia, manifiesto mínimo válido, cada código (101–106, 201, 202, 203,
    207) con su caso, manifiesto ausente como aviso y como error con
    presupuesto, raíz no objeto.
  - `rust/src/gate.rs` (11): umbrales por defecto y fuera de rango, las tres
    medidas por encima aceptan, cada métrica por debajo rechaza nombrándola,
    métrica sin medir rechaza con nota, esquema inválido rechaza antes de
    medir, acuerdo top-1 contando posiciones, sin ejecución no se acepta.
  - `rust/tests/ukj.rs` (9 CLI nuevos): `schema` acepta manifiesto coherente
    (declarado = calculado = 4688 B/token en el fixture tiny), rechaza
    manifiesto de otro modelo (203), detecta bytes declarados distintos (201),
    `--require-manifest` convierte el aviso 001 en error, `--ram-budget`
    dispara 207; la puerta acepta (exit 0) con las tres métricas medidas,
    rechaza por perplejidad nombrando umbral/medida/fuente (exit 1), rechaza
    antes de medir con esquema inválido (`executed: false`, exit 1) y pide
    `--master` (exit 2).
- Python: `cd converter && python3 -m unittest discover -s tests -t . -q` →
  **54 tests OK** (el conversor no cambia; la suite no se extendió).
- `cargo fmt --check` limpio (incluye `gemv.rs`, cuyo cambio ajeno previo se
  conserva byte a byte y **no se incluye en los commits**).
- `cabrita schema out/gpt-oss-20b-p8_p-manifest.ukj --json` → `ok: true`,
  1399 comprobaciones, 0 errores, 2 296 974 780 B/token declarados = calculados.
