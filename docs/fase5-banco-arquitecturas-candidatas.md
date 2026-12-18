# F5.6 — Banco de arquitecturas candidatas

Cierra el sexto punto de la Fase 5 / ISS-42: **comparar dos candidatas deja de
ser una tarde**. `cabrita banco` toma manifiesto + pesos de cada candidata,
construye su `.ukj` y las evalúa a todas sobre el **mismo corpus y el mismo
hardware**, devolviendo una tabla con tok/s, RSS pico, Cached, bytes activos
por token y la calidad de la puerta F5.5.

```bash
cabrita banco \
  --candidata alpha=alpha.json,pesos.ukj \
  --candidata beta=beta.json,pesos.ukj \
  --text benchmarks/corpus.txt --master pesos.ukj --qa benchmarks/qa.jsonl \
  --out-dir out/banco --ctx 512 --runs 3 --drop-page-cache \
  --json out/banco.json
```

## Términos nuevos

| Término | Qué es | Valores / unidades |
|---|---|---|
| **Candidata** | Par manifiesto + pesos que se quiere comparar; su nombre nombra el `.ukj` construido. | `nombre=manifiesto.json,pesos.ukj` (repetible) |
| **Construcción** | Copia del payload sin tocar un byte + inyección del manifiesto como `architecture`, con cabecera y trailer recalculados. | `rust/src/bank.rs::build` |
| **Fila** | Todo lo medido de una candidata: esquema, tok/s, RSS, Cached, bytes/token y calidad. | `bank::Row` (JSON `rows[]`) |
| **Entorno** | Lo que hace comparable la tabla: CPU, RAM, ctx, corridas y si se purgó la page cache. | `bank::Environment` |
| **Corridas** | Repeticiones de `bench` por candidata; la fila guarda mediana, mínimo y máximo. | `--runs` (3 por defecto) |
| **Techo** | Límite de RAM decimal que `bench` aplica al cargar; si no cabe, la candidata se marca y el banco sale con 3. | `--ram-budget` (MB, 1 GB = 1000 MB) |

No hay formato nuevo: el `.ukj` resultante es un contenedor normal de F5.0 que
`verify`, `inspect`, `chat`, `schema` y `gate` abren igual que cualquier otro.
El conversor (Python) no se toca.

## Cómo funciona

```mermaid
flowchart LR
  A[manifiesto + pesos] --> B[bank::build<br/>copia payload + architecture<br/>cabecera y trailer nuevos]
  B --> C{cabrita gate<br/>F5.5}
  C -->|esquema inválido| X[fila: código UKJ-SCHEMA-nnn<br/>sin medir · exit 1]
  C -->|válido| D[perplejidad · top-1 · QA]
  D --> E[cabrita bench × N<br/>tok/s · RSS · Cached]
  E --> F[tabla + JSON<br/>exit 0 / 1 / 3]
```

1. **Parseo** de `--candidata nombre=manifiesto,pesos`: nombre único y sin
   rutas, manifiesto legible y JSON con raíz objeto (o `null` para
   «candidata sin manifiesto»). Cualquier fallo aquí es **error de uso, exit 2**.
2. **Construcción** (`bank::build`): abre los pesos con verificación completa
   (payload y trailer), inyecta `architecture` (o lo elimina si el manifiesto
   es `null`), reafirma `payload.length`/`payload.sha256`, reescribe preámbulo,
   cabecera y trailer. El payload se copia en streaming (un gpt-oss son 11,6 GB,
   no caben en RAM). Un fallo de E/S deja la fila con el motivo y el banco
   termina con **exit 2**.
3. **Calidad** (`cabrita gate`, sin métricas nuevas): esquema → corpus →
   top-1 contra el maestro → QA, con los mismos umbrales para todas
   (`--perplexity-max`, `--top1-min`, `--qa-min`). Un manifiesto inválido
   rechaza **antes de medir** y la fila queda con sus códigos
   `UKJ-SCHEMA-*`; `bytes/token` sale igual, porque es lo que el esquema
   recalcula. Un exit 2 de la puerta (error de uso/E-S, por ejemplo un umbral
   no finito) deja el motivo en la fila y se propaga como **exit 2**.
4. **Medición** (`cabrita bench`, `--runs` veces): tok/s del decode, RSS pico
   (MB decimales) y `Cached` de `/proc/meminfo` en el momento del informe.
   La fila guarda `[mediana, mínimo, máximo]` de tok/s, el RSS más alto y el
   `Cached` de la última corrida.
5. **Salida**: tabla en stdout (con la cabecera de entorno) y, con `--json`,
   el comando exacto, el entorno y las filas. En el JSON, `accepted` es el
   veredicto de la **puerta** (calidad): un techo de RAM no lo cambia, por eso
   una fila puede venir `accepted: true` con exit 3 — quien manda para el
   código de salida es la precedencia de la tabla anterior.

### Códigos de salida

| Exit | Cuándo |
|---|---|
| 0 | Todas las candidatas llegaron a la puerta y la aceptaron (en `--build-only`: todas con esquema válido). |
| 1 | Alguna rechazada: esquema inválido o umbral de la puerta. |
| 2 | Error de uso/E-S: spec mal formada, manifiesto ilegible, JSON inválido, fallo al construir o exit 2 de `gate`/`schema`/`bench`. |
| 3 | Alguna candidata no cabe en `--ram-budget` (mismo contrato que F5.4). |

Precedencia: 2 (error de uso/E-S/construcción) → 3 (techo) → 1 (veredicto) → 0.
La decide una única función, `bank::codigo_salida`, con test unitario.

### Flags

| Flag | Por defecto | Nota |
|---|---|---|
| `--candidata` | obligatorio | Repetible; una por fila. |
| `--out-dir` | `out/banco` | Ahí se escriben `<nombre>.ukj`. |
| `--text` / `--master` / `--qa` | obligatorios | Los tres los exige la puerta; sin `--qa` ningún candidato puede quedar aceptado. |
| `--build-only` | no | Construye y valida el esquema sin medir (no pide corpus ni maestro). |
| `--runs` | 3 | Corridas de `bench`; la tabla usa mediana y rango (F5.4). |
| `--tokens` / `--prompt` | 32 / prompt largo | Los modelos pequeños admiten poco contexto: un prompt de 70 tokens no cabe en `--ctx 64`. |
| `--ram-budget` | 0 | Se aplica a la medición (`bench`); `0` = sin techo. |
| `--expert-cache-mb` | 3072 | Igual en todas las corridas: si cambia, no son comparables. |
| `--drop-page-cache` | no | Purga el `.ukj` de la page cache antes de **cada** corrida (techo en frío). |
| `--no-verify-payload` | no | Salta el SHA-256 al abrir en `gate`; la construcción ya verificó los pesos. |

## Qué reutiliza (nada se reinventa)

| Columna / paso | Fuente | Fase |
|---|---|---|
| `esquema`, códigos, `bytes/token` | `cabrita schema` dentro de `gate` (`schema::validate_ukj`) | F5.5 |
| `ppl`, `top1`, `qa`, veredicto | `gate::measure` / `gate::evaluate` | F5.5 |
| `tok/s`, `RSS pico`, `Cached` | `cabrita bench` (`TurnMetrics`, `budget::report`) | F4.1/F5.4 |
| Techo de RAM (exit 3) | `budget::enforce` en `bench` | F5.4 |
| Mediana y rango | `bank::stats` (misma regla que F5.4) | F5.4 |
| Aritmética de bytes/token | `arch::breakdown` vía el validador | F5.1 |

## Comparabilidad (lo que hace válida a la tabla)

- **Mismo corpus** (`--text`) y **mismos umbrales** para todas las filas.
- **Mismo hardware**: el entorno (CPU, RAM total) se lee de `/proc` y se
  guarda en el JSON; la tabla solo es válida dentro de una misma corrida.
- **Mismos flags de medición**: `--ctx`, `--tokens`, `--prompt`,
  `--expert-cache-mb` y `--drop-page-cache` se pasan idénticos a cada
  candidata.
- **n corridas con mediana y rango**: si los rangos se solapan, no hay
  diferencia medible y así se dice; no se afirma «idéntico» sin medirlo.
- **Page cache**: queda constancia de si se purgó (`environment
  .drop_page_cache`) en cada corrida.

## Medida real

**Banco de 2 candidatas sobre OLMoE q2_k** (2,56 GB de pesos cada una,
release, `--ctx 512 --tokens 32 --runs 3 --drop-page-cache`, corpus y
maestro compartidos):

```bash
./target/release/cabrita banco \
  --candidata p8=olmoe.json,../out/olmoe-q2_k-p8_p.ukj \
  --candidata p1=olmoe.json,../out/olmoe-q2_k-p1_p.ukj \
  --text ../benchmarks/corpus.txt --master ../out/olmoe-q2_k-p8_p.ukj \
  --qa ../benchmarks/qa.jsonl --out-dir /tmp/opencode/f56/out \
  --ctx 512 --tokens 32 --runs 3 --drop-page-cache --no-verify-payload \
  --json real-banco.json        # exit 0 · 809 s (18:15:48 → 18:29:17)
```

| candidata | esquema | tok/s (mediana [min-max]) | RSS pico MB | Cached MB | bytes/token | ppl | top1 | qa | veredicto |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| p8 | válido | 2.31 [2.17–2.37] | 2368.5 | 8620.6 | 486 378 144 | 20.8697 | 1.0000 | 0.8000 | ACEPTADO |
| p1 | válido | 2.42 [2.24–2.60] | 2367.9 | 9462.1 | 486 378 144 | 20.8697 | 1.0000 | 0.8000 | ACEPTADO |

Lectura honesta: los dos `.ukj` de origen traen **el mismo payload byte a
byte** (sha256 `25e12a6e…`, 2 560 980 992 bytes) y el mismo manifiesto, así
que este banco mide la **reproducibilidad** del banco (el mismo modelo
medido dos veces) y no una arquitectura A contra B: perplejidad, top-1, QA,
bytes/token y RSS salen iguales, y en tok/s **los rangos se solapan** (2,17–2,37
frente a 2,24–2,60), así que no se afirma ninguna candidata más rápida. El
repo solo tiene una fuente de pesos por familia (gpt-oss-20b y OLMoE) y el
manifiesto debe describir al contenedor (`UKJ-SCHEMA-203`): una comparación
real de dos arquitecturas distintas exige un segundo modelo con pesos
propios. Las cifras exactas, los comandos y los tres rechazos están en
[`benchmarks/results/candidate_bank.json`](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/candidate_bank.json).

**Rechazos reproducidos** (fixture `tiny-olmoe-continue.ukj`, exit 1 / 3):

| Caso | Comando (abreviado) | Exit | Fila |
|---|---|---:|---|
| Camino feliz | `banco --candidata alpha=alpha.json,<fixture> … --runs 2 --perplexity-max 400` | 0 | 2439.78 [2368.26–2511.30] tok/s · RSS 9.5 MB · 4688 B/token · ppl 260.078 · top1 1.0 · qa 1.0 · ACEPTADO |
| Manifiesto incoherente | `banco --candidata mala=mal.json,<fixture> …` | 1 | `UKJ-SCHEMA-201`, sin medir, «rechazada por el esquema» |
| Techo de RAM | `banco --candidata alpha=… --ram-budget 1 …` | 3 | calidad aceptada pero «no cabe en el techo de RAM (1 MB)»: manda el exit 3 |

Construcción verificada sobre el modelo real: el sha256 y la longitud del
payload de los `.ukj` construidos son los de origen y la lista de 195
tensores es idéntica; solo crece la cabecera (+5 384 bytes, el manifiesto
inyectado) y `cabrita verify out/p8.ukj` da `OK`.

## Pruebas

- **Unitarias** (`rust/src/bank.rs`, 7): parseo de candidata válida y
  rechazos (sin `=`, con ruta, vacía), manifiesto envuelto/`null`/raíz no
  objeto, mediana y rango (serie par e impar, serie vacía), columnas de la
  tabla con las cifras del criterio (una fila sin medir pinta `—`, no un
  cero), veredicto del banco y precedencia 2 → 3 → 1 → 0 de
  `bank::codigo_salida`.
- **Integración** (`rust/tests/ukj.rs`, 5):
  - `cli_banco_construye_mide_y_acepta` — camino feliz: construye, la puerta
    acepta, `--runs 2` deja `[mediana, mín, máx]`, el entorno queda registrado
    y el `.ukj` construido pasa `verify` y `schema` (exit 0, 4688 B/token).
  - `cli_banco_build_only_valida_sin_medir` — `--build-only` sin corpus ni
    maestro: valida el esquema, escribe «construida, sin medir» y no mide
    (exit 0, `bytes/token` 4688, sin campo `tok_s`).
  - `cli_banco_rechaza_manifiesto_incoherente` — manifiesto que declara el
    doble de lo calculado → `UKJ-SCHEMA-201`, fila sin medir, **exit 1**.
  - `cli_banco_rechaza_por_techo_de_ram` — `--ram-budget 1` → `bench` sale con
    3, la fila dice «no cabe en el techo de RAM», **exit 3**.
  - `cli_banco_propaga_exit_2_de_la_puerta` — `--perplexity-max=NaN` → la puerta
    sale con 2 sin JSON, la fila conserva el motivo («la puerta no devolvió
    JSON (exit Some(2))») y el banco termina con **exit 2**.
