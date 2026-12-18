# AGENTS.md (UKJ/Cabrita)

Instrucción permanente para cualquier agente que trabaje en este repo. Corta, honesta y verificable.

## Qué es

**UKJ** es un formato de modelo de IA (`.ukj`): parámetros, subparámetros, rutas/mundos, operadores y densidades `p_p`. **Cabrita** es su runtime en Rust: carga por `mmap`, inferencia en CPU y Vulkan, chat en streaming, router de mundos, servidor HTTP compatible con OpenAI y GUI embebida. Local, offline, sin telemetría, licencia MIT. Repo: github.com/unoangel27-oss/Cabrita.

## Estado (ver `docs/roadmap.md`, no lo inventes)

- Fases 0–2 completas: conversión GGUF→UKJ, `.subs`, `inspect`/`verify`, inferencia nativa, router de mundos, `p_p`, servidor + GUI, empaquetado AppImage/`.exe`.
- Hechas: **F3.1–F3.4**, **F4.1**, **F5.1–F5.7**. Pendientes: **F3.5–F3.8**, **F4.2–F4.6**.
- gpt-oss-20b corre de extremo a extremo pero lento (0,78–0,91 tok/s frente a 11,1–11,4 de llama.cpp en esta laptop): la brecha es del motor, no del modelo.

## Comandos esenciales

```bash
# Rust (desde rust/)
cargo build --release
cargo test              # 183 tests: 126 lib + 4 CLI + 53 integración
cargo fmt --check

# Python (desde converter/)
PYTHONPATH=. python3 -m unittest discover -s tests -t .   # 54 tests

# Medida F5.3.b (desde la raíz; ~15 min, n=9 por variante)
# Deriva/regenera out/olmoe-q2_k-p8_p.subs desde el .ukj si falta;
# --baseline-bin (binario pre-F5.3.b) es opcional y sin él omite esa suite.
python3 benchmarks/f53b_prefetch.py --n 9
# Prueba rápida de punta a punta (n=1, salida temporal)
python3 benchmarks/f53b_prefetch.py --n 1 --out /tmp/opencode/f53b_smoke.json

# Documentación (desde la raíz)
mkdocs build --strict   # genera site/, ignorado por git
```

Binarios: `bin/ukj-convert` (conversor GGUF→UKJ) y `rust/target/release/cabrita` con los subcomandos `inspect`, `verify`, `subs`, `chat`, `bench`, `budget`, `loadbench`, `route`, `world`, `eval`, `schema`, `gate`, `banco`, `tools`, `serve`, `tics`, `vulkan`, `parity`, `tokenize`, `memory`.

## Reglas duras del flujo

- **Cero push a GitHub sin visto bueno explícito del usuario.** Los pushes los hace @Gestionador; nunca a mano sin aprobación.
- **`rust/src/gemv.rs` es ajeno e intocable:** está modificado en local y **nunca** se commitea.
- **Barra de calidad antes de entregar:** `cargo test` en verde (183), `cargo fmt --check` limpio y 54 tests de Python OK. No bajar la barra.
- **Unidades decimales:** 1 GB = 1000 MB = 1e6 B. Toda cifra medida lleva fuente y el comando exacto; nada de “idéntico” sin matizar.
- **Medidas comparativas nuevas con n≥9:** mediana, rango y t de Welch aproximada (dos colas); si el ruido no sostiene la diferencia, no se afirma. Las tablas históricas con n=3 se conservan como tales y no se elevan a afirmación fuerte.
- **Autoría de commits:** `Issiax <359653852+unoangel27-oss@users.noreply.github.com>` (config global ya puesta). Sin tráiler de coautoría de OpenBot.
- **Antes de cada subida a GitHub:** editar este mismo `AGENTS.md` para reflejar el cambio, y que viaje en el mismo push (regla permanente del usuario).

## Mapa rápido de docs

| Qué | Dónde |
|---|---|
| Spec funcional | `spec/ukj-spec-v1.md` (espejo en `docs/spec/`) |
| Formato en bytes, checksums, CLI | `docs/formato-ukj-v1.md` |
| Estado y fases | `docs/roadmap.md` |
| Pendientes | `docs/spec/pendientes.md` (índice en `docs/pendientes.md`) |
| Resultados de benchmarks | `benchmarks/results/*.json` (y `.md`) con los comandos exactos |
| Informes de fase (F3, F4, F5) | `docs/fase*.md` |
| Navegación del sitio | `mkdocs.yml` |

## Avisos útiles

- **14,48 GB de RAM (13,5 GiB):** nunca dos modelos gpt-oss (~11,6 GB) a la vez.
- Los `.ukj` son gigantes (`out/` ronda los 42 GB) y **no se commitean**: `out/`, `model/`, `site/`, `dist/`, `tools/`, `investigacion/`, `rust/target/` están en `.gitignore`.
- La sección “Tests” del `README.md` puede estar desactualizada: cuenta el árbol o corre los tests antes de citar cifras.
- `dist/cabrita.exe` nunca se ejecutó: en esta máquina no hay Windows ni Wine; solo está validado como binario PE32+.
- `rust/examples/mmap_bench.rs` omite `MADV_DONTNEED` fuera de Unix (Windows) para que `cargo test` compile en CI; `docs/` enlaza los resultados de `benchmarks/` con URL de GitHub (`main`) para que `mkdocs build --strict` no avise de destinos fuera de `docs/`.
