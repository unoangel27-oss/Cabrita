# F5.7 — CLI propia con herramientas integradas (ISS-44)

Un solo comando, `cabrita tools <modelo> --prompt "..."`, expone al modelo un
catálogo de herramientas locales y ejecuta el bucle completo **petición →
decisión del modelo → ejecución de la herramienta → resultado → respuesta**.
Todo vive en el binario: sin red, sin claves de API, sin servidores y sin
archivos de configuración externos. Las herramientas están confinadas al
directorio desde el que se lanza el comando y tienen topes de tamaño.

```bash
cabrita tools <modelo.ukj|modelo.subs> --prompt "¿Cuánto es (2560.98 - 1377.34) / 2560.98 * 100? Usa calcular."
cabrita tools --list-tools
cabrita tools <modelo>                      # REPL: /tools para el catálogo, /exit para salir
```

## Herramientas integradas (4)

| Herramienta | Argumentos | Qué hace | Límites y errores |
|---|---|---|---|
| `leer_fichero` | `ruta` (relativa), `max_bytes` (opcional) | Lee un fichero de texto UTF-8 dentro del directorio de trabajo. Devuelve `ruta`, `bytes` (tamaño real), `bytes_devueltos`, `truncado` y `contenido`. El truncado respeta límites de carácter UTF-8. | `max_bytes` por defecto 8 192, máximo 16 384. Error claro si la ruta no existe, es un directorio, no es UTF-8 o escapa de la raíz. |
| `listar_directorio` | `ruta` (opcional, `"."`), `limite` (opcional) | Lista ficheros y subdirectorios ordenados por nombre. Devuelve `total`, `truncado` y `entradas` con `nombre`, `tipo` y `bytes`. | `limite` por defecto 100, máximo 200. Error si no existe o no es un directorio. |
| `calcular` | `expresion` | Evalúa aritmética con `+ - * / % ^`, unarios, paréntesis y funciones `sqrt`, `abs`, `min`, `max`; números con punto decimal. | Máximo 256 caracteres. Sin `eval` ni identificadores libres. Error en división/módulo por cero, `sqrt` negativo, función desconocida y resultados no finitos. |
| `inspeccionar_ukj` | `ruta` (relativa) | Reconoce por magic `UKJ1` / `SUBS`, abre la cabecera sin verificar el payload y resume formato, versión, `model_id`, `payload_bytes`, tensores y subparámetros (`.ukj`) o entradas, roles y ejecución (`.subs`). | Error si el magic es desconocido o el fichero no existe. |

Todas las rutas se resuelven contra el directorio actual canonicalizado:
se rechazan rutas absolutas, componentes `..` y enlaces simbólicos que salgan
de la raíz. Cada llamada devuelve un sobre JSON `{"ok":true, ...}` o
`{"ok":false,"error":"..."}`; los errores también se registran como evento y se
devuelven al modelo para que pueda corregir o explicar el fallo.

## Protocolos de llamada

- **Harmony (gpt-oss).** El prompt inicial se construye con los tokens
  especiales del vocabulario (`<|start|>`, `<|channel|>`, `<|message|>`,
  `<|end|>`, `<|call|>`, `<|return|>`, `<|constrain|>`): mensaje `system`,
  mensaje `developer` con el catálogo (`functions.<nombre>`) y mensaje `user`.
  La generación es cruda, sin el filtro de canal final del chat: se detiene en
  `<|call|>`, eos o `--max-tokens`. El parser recorre los IDs generados, no el
  texto decodificado, extrae `to=functions.<nombre>` de la cabecera
  `commentary`, ejecuta la herramienta y añade el resultado como mensaje
  `functions.<nombre>` en canal `commentary`. La respuesta final es el
  contenido del canal `final`. Se tolera la cabecera real de gpt-oss con un
  segundo `<|channel|>` antes de `<|message|>` (por ejemplo
  `commentary to=functions.leer_fichero<|channel|>analysis code<|message|>`).
- **Etiquetas (OLMoE).** El system prompt indica al modelo que responda solo
  con `{"tool":"<nombre>","args":{...}}` cuando necesite una herramienta. El
  parser busca el objeto JSON (tolera vallas Markdown); el resultado se
  devuelve como mensaje de usuario y el bucle continúa hasta que el modelo
  responde texto normal. Una llamada con `args` no objeto o JSON inválido es
  un error de protocolo (exit 2).

`ToolRun` expone `response`, `wire` (`harmony` o `tags`), `turns`, `events`
(`turn`, `tool`, `args`, `ok`, `result`, `duration_ms`) y `metrics` por turno
(tokens de prompt/generados, prefill, decode, tok/s, RSS pico, KV cache, parada).

## Flags y códigos de salida

| Flag | Por defecto | Uso |
|---|---|---|
| `--prompt` | — | Petición; si falta, arranca el REPL. |
| `--list-tools` | no | Imprime el catálogo y sale (no requiere modelo). |
| `--system` | — | System prompt adicional. |
| `--max-turns` | 4 | Turnos máximos modelo → herramienta → modelo. |
| `--max-tokens` | 384 | Tokens máximos generados por turno. |
| `--temperature` / `--seed` | 0.0 / 42 | Muestreo; 0 = greedy. |
| `--ctx` | 1024 | Capacidad de contexto de la KV cache. |
| `--expert-cache-mb` | 3072 | Caché LRU de expertos (MB decimales). |
| `--no-verify-payload` | no | Omite SHA-256 al abrir el `.ukj`. |
| `--json` | no | Salida JSON con `model_id`, `file`, `wire`, `load_ms`, `response`, `turns`, `events`, `metrics`, `total_ms` y `tools`. |

Exit `0` si hay respuesta final; `2` para errores de uso, carga del modelo,
contexto insuficiente, protocolo o límite de turnos; los eventos de
herramientas fallidas no abortan el bucle (el modelo recibe el error y puede
responder).

## Evidencia real (gpt-oss-20b)

Equipo: AMD Ryzen 7 5825U (16 hilos), 14,48 GB de RAM (13,5 GiB;
`free -b`: 14 481 281 024 B), Linux 6.14.
Modelo: `out/gpt-oss-20b-p8_p.ukj` (11 615 242 616 B, gpt-oss-20b Q4_K_S).
Build release en CPU, `--expert-cache-mb 3072`, verificación SHA-256 por
defecto, temperatura 0 y seed 42. Datos en
[`benchmarks/results/f57_tools_cli.json`](https://github.com/unoangel27-oss/Cabrita/blob/main/benchmarks/results/f57_tools_cli.json).

1. **`calcular`**

   ```bash
   ./rust/target/release/cabrita tools out/gpt-oss-20b-p8_p.ukj \
     --prompt "¿Cuánto es (2560.98 - 1377.34) / 2560.98 * 100? Usa la herramienta calcular." \
     --expert-cache-mb 3072 --json --max-tokens 256
   ```

   - Turno 1: 488 tokens de prompt → 80 generados (parada `tool_call`), prefill
     39 291 ms, decode 24 631 ms (3,25 tok/s); el modelo llamó a
     `calcular({"expresion":"(2560.98 - 1377.34) / 2560.98 * 100"})`.
   - La herramienta devolvió `ok: true`, `resultado: 46.21824457824739` en
     0,015 ms.
   - Turno 2: 618 tokens de prompt → 17 generados (`eos`), prefill 50 667 ms,
     decode 3 677 ms (4,62 tok/s); respuesta final:
     `El resultado es **46.21824457824739**.`
   - Total del bucle: 118 382 ms (carga del modelo 38 987 ms), RSS pico
     4 509 MB decimales.

2. **`leer_fichero`**

   ```bash
   ./rust/target/release/cabrita tools out/gpt-oss-20b-p8_p.ukj \
     --prompt "Usa la herramienta leer_fichero para leer rust/src/error.rs y dime el nombre exacto del struct que define." \
     --expert-cache-mb 3072 --json --max-tokens 256
   ```

   - Turno 1: 483 tokens de prompt → 43 generados (`tool_call`), prefill
     45 551 ms, decode 13 059 ms (3,29 tok/s); el modelo llamó a
     `leer_fichero({"ruta":"rust/src/error.rs"})`.
   - La herramienta leyó los 719 bytes del fichero y devolvió
     `truncado: false` en 0,987 ms.
   - Turno 2: 802 tokens de prompt → 74 generados (`eos`), prefill 79 570 ms,
     decode 21 489 ms (3,44 tok/s); respuesta final:
     `El fichero define el **struct Error**.`
   - Total del bucle: 159 766 ms (carga del modelo 28 817 ms), RSS pico
     4 678 MB decimales.

La ruta real verificada de extremo a extremo es la de harmony con gpt-oss. El
protocolo de etiquetas para OLMoE está cubierto por tests unitarios con un
motor guionizado (llamada → herramienta → resultado → respuesta, errores y
límite de turnos); no se ejecutó una llamada semántica real con OLMoE porque
los fixtures pequeños no razonan sobre herramientas y no se midió un demo real
con el modelo OLMoE grande.

## Pruebas y alcance

- `rust/src/tools.rs`: registro, cuatro herramientas, calculadora, parser
  harmony, parser de llamada JSON, bucle `run_tool_agent` con dos protocolos y
  15 tests unitarios (incluido truncado UTF-8 en límite de carácter, escape por
  `..`, ruta absoluta y symlink,
  truncado, errores de herramienta propagados al modelo, llamada mal formada y
  doble canal harmony). El trait `Engine` permite motores simulados en tests y
  `ModelEngine` envuelve el `OlmoeModel` real con KV cache por turno.
- `rust/tests/ukj.rs`: 2 tests de integración del binario (`--list-tools` y
  errores de uso/contexto con exit 2).
- No implementa: instalación global, prefijo `cabrita agent --cli`, carpeta
  aislada de modelos o `cabrita run <id>` (ISS-48), simplificación general de
  comandos (ISS-47) ni interfaz visual (ISS-49).
