//! Herramientas integradas de la CLI (ISS-44 / F5.7).
//!
//! Un comando único (`cabrita tools <modelo> --prompt ...`) expone al modelo
//! un catálogo de herramientas locales y ejecuta el bucle
//! modelo → llamada → herramienta → resultado → respuesta. Todo vive en el
//! binario: sin red, sin claves de API ni archivos de configuración externos.
//!
//! Las herramientas están confinadas al directorio de trabajo del proceso y
//! tienen topes de tamaño para que una llamada no pueda volcar un fichero
//! entero ni recorrer directorios gigantes.

use std::collections::VecDeque;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use serde_json::{json, Map, Value};

use crate::chat::{GenOptions, Sampler, TurnMetrics};
use crate::error::{Error, Result};
use crate::model::{peak_rss_bytes, rss_bytes, KvCache, OlmoeModel};
use crate::reader::{SubsFile, UkjFile};
use crate::tokenizer::{ChatMessage, Role};

/// Límite por defecto de turnos modelo→herramienta→modelo.
pub const DEFAULT_MAX_TURNS: usize = 4;
/// Límite de lectura de `leer_fichero` (bytes).
pub const MAX_READ_BYTES: usize = 16_384;
/// Lectura por defecto de `leer_fichero` (bytes).
pub const DEFAULT_READ_BYTES: usize = 8_192;
/// Límite de entradas que devuelve `listar_directorio`.
pub const MAX_LIST_ENTRIES: usize = 200;
/// Longitud máxima de una expresión de `calcular` (caracteres).
pub const MAX_EXPR_CHARS: usize = 256;

// Tokens especiales de la plantilla harmony de gpt-oss.
const H_RETURN: u32 = 200_002;
const H_CONSTRAIN: u32 = 200_003;
const H_CHANNEL: u32 = 200_005;
const H_START: u32 = 200_006;
const H_END: u32 = 200_007;
const H_MESSAGE: u32 = 200_008;
const H_CALL: u32 = 200_012;

#[derive(Debug, Clone, Serialize)]
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub parameters: Value,
}

#[derive(Debug, Clone)]
pub struct ToolRegistry {
    root: PathBuf,
    specs: Vec<ToolSpec>,
}

impl ToolRegistry {
    /// Catálogo integrado con raíz `root` (normalmente el directorio actual).
    pub fn new(root: PathBuf) -> Self {
        let root = root.canonicalize().unwrap_or(root);
        let specs = vec![
            ToolSpec {
                name: "leer_fichero",
                description: "Lee un fichero de texto local (UTF-8) dentro del directorio de trabajo. Devuelve el contenido y si se truncó.",
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "ruta": {"type": "string", "description": "Ruta relativa al directorio de trabajo"},
                        "max_bytes": {"type": "integer", "minimum": 1, "maximum": MAX_READ_BYTES, "description": "Bytes máximos a devolver (por defecto 8192)"}
                    },
                    "required": ["ruta"]
                }),
            },
            ToolSpec {
                name: "listar_directorio",
                description: "Lista ficheros y subdirectorios de una carpeta dentro del directorio de trabajo.",
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "ruta": {"type": "string", "description": "Carpeta relativa (por defecto \".\")"},
                        "limite": {"type": "integer", "minimum": 1, "maximum": MAX_LIST_ENTRIES, "description": "Máximo de entradas (por defecto 100)"}
                    }
                }),
            },
            ToolSpec {
                name: "calcular",
                description: "Evalúa una expresión aritmética con +, -, *, /, %, ^, paréntesis y funciones sqrt, abs, min, max. Los números usan punto decimal.",
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "expresion": {"type": "string", "description": "Expresión aritmética, por ejemplo (2560.98 - 1377.34) / 2560.98 * 100"}
                    },
                    "required": ["expresion"]
                }),
            },
            ToolSpec {
                name: "inspeccionar_ukj",
                description: "Inspecciona la cabecera de un modelo .ukj o de un .subs (model_id, bytes de payload, tensores, subparámetros, roles) sin verificar el payload. Ruta relativa al directorio de trabajo.",
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "ruta": {"type": "string", "description": "Ruta relativa al .ukj o .subs"}
                    },
                    "required": ["ruta"]
                }),
            },
        ];
        Self { root, specs }
    }

    pub fn specs(&self) -> &[ToolSpec] {
        &self.specs
    }

    pub fn names(&self) -> Vec<&'static str> {
        self.specs.iter().map(|s| s.name).collect()
    }

    pub fn catalog_json(&self) -> Value {
        serde_json::to_value(&self.specs).unwrap_or(Value::Null)
    }

    /// Ejecuta una herramienta por nombre. Devuelve el objeto de resultado
    /// (sin el campo `ok`, que añade el agente) o un error claro y acotado.
    pub fn call(&self, name: &str, args: &Value) -> std::result::Result<Value, String> {
        let obj = args
            .as_object()
            .ok_or_else(|| "los argumentos deben ser un objeto JSON".to_string())?;
        match name {
            "leer_fichero" => self.leer_fichero(obj),
            "listar_directorio" => self.listar_directorio(obj),
            "calcular" => self.calcular(obj),
            "inspeccionar_ukj" => self.inspeccionar_ukj(obj),
            other => Err(format!(
                "herramienta desconocida: {other:?}; disponibles: {}",
                self.names().join(", ")
            )),
        }
    }

    fn resolve_existing(&self, raw: &str) -> std::result::Result<PathBuf, String> {
        if raw.trim().is_empty() {
            return Err("la ruta está vacía".to_string());
        }
        let p = Path::new(raw);
        if p.is_absolute() {
            return Err(format!(
                "la ruta {raw:?} debe ser relativa al directorio de trabajo"
            ));
        }
        if p.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        }) {
            return Err(format!("ruta fuera del directorio de trabajo: {raw:?}"));
        }
        let joined = self.root.join(p);
        let canon = fs::canonicalize(&joined).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => format!("no existe: {raw:?}"),
            _ => format!("no se pudo resolver {raw:?}: {e}"),
        })?;
        if !canon.starts_with(&self.root) {
            return Err(format!("ruta fuera del directorio de trabajo: {raw:?}"));
        }
        Ok(canon)
    }

    fn relative(&self, path: &Path) -> String {
        path.strip_prefix(&self.root)
            .unwrap_or(path)
            .display()
            .to_string()
    }

    fn leer_fichero(&self, args: &Map<String, Value>) -> std::result::Result<Value, String> {
        let ruta = args
            .get("ruta")
            .and_then(Value::as_str)
            .ok_or_else(|| "falta el argumento 'ruta' (string)".to_string())?;
        let max_bytes = match args.get("max_bytes") {
            None | Some(Value::Null) => DEFAULT_READ_BYTES,
            Some(v) => v
                .as_u64()
                .ok_or_else(|| "'max_bytes' debe ser un entero".to_string())?
                .clamp(1, MAX_READ_BYTES as u64) as usize,
        };
        let path = self.resolve_existing(ruta)?;
        let meta = fs::metadata(&path).map_err(|e| format!("no se pudo leer {ruta:?}: {e}"))?;
        if meta.is_dir() {
            return Err(format!("{ruta:?} es un directorio; usa listar_directorio"));
        }
        if !meta.is_file() {
            return Err(format!("{ruta:?} no es un fichero regular"));
        }
        let file_size = meta.len();
        let mut file =
            fs::File::open(&path).map_err(|e| format!("no se pudo abrir {ruta:?}: {e}"))?;
        let mut buf = Vec::with_capacity(max_bytes.min(64 * 1024));
        file.by_ref()
            .take((max_bytes + 1) as u64)
            .read_to_end(&mut buf)
            .map_err(|e| format!("no se pudo leer {ruta:?}: {e}"))?;
        let truncado = buf.len() > max_bytes;
        if truncado {
            buf.truncate(max_bytes);
        }
        let contenido = match std::str::from_utf8(&buf) {
            Ok(texto) => texto.to_string(),
            // Si el corte por bytes cae dentro de un carácter multibyte, se
            // devuelve el prefijo válido anterior en lugar de rechazar un
            // fichero UTF-8 válido. Un byte inválido real sí es error.
            Err(e) if truncado && e.error_len().is_none() => {
                let valido = &buf[..e.valid_up_to()];
                std::str::from_utf8(valido)
                    .map_err(|_| format!("{ruta:?} no es texto UTF-8 válido"))?
                    .to_string()
            }
            Err(_) => return Err(format!("{ruta:?} no es texto UTF-8 válido")),
        };
        Ok(json!({
            "ruta": self.relative(&path),
            "bytes": file_size,
            "bytes_devueltos": contenido.len(),
            "truncado": truncado,
            "contenido": contenido,
        }))
    }

    fn listar_directorio(&self, args: &Map<String, Value>) -> std::result::Result<Value, String> {
        let ruta = args.get("ruta").and_then(Value::as_str).unwrap_or(".");
        let limite = match args.get("limite") {
            None | Some(Value::Null) => 100usize,
            Some(v) => v
                .as_u64()
                .ok_or_else(|| "'limite' debe ser un entero".to_string())?
                .clamp(1, MAX_LIST_ENTRIES as u64) as usize,
        };
        let path = self.resolve_existing(ruta)?;
        let meta = fs::metadata(&path).map_err(|e| format!("no se pudo leer {ruta:?}: {e}"))?;
        if !meta.is_dir() {
            return Err(format!("{ruta:?} no es un directorio"));
        }
        let mut entries: Vec<(String, &'static str, u64)> = Vec::new();
        let read = fs::read_dir(&path).map_err(|e| format!("no se pudo listar {ruta:?}: {e}"))?;
        for entry in read.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let (tipo, bytes) = match entry.metadata() {
                Ok(m) if m.is_dir() => ("directorio", 0),
                Ok(m) => ("fichero", m.len()),
                Err(_) => ("desconocido", 0),
            };
            entries.push((name, tipo, bytes));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let total = entries.len();
        let truncado = total > limite;
        entries.truncate(limite);
        let list: Vec<Value> = entries
            .into_iter()
            .map(|(nombre, tipo, bytes)| json!({"nombre": nombre, "tipo": tipo, "bytes": bytes}))
            .collect();
        Ok(json!({
            "ruta": if ruta == "." { ".".to_string() } else { self.relative(&path) },
            "total": total,
            "truncado": truncado,
            "entradas": list,
        }))
    }

    fn calcular(&self, args: &Map<String, Value>) -> std::result::Result<Value, String> {
        let expr = args
            .get("expresion")
            .and_then(Value::as_str)
            .ok_or_else(|| "falta el argumento 'expresion' (string)".to_string())?;
        let value = eval_expression(expr)?;
        Ok(json!({
            "expresion": expr.trim(),
            "resultado": value,
        }))
    }

    fn inspeccionar_ukj(&self, args: &Map<String, Value>) -> std::result::Result<Value, String> {
        let ruta = args
            .get("ruta")
            .and_then(Value::as_str)
            .ok_or_else(|| "falta el argumento 'ruta' (string)".to_string())?;
        let path = self.resolve_existing(ruta)?;
        let meta = fs::metadata(&path).map_err(|e| format!("no se pudo leer {ruta:?}: {e}"))?;
        if !meta.is_file() {
            return Err(format!("{ruta:?} no es un fichero"));
        }
        let mut head = [0u8; 4];
        let mut f = fs::File::open(&path).map_err(|e| format!("no se pudo abrir {ruta:?}: {e}"))?;
        if f.read_exact(&mut head).is_err() {
            return Err(format!(
                "{ruta:?} es demasiado pequeño para ser un .ukj o .subs"
            ));
        }
        if &head == b"SUBS" {
            let sf = SubsFile::open(&path, false, false)
                .map_err(|e| format!("no se pudo abrir el .subs {ruta:?}: {e}"))?;
            let h = &sf.header;
            let mut roles = Map::new();
            for e in &h.entries {
                let key = if e.role.is_empty() {
                    "desconocido".to_string()
                } else {
                    e.role.clone()
                };
                let n = roles.get(&key).and_then(Value::as_u64).unwrap_or(0) + 1;
                roles.insert(key, json!(n));
            }
            return Ok(json!({
                "tipo": "subs",
                "ruta": self.relative(&path),
                "bytes": meta.len(),
                "format": h.format,
                "version": h.version,
                "model_id": h.model_id,
                "payload_bytes": sf.container.payload_len,
                "entries": h.entries.len(),
                "roles": roles,
                "execution": h.execution,
                "cabecera_ukj_embebida": h.ukj_header.is_some(),
            }));
        }
        if &head != b"UKJ1" {
            return Err(format!(
                "{ruta:?} no es un .ukj ni un .subs (magic desconocido)"
            ));
        }
        let ukj = UkjFile::open(&path, false, false)
            .map_err(|e| format!("no se pudo abrir el .ukj {ruta:?}: {e}"))?;
        let h = &ukj.header;
        let subparameters: usize = h.tensors.iter().map(|t| t.subs.len()).sum();
        Ok(json!({
            "tipo": "ukj",
            "ruta": self.relative(&path),
            "bytes": meta.len(),
            "format": h.format,
            "version": h.version,
            "model_id": h.model.id,
            "payload_bytes": ukj.container.payload_len,
            "tensors": h.tensors.len(),
            "subparameters": subparameters,
            "routes": h.routes.len(),
            "densities": h.densities.allowed.len(),
            "operators": h.operators.len(),
            "worlds": h.worlds.len(),
            "manifiesto_arquitectura": h.architecture.is_some(),
        }))
    }
}

// ---------------------------------------------------------------------------
// Calculadora aritmética sin eval ni dependencias externas.
// ---------------------------------------------------------------------------

struct ExprParser<'a> {
    chars: Vec<char>,
    pos: usize,
    original: &'a str,
}

impl<'a> ExprParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            chars: src.chars().collect(),
            pos: 0,
            original: src,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.chars.len() && self.chars[self.pos].is_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<char> {
        self.skip_ws();
        self.chars.get(self.pos).copied()
    }

    fn err(&self, msg: impl Into<String>) -> String {
        format!(
            "expresión inválida en la posición {}: {}",
            self.pos + 1,
            msg.into()
        )
    }

    fn parse_expr(&mut self) -> std::result::Result<f64, String> {
        let mut v = self.parse_term()?;
        loop {
            match self.peek() {
                Some('+') => {
                    self.pos += 1;
                    v = finite(v + self.parse_term()?, self.original)?;
                }
                Some('-') => {
                    self.pos += 1;
                    v = finite(v - self.parse_term()?, self.original)?;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn parse_term(&mut self) -> std::result::Result<f64, String> {
        let mut v = self.parse_unary()?;
        loop {
            match self.peek() {
                Some('*') => {
                    self.pos += 1;
                    v = finite(v * self.parse_unary()?, self.original)?;
                }
                Some('/') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0.0 {
                        return Err("división por cero".to_string());
                    }
                    v = finite(v / rhs, self.original)?;
                }
                Some('%') => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0.0 {
                        return Err("módulo por cero".to_string());
                    }
                    v = finite(v % rhs, self.original)?;
                }
                _ => break,
            }
        }
        Ok(v)
    }

    fn parse_unary(&mut self) -> std::result::Result<f64, String> {
        match self.peek() {
            Some('+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some('-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> std::result::Result<f64, String> {
        let base = self.parse_primary()?;
        if self.peek() == Some('^') {
            self.pos += 1;
            let exp = self.parse_unary()?;
            return finite(base.powf(exp), self.original);
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> std::result::Result<f64, String> {
        match self.peek() {
            Some('(') => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if self.peek() != Some(')') {
                    return Err(self.err("falta cerrar ')'"));
                }
                self.pos += 1;
                Ok(v)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => self.parse_number(),
            Some(c) if c.is_ascii_alphabetic() => {
                let start = self.pos;
                while self.pos < self.chars.len() && self.chars[self.pos].is_ascii_alphabetic() {
                    self.pos += 1;
                }
                let name: String = self.chars[start..self.pos].iter().collect();
                if self.peek() != Some('(') {
                    return Err(self.err(format!("se esperaba '(' tras la función {name}")));
                }
                self.pos += 1;
                let mut args = Vec::new();
                if self.peek() != Some(')') {
                    loop {
                        args.push(self.parse_expr()?);
                        if self.peek() == Some(',') {
                            self.pos += 1;
                            continue;
                        }
                        break;
                    }
                }
                if self.peek() != Some(')') {
                    return Err(self.err("falta cerrar ')' en la función"));
                }
                self.pos += 1;
                match (name.as_str(), args.as_slice()) {
                    ("sqrt", [x]) => {
                        if *x < 0.0 {
                            return Err("sqrt de un número negativo".to_string());
                        }
                        finite(x.sqrt(), self.original)
                    }
                    ("abs", [x]) => Ok(x.abs()),
                    ("min", [a, b]) => Ok(a.min(*b)),
                    ("max", [a, b]) => Ok(a.max(*b)),
                    _ => Err(format!(
                        "función desconocida o con aridad incorrecta: {name}({} args); usa sqrt(x), abs(x), min(a,b), max(a,b)",
                        args.len()
                    )),
                }
            }
            Some(c) => Err(self.err(format!("carácter inesperado {c:?}"))),
            None => Err(self.err("se esperaba un número o '('")),
        }
    }

    fn parse_number(&mut self) -> std::result::Result<f64, String> {
        let start = self.pos;
        let mut dots = 0usize;
        while self.pos < self.chars.len() {
            let c = self.chars[self.pos];
            if c.is_ascii_digit() {
                self.pos += 1;
            } else if c == '.' {
                dots += 1;
                self.pos += 1;
            } else {
                break;
            }
        }
        let text: String = self.chars[start..self.pos].iter().collect();
        if dots > 1 || text == "." {
            return Err(self.err(format!("número inválido {text:?}")));
        }
        let v: f64 = text
            .parse()
            .map_err(|_| self.err(format!("número inválido {text:?}")))?;
        finite(v, self.original)
    }
}

fn finite(v: f64, expr: &str) -> std::result::Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("el resultado de {expr:?} no es un número finito"))
    }
}

/// Evalúa una expresión aritmética acotada en longitud y sin identificadores
/// libres. Es la herramienta `calcular`.
pub fn eval_expression(src: &str) -> std::result::Result<f64, String> {
    let trimmed = src.trim();
    if trimmed.is_empty() {
        return Err("la expresión está vacía".to_string());
    }
    if trimmed.chars().count() > MAX_EXPR_CHARS {
        return Err(format!("la expresión supera {MAX_EXPR_CHARS} caracteres"));
    }
    let mut parser = ExprParser::new(trimmed);
    let v = parser.parse_expr()?;
    if parser.peek().is_some() {
        let c = parser.peek().unwrap();
        return Err(parser.err(format!("sobra el carácter {c:?}")));
    }
    Ok(v)
}

// ---------------------------------------------------------------------------
// Motor de generación y protocolos de herramienta.
// ---------------------------------------------------------------------------

pub struct RawGeneration {
    pub tokens: Vec<u32>,
    pub metrics: TurnMetrics,
}

/// Interfaz mínima que necesita el bucle de herramientas del motor. El motor
/// real usa el `OlmoeModel`; las pruebas usan motores guionizados.
pub trait Engine {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;
    fn eos(&self) -> u32;
    fn is_harmony(&self) -> bool;
    fn build_tags_prompt(&self, system: Option<&str>, messages: &[ChatMessage]) -> Vec<u32>;
    fn generate(&mut self, prompt: &[u32], opts: &GenOptions, ctx: usize) -> Result<RawGeneration>;
}

pub struct ModelEngine {
    pub model: OlmoeModel,
}

impl ModelEngine {
    pub fn new(model: OlmoeModel) -> Self {
        Self { model }
    }
}

impl Engine for ModelEngine {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.model.tokenizer.encode(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.model.tokenizer.decode(ids)
    }

    fn eos(&self) -> u32 {
        self.model.tokenizer.eos()
    }

    fn is_harmony(&self) -> bool {
        self.model.tokenizer.is_harmony()
    }

    fn build_tags_prompt(&self, system: Option<&str>, messages: &[ChatMessage]) -> Vec<u32> {
        self.model.tokenizer.build_prompt(system, messages, true)
    }

    fn generate(&mut self, prompt: &[u32], opts: &GenOptions, ctx: usize) -> Result<RawGeneration> {
        let model = &mut self.model;
        let cfg = model.config().clone();
        let capacity = ctx.min(cfg.context).max(8);
        if prompt.len() >= capacity {
            return Err(Error::new(format!(
                "el prompt ocupa {} tokens y el contexto es {}; usa --ctx mayor",
                prompt.len(),
                capacity
            )));
        }
        let mut cache = KvCache::new(cfg.layers, cfg.kv_heads, cfg.head_dim, capacity);
        let start = Instant::now();
        let mut logits = model.forward_tokens(prompt, &mut cache)?;
        let prefill_ms = start.elapsed().as_secs_f64() * 1000.0;
        let budget = opts.max_tokens.min(capacity.saturating_sub(prompt.len()));
        if budget == 0 {
            return Err(Error::new(format!(
                "no cabe ni un token generado en el contexto {capacity}; usa --ctx mayor"
            )));
        }
        let mut sampler = Sampler::new(opts);
        let harmony = model.tokenizer.is_harmony();
        let eos = model.tokenizer.eos();
        let mut tokens = Vec::with_capacity(budget);
        let mut decode_s = 0.0f64;
        let mut ttft_ms = 0.0f64;
        let mut stop = "max_tokens".to_string();
        for i in 0..budget {
            let token = sampler.sample(&logits);
            if i == 0 {
                ttft_ms = start.elapsed().as_secs_f64() * 1000.0;
            }
            tokens.push(token);
            if token == eos {
                stop = "eos".to_string();
                break;
            }
            if harmony && token == H_CALL {
                stop = "tool_call".to_string();
                break;
            }
            if i + 1 == budget {
                stop = if budget < opts.max_tokens {
                    "context".to_string()
                } else {
                    "max_tokens".to_string()
                };
                break;
            }
            let t = Instant::now();
            logits = model.forward_token(token, &mut cache)?;
            decode_s += t.elapsed().as_secs_f64();
        }
        let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
        let generated = tokens.len();
        let tokens_per_s = if decode_s > 0.0 {
            generated as f64 / decode_s
        } else {
            0.0
        };
        let total_tokens_per_s = if latency_ms > 0.0 {
            generated as f64 / (latency_ms / 1000.0)
        } else {
            0.0
        };
        let metrics = TurnMetrics {
            density: model.density().to_string(),
            prompt_tokens: prompt.len(),
            generated_tokens: generated,
            prefill_ms,
            decode_ms: decode_s * 1000.0,
            ttft_ms,
            latency_ms,
            tokens_per_s,
            total_tokens_per_s,
            rss_mb: rss_bytes() as f64 / 1e6,
            peak_rss_mb: peak_rss_bytes() as f64 / 1e6,
            kv_cache_mb: cache.bytes() as f64 / (1024.0 * 1024.0),
            ctx_used: prompt.len() + generated,
            ctx_capacity: capacity,
            stop,
        };
        Ok(RawGeneration { tokens, metrics })
    }
}

#[derive(Debug, Clone)]
pub struct ToolRunConfig {
    pub max_turns: usize,
    pub gen: GenOptions,
    pub ctx: usize,
    pub system: Option<String>,
}

impl Default for ToolRunConfig {
    fn default() -> Self {
        Self {
            max_turns: DEFAULT_MAX_TURNS,
            gen: GenOptions {
                max_tokens: 384,
                temperature: 0.0,
                top_k: 40,
                top_p: 0.9,
                repetition_penalty: 1.0,
                seed: 42,
                stream: false,
            },
            ctx: 1024,
            system: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolEvent {
    pub turn: usize,
    pub tool: String,
    pub args: Value,
    pub ok: bool,
    pub result: Value,
    pub duration_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ToolRun {
    pub response: String,
    pub wire: &'static str,
    pub turns: usize,
    pub events: Vec<ToolEvent>,
    pub metrics: Vec<TurnMetrics>,
    pub total_ms: f64,
}

fn envelope(payload: Value) -> Value {
    let mut map = Map::new();
    map.insert("ok".to_string(), Value::Bool(true));
    match payload {
        Value::Object(obj) => {
            for (k, v) in obj {
                map.insert(k, v);
            }
        }
        other => {
            map.insert("resultado".to_string(), other);
        }
    }
    Value::Object(map)
}

fn error_envelope(message: String) -> Value {
    json!({"ok": false, "error": message})
}

fn execute_tool(
    registry: &ToolRegistry,
    turn: usize,
    name: &str,
    args: &Value,
    events: &mut Vec<ToolEvent>,
    on_event: &mut dyn FnMut(&ToolEvent),
) -> Value {
    let started = Instant::now();
    let result = match registry.call(name, args) {
        Ok(payload) => envelope(payload),
        Err(message) => error_envelope(message),
    };
    let ok = result.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let event = ToolEvent {
        turn,
        tool: name.to_string(),
        args: args.clone(),
        ok,
        result: result.clone(),
        duration_ms: started.elapsed().as_secs_f64() * 1000.0,
    };
    events.push(event.clone());
    on_event(&event);
    result
}

fn record_bad_call(
    turn: usize,
    name: &str,
    raw_args: &str,
    message: String,
    events: &mut Vec<ToolEvent>,
    on_event: &mut dyn FnMut(&ToolEvent),
) -> Value {
    let result = error_envelope(message);
    let event = ToolEvent {
        turn,
        tool: name.to_string(),
        args: json!({"raw": raw_args}),
        ok: false,
        result: result.clone(),
        duration_ms: 0.0,
    };
    events.push(event.clone());
    on_event(&event);
    result
}

fn tool_catalog_compact(registry: &ToolRegistry) -> String {
    let mut out = String::new();
    for spec in registry.specs() {
        out.push_str(&format!(
            "- {}: {}\n  parámetros: {}\n",
            spec.name,
            spec.description,
            serde_json::to_string(&spec.parameters).unwrap_or_else(|_| "{}".to_string())
        ));
    }
    out
}

fn generic_system_prompt(registry: &ToolRegistry, extra: Option<&str>) -> String {
    let mut s = String::new();
    if let Some(extra) = extra {
        if !extra.trim().is_empty() {
            s.push_str(extra.trim());
            s.push_str("\n\n");
        }
    }
    s.push_str(
        "Eres un asistente local con herramientas integradas. Responde en el idioma del usuario.\n\
Para usar una herramienta responde SOLO con un objeto JSON de una línea, sin texto alrededor ni bloques de código:\n\
{\"tool\":\"<nombre>\",\"args\":{...}}\n\
Cuando recibas \"Resultado de la herramienta ...\", usa ese resultado para responder al usuario en texto normal.\n\
Si no necesitas ninguna herramienta, responde directamente en texto normal.\n\n\
Herramientas disponibles:\n",
    );
    s.push_str(&tool_catalog_compact(registry));
    s
}

fn harmony_system_text(extra: Option<&str>) -> String {
    match extra {
        Some(extra) if !extra.trim().is_empty() => format!(
            "{}\n\nEres un asistente local con herramientas integradas. Responde en el idioma del usuario.",
            extra.trim()
        ),
        _ => "Eres un asistente local con herramientas integradas. Responde en el idioma del usuario."
            .to_string(),
    }
}

fn harmony_developer_text(registry: &ToolRegistry) -> String {
    let mut s = String::from(
        "# Tools\n\
namespace functions contiene estas herramientas locales:\n",
    );
    for spec in registry.specs() {
        s.push_str(&format!(
            "- functions.{}: {}\n  parameters: {}\n",
            spec.name,
            spec.description,
            serde_json::to_string(&spec.parameters).unwrap_or_else(|_| "{}".to_string())
        ));
    }
    s.push_str(
        "\nPara llamar a una herramienta usa el canal commentary con destinatario to=functions.<nombre> y argumentos JSON válidos. \
Tras recibir el resultado de la herramienta, responde al usuario en el canal final.",
    );
    s
}

fn push_harmony_text(
    tokens: &mut Vec<u32>,
    encode: &dyn Fn(&str) -> Vec<u32>,
    role: &str,
    text: &str,
) {
    tokens.push(H_START);
    tokens.extend(encode(role));
    tokens.push(H_MESSAGE);
    tokens.extend(encode(text));
    tokens.push(H_END);
}

fn harmony_initial_transcript(
    engine: &dyn Engine,
    registry: &ToolRegistry,
    system: Option<&str>,
    prompt: &str,
) -> Vec<u32> {
    let mut tokens = Vec::new();
    push_harmony_text(
        &mut tokens,
        &|t| engine.encode(t),
        "system",
        &harmony_system_text(system),
    );
    push_harmony_text(
        &mut tokens,
        &|t| engine.encode(t),
        "developer",
        &harmony_developer_text(registry),
    );
    push_harmony_text(&mut tokens, &|t| engine.encode(t), "user", prompt);
    tokens
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarmonyTerminator {
    End,
    Call,
    Return,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarmonyMessage {
    pub channel: String,
    pub recipient: Option<String>,
    pub content: String,
    pub terminator: HarmonyTerminator,
}

/// Extrae los mensajes de una salida harmony a partir de sus ids de token.
/// Un mensaje empieza en `<|channel|>` y puede venir precedido por
/// `<|start|>assistant`; el contenido termina en `<|end|>`, `<|call|>` o
/// `<|return|>`.
pub fn parse_harmony_messages(
    ids: &[u32],
    decode: &dyn Fn(&[u32]) -> String,
) -> Vec<HarmonyMessage> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] != H_CHANNEL {
            i += 1;
            continue;
        }
        i += 1;
        // La cabecera del mensaje puede llevar `to=functions.<nombre>` y, en
        // algunas salidas reales de gpt-oss, un segundo `<|channel|>` antes de
        // `<|message|>` (p. ej. `commentary to=functions.x<|channel|>analysis
        // code<|message|>`). Se recogen todos los segmentos separados por
        // espacio para no pegar el nombre de la herramienta a la palabra
        // siguiente.
        let mut segments: Vec<String> = Vec::new();
        let mut seg_start = i;
        while i < ids.len()
            && !matches!(
                ids[i],
                H_MESSAGE | H_END | H_CALL | H_RETURN | H_START | H_CONSTRAIN
            )
            && ids[i] != H_CHANNEL
        {
            i += 1;
        }
        segments.push(decode(&ids[seg_start..i]));
        while i < ids.len() && ids[i] == H_CHANNEL {
            i += 1;
            seg_start = i;
            while i < ids.len()
                && !matches!(
                    ids[i],
                    H_MESSAGE | H_END | H_CALL | H_RETURN | H_START | H_CONSTRAIN
                )
                && ids[i] != H_CHANNEL
            {
                i += 1;
            }
            segments.push(decode(&ids[seg_start..i]));
        }
        let header = segments.join(" ");
        // Salta el bloque opcional `<|constrain|>json...` hasta `<|message|>`.
        while i < ids.len() && !matches!(ids[i], H_MESSAGE | H_END | H_CALL | H_RETURN | H_START) {
            i += 1;
        }
        let (channel, recipient) = parse_harmony_header(&header);
        if i >= ids.len() || ids[i] != H_MESSAGE {
            let terminator = match ids.get(i) {
                Some(&H_CALL) => HarmonyTerminator::Call,
                Some(&H_RETURN) => HarmonyTerminator::Return,
                _ => HarmonyTerminator::End,
            };
            out.push(HarmonyMessage {
                channel,
                recipient,
                content: String::new(),
                terminator,
            });
            if matches!(
                terminator,
                HarmonyTerminator::Call | HarmonyTerminator::Return
            ) {
                break;
            }
            i += 1;
            continue;
        }
        i += 1; // salta <|message|>
        let content_start = i;
        while i < ids.len() && !matches!(ids[i], H_END | H_CALL | H_RETURN | H_START) {
            i += 1;
        }
        let content = decode(&ids[content_start..i]);
        let terminator = match ids.get(i) {
            Some(&H_CALL) => HarmonyTerminator::Call,
            Some(&H_RETURN) => HarmonyTerminator::Return,
            _ => HarmonyTerminator::End,
        };
        out.push(HarmonyMessage {
            channel,
            recipient,
            content,
            terminator,
        });
        if matches!(
            terminator,
            HarmonyTerminator::Call | HarmonyTerminator::Return
        ) {
            break;
        }
        i += 1;
    }
    out
}

fn parse_harmony_header(header: &str) -> (String, Option<String>) {
    let channel = header.split_whitespace().next().unwrap_or("").to_string();
    let mut recipient = None;
    for marker in ["to=", "recipient="] {
        if let Some(after) = header.split(marker).nth(1) {
            let end = after
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
                .unwrap_or(after.len());
            let value = &after[..end];
            if !value.is_empty() {
                recipient = Some(value.to_string());
                break;
            }
        }
    }
    (channel, recipient)
}

#[derive(Debug, PartialEq)]
pub enum ParsedToolCall {
    Call { name: String, args: Value },
    Text,
    Malformed(String),
}

/// Busca un objeto JSON `{"tool": ...}` en la respuesta de un modelo con
/// etiquetas (OLMoE). Tolera texto o vallas Markdown alrededor.
pub fn parse_tool_call_text(text: &str) -> ParsedToolCall {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return ParsedToolCall::Text;
    }
    let looks_like_call = trimmed.contains("\"tool\"") || trimmed.contains("\"herramienta\"");
    let bytes = trimmed.as_bytes();
    for (start, &b) in bytes.iter().enumerate() {
        if b != b'{' {
            continue;
        }
        if let Some(end) = balanced_object_end(trimmed, start) {
            let slice = &trimmed[start..=end];
            if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(slice) {
                let name = obj
                    .get("tool")
                    .or_else(|| obj.get("herramienta"))
                    .and_then(Value::as_str);
                if let Some(name) = name {
                    let args = obj.get("args").cloned().unwrap_or_else(|| json!({}));
                    if !args.is_object() {
                        return ParsedToolCall::Malformed(
                            "'args' debe ser un objeto JSON".to_string(),
                        );
                    }
                    return ParsedToolCall::Call {
                        name: name.to_string(),
                        args,
                    };
                }
            }
        }
    }
    if looks_like_call && trimmed.contains('{') {
        return ParsedToolCall::Malformed(
            "se detectó una llamada a herramienta pero el JSON no es válido".to_string(),
        );
    }
    ParsedToolCall::Text
}

fn balanced_object_end(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Ejecuta el bucle completo modelo → herramientas → modelo. La respuesta
/// final es texto; los eventos y métricas quedan en `ToolRun`.
pub fn run_tool_agent<E: Engine>(
    engine: &mut E,
    registry: &ToolRegistry,
    prompt: &str,
    cfg: &ToolRunConfig,
    on_event: &mut dyn FnMut(&ToolEvent),
) -> Result<ToolRun> {
    if prompt.trim().is_empty() {
        return Err(Error::new("el prompt está vacío"));
    }
    if cfg.max_turns == 0 {
        return Err(Error::new("--max-turns debe ser al menos 1"));
    }
    if engine.is_harmony() {
        run_harmony(engine, registry, prompt, cfg, on_event)
    } else {
        run_tags(engine, registry, prompt, cfg, on_event)
    }
}

fn run_harmony<E: Engine>(
    engine: &mut E,
    registry: &ToolRegistry,
    prompt: &str,
    cfg: &ToolRunConfig,
    on_event: &mut dyn FnMut(&ToolEvent),
) -> Result<ToolRun> {
    let started = Instant::now();
    let mut transcript =
        harmony_initial_transcript(engine, registry, cfg.system.as_deref(), prompt);
    let mut events = Vec::new();
    let mut metrics = Vec::new();
    for turn in 1..=cfg.max_turns {
        let mut turn_prompt = transcript.clone();
        turn_prompt.push(H_START);
        turn_prompt.extend(engine.encode("assistant"));
        let gen = engine.generate(&turn_prompt, &cfg.gen, cfg.ctx)?;
        metrics.push(gen.metrics);
        let messages = parse_harmony_messages(&gen.tokens, &|ids| engine.decode(ids));
        let mut calls: Vec<(String, String)> = Vec::new();
        let mut final_text = String::new();
        for m in &messages {
            if m.channel == "final" {
                final_text.push_str(&m.content);
            }
            if m.channel != "final" {
                if let Some(rec) = &m.recipient {
                    if let Some(name) = rec.strip_prefix("functions.") {
                        calls.push((name.to_string(), m.content.clone()));
                    }
                }
            }
        }
        if calls.is_empty() {
            if final_text.trim().is_empty() {
                if messages.is_empty() {
                    let raw = engine.decode(&gen.tokens);
                    if !raw.trim().is_empty() {
                        return Ok(ToolRun {
                            response: raw.trim().to_string(),
                            wire: "harmony",
                            turns: turn,
                            events,
                            metrics,
                            total_ms: started.elapsed().as_secs_f64() * 1000.0,
                        });
                    }
                }
                return Err(Error::new(
                    "respuesta harmony sin canal final ni llamada a herramienta (sube --max-tokens)",
                ));
            }
            return Ok(ToolRun {
                response: final_text.trim().to_string(),
                wire: "harmony",
                turns: turn,
                events,
                metrics,
                total_ms: started.elapsed().as_secs_f64() * 1000.0,
            });
        }
        transcript.extend_from_slice(&gen.tokens);
        for (name, raw_args) in calls {
            let result = if raw_args.trim().is_empty() {
                execute_tool(registry, turn, &name, &json!({}), &mut events, on_event)
            } else {
                match serde_json::from_str::<Value>(raw_args.trim()) {
                    Ok(Value::Object(obj)) => execute_tool(
                        registry,
                        turn,
                        &name,
                        &Value::Object(obj),
                        &mut events,
                        on_event,
                    ),
                    Ok(_) => record_bad_call(
                        turn,
                        &name,
                        &raw_args,
                        "los argumentos deben ser un objeto JSON".to_string(),
                        &mut events,
                        on_event,
                    ),
                    Err(e) => record_bad_call(
                        turn,
                        &name,
                        &raw_args,
                        format!("argumentos JSON inválidos: {e}"),
                        &mut events,
                        on_event,
                    ),
                }
            };
            transcript.push(H_START);
            transcript.extend(engine.encode(&format!("functions.{name}")));
            transcript.push(H_CHANNEL);
            transcript.extend(engine.encode("commentary"));
            transcript.push(H_MESSAGE);
            transcript.extend(
                engine.encode(&serde_json::to_string(&result).unwrap_or_else(|_| "{}".to_string())),
            );
            transcript.push(H_END);
        }
    }
    Err(max_turns_error(cfg.max_turns, &events))
}

fn run_tags<E: Engine>(
    engine: &mut E,
    registry: &ToolRegistry,
    prompt: &str,
    cfg: &ToolRunConfig,
    on_event: &mut dyn FnMut(&ToolEvent),
) -> Result<ToolRun> {
    let started = Instant::now();
    let system = generic_system_prompt(registry, cfg.system.as_deref());
    let mut messages = vec![ChatMessage {
        role: Role::User,
        content: prompt.to_string(),
    }];
    let mut events = Vec::new();
    let mut metrics = Vec::new();
    for turn in 1..=cfg.max_turns {
        let prompt_ids = engine.build_tags_prompt(Some(&system), &messages);
        let gen = engine.generate(&prompt_ids, &cfg.gen, cfg.ctx)?;
        metrics.push(gen.metrics);
        let text = engine.decode(&gen.tokens);
        let trimmed = text.trim();
        match parse_tool_call_text(trimmed) {
            ParsedToolCall::Call { name, args } => {
                let result = execute_tool(registry, turn, &name, &args, &mut events, on_event);
                messages.push(ChatMessage {
                    role: Role::Assistant,
                    content: trimmed.to_string(),
                });
                messages.push(ChatMessage {
                    role: Role::User,
                    content: format!(
                        "Resultado de la herramienta {name}:\n{}\nResponde al usuario usando este resultado o llama a otra herramienta si hace falta.",
                        serde_json::to_string(&result).unwrap_or_else(|_| "{}".to_string())
                    ),
                });
            }
            ParsedToolCall::Malformed(err) => {
                return Err(Error::new(format!(
                    "el modelo emitió una llamada a herramienta mal formada: {err}"
                )));
            }
            ParsedToolCall::Text => {
                if trimmed.is_empty() {
                    return Err(Error::new("el modelo devolvió una respuesta vacía"));
                }
                return Ok(ToolRun {
                    response: trimmed.to_string(),
                    wire: "tags",
                    turns: turn,
                    events,
                    metrics,
                    total_ms: started.elapsed().as_secs_f64() * 1000.0,
                });
            }
        }
    }
    Err(max_turns_error(cfg.max_turns, &events))
}

fn max_turns_error(max_turns: usize, events: &[ToolEvent]) -> Error {
    let calls: Vec<String> = events
        .iter()
        .map(|e| {
            let state = if e.ok { "ok" } else { "error" };
            format!("{}({state})", e.tool)
        })
        .collect();
    Error::new(format!(
        "límite de {max_turns} turnos alcanzado sin respuesta final (sube --max-turns); llamadas: [{}]",
        calls.join(", ")
    ))
}

/// Utilidad para la CLI: imprime el catálogo de herramientas en texto legible.
pub fn format_tool_catalog(registry: &ToolRegistry) -> String {
    let mut out = String::new();
    for spec in registry.specs() {
        out.push_str(&format!(
            "{}\n  {}\n  args: {}\n",
            spec.name, spec.description, spec.parameters
        ));
    }
    out
}

/// Cola de respuestas para los motores de prueba.
#[derive(Debug, Default)]
pub struct ScriptedQueue {
    responses: VecDeque<Vec<u32>>,
}

impl ScriptedQueue {
    pub fn push(&mut self, tokens: Vec<u32>) {
        self.responses.push_back(tokens);
    }

    pub fn next(&mut self) -> Option<Vec<u32>> {
        self.responses.pop_front()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn dummy_metrics() -> TurnMetrics {
        TurnMetrics {
            density: "test".to_string(),
            prompt_tokens: 1,
            generated_tokens: 1,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            ttft_ms: 0.0,
            latency_ms: 0.0,
            tokens_per_s: 0.0,
            total_tokens_per_s: 0.0,
            rss_mb: 0.0,
            peak_rss_mb: 0.0,
            kv_cache_mb: 0.0,
            ctx_used: 1,
            ctx_capacity: 16,
            stop: "test".to_string(),
        }
    }

    fn registry_with_files() -> (tempfile::TempDir, ToolRegistry) {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("hola.txt"), "hola desde cabrita\n").unwrap();
        fs::write(dir.path().join("grande.txt"), "x".repeat(20_000)).unwrap();
        fs::write(dir.path().join("binario.dat"), [0xff, 0xfe, 0xfd]).unwrap();
        fs::create_dir(dir.path().join("sub")).unwrap();
        fs::write(dir.path().join("sub/a.txt"), "a").unwrap();
        let registry = ToolRegistry::new(dir.path().to_path_buf());
        (dir, registry)
    }

    #[test]
    fn catalogo_expone_cuatro_herramientas_con_esquema() {
        let (_dir, reg) = registry_with_files();
        let names = reg.names();
        assert_eq!(
            names,
            vec![
                "leer_fichero",
                "listar_directorio",
                "calcular",
                "inspeccionar_ukj"
            ]
        );
        let catalog = reg.catalog_json();
        let arr = catalog.as_array().unwrap();
        assert_eq!(arr.len(), 4);
        for spec in arr {
            assert!(spec["name"].is_string());
            assert!(spec["description"].is_string());
            assert_eq!(spec["parameters"]["type"], "object");
        }
    }

    #[test]
    fn leer_fichero_lectura_truncado_y_errores_claros() {
        let (_dir, reg) = registry_with_files();
        let out = reg
            .call("leer_fichero", &json!({"ruta": "hola.txt"}))
            .unwrap();
        assert_eq!(out["contenido"], "hola desde cabrita\n");
        assert_eq!(out["bytes"], 19);
        assert_eq!(out["truncado"], false);

        let trunc = reg
            .call("leer_fichero", &json!({"ruta": "hola.txt", "max_bytes": 4}))
            .unwrap();
        assert_eq!(trunc["contenido"], "hola");
        assert_eq!(trunc["truncado"], true);

        let err = reg
            .call("leer_fichero", &json!({"ruta": "no-existe.txt"}))
            .unwrap_err();
        assert!(err.contains("no existe"), "{err}");

        let dir_err = reg
            .call("leer_fichero", &json!({"ruta": "sub"}))
            .unwrap_err();
        assert!(dir_err.contains("directorio"), "{dir_err}");

        let bin_err = reg
            .call("leer_fichero", &json!({"ruta": "binario.dat"}))
            .unwrap_err();
        assert!(bin_err.contains("UTF-8"), "{bin_err}");

        let escape = reg
            .call("leer_fichero", &json!({"ruta": "../fuera.txt"}))
            .unwrap_err();
        assert!(escape.contains("fuera del directorio"), "{escape}");

        let abs_path = std::env::temp_dir().join("cabrita-fuera-del-cwd.txt");
        let abs = reg
            .call(
                "leer_fichero",
                &json!({"ruta": abs_path.display().to_string()}),
            )
            .unwrap_err();
        assert!(abs.contains("relativa"), "{abs}");

        let missing_arg = reg.call("leer_fichero", &json!({})).unwrap_err();
        assert!(missing_arg.contains("ruta"), "{missing_arg}");

        let unknown = reg.call("inventada", &json!({})).unwrap_err();
        assert!(unknown.contains("desconocida"), "{unknown}");
    }

    #[test]
    fn leer_fichero_trunca_utf8_en_limite_de_caracter() {
        let (dir, reg) = registry_with_files();
        let texto = "aéíóú ñ — café\n";
        fs::write(dir.path().join("utf8.txt"), texto).unwrap();
        for max_bytes in 1..=texto.len() {
            let out = reg
                .call(
                    "leer_fichero",
                    &json!({"ruta": "utf8.txt", "max_bytes": max_bytes}),
                )
                .unwrap_or_else(|e| panic!("max_bytes={max_bytes}: {e}"));
            let contenido = out["contenido"].as_str().unwrap();
            assert!(
                texto.starts_with(contenido),
                "max_bytes={max_bytes}: {contenido:?}"
            );
            assert!(contenido.len() <= max_bytes, "max_bytes={max_bytes}");
            assert_eq!(out["bytes"].as_u64(), Some(texto.len() as u64));
            assert_eq!(
                out["bytes_devueltos"].as_u64(),
                Some(contenido.len() as u64)
            );
            assert_eq!(out["truncado"].as_bool(), Some(max_bytes < texto.len()));
        }

        let dos = reg
            .call("leer_fichero", &json!({"ruta": "utf8.txt", "max_bytes": 2}))
            .unwrap();
        assert_eq!(dos["contenido"], "a");
        assert_eq!(dos["bytes_devueltos"].as_u64(), Some(1));
        assert_eq!(dos["truncado"], true);

        let cuatro = reg
            .call("leer_fichero", &json!({"ruta": "utf8.txt", "max_bytes": 4}))
            .unwrap();
        assert_eq!(cuatro["contenido"], "aé");
        assert_eq!(cuatro["bytes_devueltos"].as_u64(), Some(3));
        assert_eq!(cuatro["truncado"], true);

        fs::write(dir.path().join("invalido.dat"), [b'a', 0xff, b'b']).unwrap();
        let err = reg
            .call(
                "leer_fichero",
                &json!({"ruta": "invalido.dat", "max_bytes": 2}),
            )
            .unwrap_err();
        assert!(err.contains("UTF-8"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn leer_fichero_rechaza_symlink_que_escapa() {
        let (dir, reg) = registry_with_files();
        let outside = tempfile::tempdir().unwrap();
        fs::write(outside.path().join("secreto.txt"), "no").unwrap();
        std::os::unix::fs::symlink(
            outside.path().join("secreto.txt"),
            dir.path().join("enlace.txt"),
        )
        .unwrap();
        let err = reg
            .call("leer_fichero", &json!({"ruta": "enlace.txt"}))
            .unwrap_err();
        assert!(err.contains("fuera del directorio"), "{err}");
    }

    #[test]
    fn listar_directorio_orden_y_limite() {
        let (_dir, reg) = registry_with_files();
        let out = reg.call("listar_directorio", &json!({})).unwrap();
        assert_eq!(out["total"], 4);
        let names: Vec<&str> = out["entradas"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["nombre"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec!["binario.dat", "grande.txt", "hola.txt", "sub"]);

        let limited = reg
            .call("listar_directorio", &json!({"ruta": ".", "limite": 2}))
            .unwrap();
        assert_eq!(limited["truncado"], true);
        assert_eq!(limited["entradas"].as_array().unwrap().len(), 2);

        let sub = reg
            .call("listar_directorio", &json!({"ruta": "sub"}))
            .unwrap();
        assert_eq!(sub["entradas"][0]["nombre"], "a.txt");

        let err = reg
            .call("listar_directorio", &json!({"ruta": "hola.txt"}))
            .unwrap_err();
        assert!(err.contains("no es un directorio"), "{err}");
    }

    #[test]
    fn calcular_respeta_precedencia_y_rechaza_basura() {
        let (_dir, reg) = registry_with_files();
        let cases = [
            ("2+2*3", 8.0),
            ("(2+3)*4", 20.0),
            ("2^3^2", 512.0),
            ("-3 + 5", 2.0),
            ("10 / 4", 2.5),
            ("10 % 3", 1.0),
            ("sqrt(16) + max(2, 5) - min(1, 0) + abs(-2)", 11.0),
            ("0.1 + 0.2", 0.30000000000000004),
        ];
        for (expr, expected) in cases {
            let out = reg.call("calcular", &json!({"expresion": expr})).unwrap();
            let got = out["resultado"].as_f64().unwrap();
            assert!(
                (got - expected).abs() < 1e-12,
                "{expr}: {got} vs {expected}"
            );
        }
        for bad in ["1/0", "2+", "sqrt(-1)", "foo(1)", "1..2", "1 2", "", "abc"] {
            assert!(
                reg.call("calcular", &json!({"expresion": bad})).is_err(),
                "{bad:?} debía fallar"
            );
        }
        let too_long = "1+".repeat(200);
        assert!(eval_expression(&too_long).unwrap_err().contains("256"));
        assert!(eval_expression("2^100000").is_err());
    }

    #[test]
    fn inspeccionar_ukj_y_subs_dentro_de_la_raiz() {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny.ukj");
        let target = dir.path().join("tiny.ukj");
        fs::copy(&fixture, &target).unwrap();
        let subs = dir.path().join("tiny.subs");
        crate::extract_subs(&target, Some(&subs), None, true).unwrap();
        let reg = ToolRegistry::new(dir.path().to_path_buf());

        let ukj = reg
            .call("inspeccionar_ukj", &json!({"ruta": "tiny.ukj"}))
            .unwrap();
        assert_eq!(ukj["tipo"], "ukj");
        assert_eq!(ukj["version"], 1);
        assert!(ukj["model_id"].as_str().unwrap().contains("tiny"));
        assert!(ukj["tensors"].as_u64().unwrap() > 0);
        assert!(ukj["subparameters"].as_u64().unwrap() > 0);

        let s = reg
            .call("inspeccionar_ukj", &json!({"ruta": "tiny.subs"}))
            .unwrap();
        assert_eq!(s["tipo"], "subs");
        assert_eq!(s["version"], 2);
        assert!(s["entries"].as_u64().unwrap() > 0);
        assert!(s["roles"].is_object());

        fs::write(dir.path().join("basura.bin"), b"hola mundo").unwrap();
        let err = reg
            .call("inspeccionar_ukj", &json!({"ruta": "basura.bin"}))
            .unwrap_err();
        assert!(err.contains("magic desconocido"), "{err}");
        let err = reg
            .call("inspeccionar_ukj", &json!({"ruta": "no.ukj"}))
            .unwrap_err();
        assert!(err.contains("no existe"), "{err}");
    }

    #[test]
    fn parse_harmony_extrae_llamada_y_final() {
        let vocab = [
            "",
            "commentary to=functions.calcular ",
            "final",
            "{\"expresion\":\"2+2\"}",
            "El resultado es 4.",
        ];
        let decode = |ids: &[u32]| -> String {
            ids.iter()
                .filter_map(|&i| vocab.get(i as usize).copied())
                .collect()
        };
        let call_ids = [H_CHANNEL, 1, H_CONSTRAIN, 99, H_MESSAGE, 3, H_CALL];
        let msgs = parse_harmony_messages(&call_ids, &decode);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].channel, "commentary");
        assert_eq!(msgs[0].recipient.as_deref(), Some("functions.calcular"));
        assert_eq!(msgs[0].content, "{\"expresion\":\"2+2\"}");
        assert_eq!(msgs[0].terminator, HarmonyTerminator::Call);

        let final_ids = [H_START, 98, H_CHANNEL, 2, H_MESSAGE, 4, H_RETURN];
        let msgs = parse_harmony_messages(&final_ids, &decode);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].channel, "final");
        assert_eq!(msgs[0].content, "El resultado es 4.");
        assert_eq!(msgs[0].terminator, HarmonyTerminator::Return);
    }

    #[test]
    fn parse_harmony_tolera_doble_channel_en_la_cabecera() {
        // Salida real observada en gpt-oss-20b:
        // <|channel|>commentary to=functions.leer_fichero<|channel|>analysis
        // code<|message|>{"ruta":"rust/src/error.rs"}<|call|>
        let mut ids = vec![H_CHANNEL];
        ids.extend(TagsEngine::encode_ids(
            "commentary to=functions.leer_fichero",
        ));
        ids.push(H_CHANNEL);
        ids.extend(TagsEngine::encode_ids("analysis code"));
        ids.push(H_MESSAGE);
        ids.extend(TagsEngine::encode_ids("{\"ruta\":\"rust/src/error.rs\"}"));
        ids.push(H_CALL);
        let decode = |x: &[u32]| TagsEngine::decode_ids(x, &[]);
        let msgs = parse_harmony_messages(&ids, &decode);
        assert_eq!(msgs.len(), 1, "{msgs:?}");
        assert_eq!(msgs[0].channel, "commentary");
        assert_eq!(msgs[0].recipient.as_deref(), Some("functions.leer_fichero"));
        assert_eq!(msgs[0].content, "{\"ruta\":\"rust/src/error.rs\"}");
        assert_eq!(msgs[0].terminator, HarmonyTerminator::Call);
    }

    #[test]
    fn parse_tool_call_text_tolera_vallas_y_detecta_malformado() {
        match parse_tool_call_text(
            "```json\n{\"tool\":\"calcular\",\"args\":{\"expresion\":\"1+1\"}}\n```",
        ) {
            ParsedToolCall::Call { name, args } => {
                assert_eq!(name, "calcular");
                assert_eq!(args["expresion"], "1+1");
            }
            other => panic!("esperaba llamada, llegó {other:?}"),
        }
        match parse_tool_call_text("La respuesta es 42.") {
            ParsedToolCall::Text => {}
            other => panic!("esperaba texto, llegó {other:?}"),
        }
        match parse_tool_call_text("{\"tool\":\"calcular\",\"args\":") {
            ParsedToolCall::Malformed(_) => {}
            other => panic!("esperaba malformado, llegó {other:?}"),
        }
        match parse_tool_call_text("{\"tool\":\"calcular\",\"args\":[1,2]}") {
            ParsedToolCall::Malformed(_) => {}
            other => panic!("esperaba malformado por args no objeto, llegó {other:?}"),
        }
    }

    struct TagsEngine {
        queue: ScriptedQueue,
        seen_prompts: Vec<String>,
        harmony: bool,
        synthetic_vocab: Vec<&'static str>,
    }

    impl TagsEngine {
        fn new(responses: &[&str]) -> Self {
            let mut queue = ScriptedQueue::default();
            for r in responses {
                queue.push(Self::encode_ids(r));
            }
            Self {
                queue,
                seen_prompts: Vec::new(),
                harmony: false,
                synthetic_vocab: Vec::new(),
            }
        }

        fn encode_ids(text: &str) -> Vec<u32> {
            text.bytes().map(|b| b as u32 + 1000).collect()
        }

        fn decode_ids(ids: &[u32], vocab: &[&'static str]) -> String {
            if vocab.is_empty() {
                let bytes: Vec<u8> = ids
                    .iter()
                    .filter_map(|&i| i.checked_sub(1000).and_then(|b| u8::try_from(b).ok()))
                    .collect();
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            let mut out = String::new();
            for &i in ids {
                if let Some(s) = vocab.get(i as usize) {
                    out.push_str(s);
                } else if let Some(b) = i.checked_sub(1000).and_then(|b| u8::try_from(b).ok()) {
                    let mut buf = [0u8; 4];
                    let ch = char::from(b);
                    out.push_str(ch.encode_utf8(&mut buf));
                }
            }
            out
        }

        fn harmony_with(responses: Vec<Vec<u32>>) -> Self {
            let mut queue = ScriptedQueue::default();
            for r in responses {
                queue.push(r);
            }
            Self {
                queue,
                seen_prompts: Vec::new(),
                harmony: true,
                synthetic_vocab: vec![
                    "",
                    "commentary to=functions.calcular ",
                    "commentary to=functions.leer_fichero ",
                    "final",
                    "{\"expresion\":\"21*2\"}",
                    "Resultado: 42",
                    "{\"ruta\":\"no-existe.txt\"}",
                    "No existe el fichero.",
                ],
            }
        }

        fn header_tokens(&self, header: &str) -> Vec<u32> {
            header.bytes().map(|b| b as u32 + 1000).collect()
        }
    }

    impl Engine for TagsEngine {
        fn encode(&self, text: &str) -> Vec<u32> {
            Self::encode_ids(text)
        }

        fn decode(&self, ids: &[u32]) -> String {
            Self::decode_ids(ids, &self.synthetic_vocab)
        }

        fn eos(&self) -> u32 {
            0
        }

        fn is_harmony(&self) -> bool {
            self.harmony
        }

        fn build_tags_prompt(&self, system: Option<&str>, messages: &[ChatMessage]) -> Vec<u32> {
            let mut text = String::new();
            if let Some(s) = system {
                text.push_str(s);
            }
            for m in messages {
                text.push_str(&format!("\n{:?}:{}", m.role, m.content));
            }
            self.encode(&text)
        }

        fn generate(
            &mut self,
            prompt: &[u32],
            _opts: &GenOptions,
            _ctx: usize,
        ) -> Result<RawGeneration> {
            self.seen_prompts.push(self.decode(prompt));
            let tokens = self
                .queue
                .next()
                .ok_or_else(|| Error::new("motor guionizado sin respuestas"))?;
            Ok(RawGeneration {
                tokens,
                metrics: dummy_metrics(),
            })
        }
    }

    #[test]
    fn bucle_tags_ejecuta_herramienta_y_responde_con_resultado() {
        let (_dir, reg) = registry_with_files();
        let mut engine = TagsEngine::new(&[
            "{\"tool\":\"leer_fichero\",\"args\":{\"ruta\":\"hola.txt\"}}",
            "El fichero dice: hola desde cabrita.",
        ]);
        let mut events = Vec::new();
        let run = run_tool_agent(
            &mut engine,
            &reg,
            "¿Qué pone en hola.txt?",
            &ToolRunConfig::default(),
            &mut |e| events.push(e.clone()),
        )
        .unwrap();
        assert_eq!(run.wire, "tags");
        assert_eq!(run.turns, 2);
        assert_eq!(run.response, "El fichero dice: hola desde cabrita.");
        assert_eq!(run.events.len(), 1);
        assert!(run.events[0].ok);
        assert_eq!(run.events[0].tool, "leer_fichero");
        assert_eq!(run.events[0].result["contenido"], "hola desde cabrita\n");
        assert_eq!(events.len(), 1);
        assert_eq!(engine.seen_prompts.len(), 2);
        assert!(engine.seen_prompts[1].contains("Resultado de la herramienta leer_fichero"));
        assert!(engine.seen_prompts[1].contains("hola desde cabrita"));
        assert!(engine.seen_prompts[0].contains("calcular"));
    }

    #[test]
    fn bucle_tags_propaga_error_de_herramienta_al_modelo() {
        let (_dir, reg) = registry_with_files();
        let mut engine = TagsEngine::new(&[
            "{\"tool\":\"leer_fichero\",\"args\":{\"ruta\":\"no-existe.txt\"}}",
            "Lo siento, ese fichero no existe.",
        ]);
        let run = run_tool_agent(
            &mut engine,
            &reg,
            "Lee no-existe.txt",
            &ToolRunConfig::default(),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(run.response, "Lo siento, ese fichero no existe.");
        assert_eq!(run.events.len(), 1);
        assert!(!run.events[0].ok);
        assert!(run.events[0].result["error"]
            .as_str()
            .unwrap()
            .contains("no existe"));
        assert!(engine.seen_prompts[1].contains("no existe"));
    }

    #[test]
    fn bucle_tags_limita_turnos_y_rechaza_llamada_mal_formada() {
        let (_dir, reg) = registry_with_files();
        let mut loop_engine = TagsEngine::new(&[
            "{\"tool\":\"calcular\",\"args\":{\"expresion\":\"1+1\"}}",
            "{\"tool\":\"calcular\",\"args\":{\"expresion\":\"2+2\"}}",
        ]);
        let cfg = ToolRunConfig {
            max_turns: 2,
            ..Default::default()
        };
        let err = run_tool_agent(&mut loop_engine, &reg, "suma", &cfg, &mut |_| {}).unwrap_err();
        assert!(err.to_string().contains("límite de 2 turnos"), "{err}");

        let mut bad_engine = TagsEngine::new(&[
            "{\"tool\":\"calcular\",\"args\":[1,2]}",
            "no debería llegar",
        ]);
        let err = run_tool_agent(
            &mut bad_engine,
            &reg,
            "suma",
            &ToolRunConfig::default(),
            &mut |_| {},
        )
        .unwrap_err();
        assert!(err.to_string().contains("mal formada"), "{err}");
    }

    #[test]
    fn bucle_harmony_ejecuta_herramienta_y_usa_el_resultado() {
        let (_dir, reg) = registry_with_files();
        let probe = TagsEngine::harmony_with(Vec::new());
        let call = {
            let mut ids = vec![H_CHANNEL];
            ids.extend(probe.header_tokens("commentary to=functions.calcular "));
            ids.push(H_CONSTRAIN);
            ids.extend(TagsEngine::encode_ids("json"));
            ids.push(H_MESSAGE);
            ids.extend(TagsEngine::encode_ids("{\"expresion\":\"21*2\"}"));
            ids.push(H_CALL);
            ids
        };
        let final_msg = {
            let mut ids = vec![H_CHANNEL];
            ids.extend(probe.header_tokens("final "));
            ids.push(H_MESSAGE);
            ids.extend(TagsEngine::encode_ids("Resultado: 42"));
            ids.push(H_RETURN);
            ids
        };
        let mut engine = TagsEngine::harmony_with(vec![call, final_msg]);
        let run = run_tool_agent(
            &mut engine,
            &reg,
            "¿Cuánto es 21*2?",
            &ToolRunConfig::default(),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(run.wire, "harmony");
        assert_eq!(run.turns, 2);
        assert_eq!(run.response, "Resultado: 42");
        assert_eq!(run.events.len(), 1);
        assert!(run.events[0].ok);
        assert_eq!(run.events[0].tool, "calcular");
        assert_eq!(run.events[0].result["resultado"].as_f64(), Some(42.0));
        assert_eq!(engine.seen_prompts.len(), 2);
        // El segundo prompt contiene el mensaje de herramienta con el resultado.
        let second = &engine.seen_prompts[1];
        assert!(second.contains("functions.calcular"));
        assert!(second.contains("\"resultado\":42"));
        // El primer prompt lleva el catálogo en el mensaje developer.
        let first = &engine.seen_prompts[0];
        assert!(first.contains("developer"));
        assert!(first.contains("functions.leer_fichero"));
    }

    #[test]
    fn bucle_harmony_con_argumentos_invalidos_informa_al_modelo() {
        let (_dir, reg) = registry_with_files();
        let probe = TagsEngine::harmony_with(Vec::new());
        let call = {
            let mut ids = vec![H_CHANNEL];
            ids.extend(probe.header_tokens("commentary to=functions.calcular "));
            ids.push(H_MESSAGE);
            ids.extend(TagsEngine::encode_ids("{no es json"));
            ids.push(H_CALL);
            ids
        };
        let final_msg = {
            let mut ids = vec![H_CHANNEL];
            ids.extend(probe.header_tokens("final "));
            ids.push(H_MESSAGE);
            ids.extend(TagsEngine::encode_ids("No pude calcularlo."));
            ids.push(H_RETURN);
            ids
        };
        let mut engine = TagsEngine::harmony_with(vec![call, final_msg]);
        let run = run_tool_agent(
            &mut engine,
            &reg,
            "calcula",
            &ToolRunConfig::default(),
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(run.response, "No pude calcularlo.");
        assert_eq!(run.events.len(), 1);
        assert!(!run.events[0].ok);
        assert!(run.events[0].result["error"]
            .as_str()
            .unwrap()
            .contains("JSON inválidos"));
        assert!(engine.seen_prompts[1].contains("argumentos JSON"));
    }
}
