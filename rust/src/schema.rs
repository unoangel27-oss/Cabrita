//! Validador del manifiesto de arquitectura (F5.5 · ISS-41).
//!
//! El manifiesto (`architecture`, F5.1) es el contrato que un candidato tiene
//! que cumplir antes de convertirse, correr y entrar en la puerta de calidad
//! (`gate.rs`). Este módulo lo valida en dos planos y con **códigos estables**:
//!
//! * **Estructura** — espejo en Rust de
//!   `docs/schema/architecture-manifest.schema.json`. Trabaja sobre el JSON
//!   crudo porque `Architecture` rellena los campos ausentes con
//!   `#[serde(default)]`: si parseáramos primero, un campo que falta sería
//!   indistinguible de uno con valor por defecto.
//! * **Semántica** — lo que un JSON Schema no puede expresar sin referencias
//!   `$data`: aritmética GGML de bloques, coherencia con el contenedor,
//!   subárboles de densidad (F5.2), mapa `.subs` v2 y techo de RAM decimal.
//!
//! El validador Rust es **normativo**. Si este archivo y el JSON Schema
//! discrepan, gana este módulo y el JSON Schema se corrige.
//!
//! ## Códigos
//!
//! | Código | Severidad | Qué rechaza |
//! |---|---|---|
//! | `UKJ-SCHEMA-001` | aviso/error | sin manifiesto en la cabecera (F5.1 lo permite) |
//! | `UKJ-SCHEMA-101` | error | falta un campo obligatorio |
//! | `UKJ-SCHEMA-102` | error | tipo JSON incorrecto |
//! | `UKJ-SCHEMA-103` | error | valor fuera de conjunto o patrón |
//! | `UKJ-SCHEMA-104` | error | forma incoherente (`layers` ≠ `layer[]`, …) |
//! | `UKJ-SCHEMA-105` | error | dimensión no positiva o fuera de rango |
//! | `UKJ-SCHEMA-106` | aviso | versión de manifiesto no soportada |
//! | `UKJ-SCHEMA-201` | error | bytes/token declarados ≠ calculados |
//! | `UKJ-SCHEMA-202` | error | cuantización GGML desconocida |
//! | `UKJ-SCHEMA-203` | error | el manifiesto no describe al contenedor |
//! | `UKJ-SCHEMA-204` | error/aviso | `density_by_role` ≠ `densities.subtrees` |
//! | `UKJ-SCHEMA-205` | error | densidad de un tensor ≠ manifiesto/subárbol |
//! | `UKJ-SCHEMA-206` | error | mapa `.subs` v2 incoherente |
//! | `UKJ-SCHEMA-207` | error | excede el techo de RAM decimal (MB/GB) |
//!
//! Los `1xx` describen la forma, los `2xx` la semántica contra el contenedor.
//! Un código publicado no cambia de significado: se le añaden comprobaciones,
//! no se redefinen. La tabla se sirve con [`code_table`] para que el documento
//! y los tests lean la fuente única.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

use crate::arch::{self, Breakdown};
use crate::error::Result;
use crate::format::{
    density_role, parse_density, subs_affinity, subtree_owners, Architecture, Header, DENSITY_ROLES,
};
use crate::reader::{es_afinidad_valida, es_rol_valido, SubsFile, UkjFile};

// ---------------------------------------------------------------------------
// Códigos estables
// ---------------------------------------------------------------------------

/// Sin manifiesto en la cabecera.
pub const CODE_MANIFEST_ABSENT: &str = "UKJ-SCHEMA-001";
/// Falta un campo obligatorio.
pub const CODE_REQUIRED: &str = "UKJ-SCHEMA-101";
/// Tipo JSON incorrecto.
pub const CODE_TYPE: &str = "UKJ-SCHEMA-102";
/// Valor fuera del conjunto o del patrón permitido.
pub const CODE_VALUE: &str = "UKJ-SCHEMA-103";
/// Forma incoherente.
pub const CODE_SHAPE: &str = "UKJ-SCHEMA-104";
/// Dimensión fuera de rango.
pub const CODE_RANGE: &str = "UKJ-SCHEMA-105";
/// Versión de manifiesto no soportada.
pub const CODE_VERSION: &str = "UKJ-SCHEMA-106";
/// Presupuesto declarado que no cuadra con el recálculo.
pub const CODE_BUDGET: &str = "UKJ-SCHEMA-201";
/// Cuantización desconocida.
pub const CODE_UNKNOWN_QUANT: &str = "UKJ-SCHEMA-202";
/// Manifiesto contradictorio con el contenedor.
pub const CODE_CONTAINER: &str = "UKJ-SCHEMA-203";
/// `density_by_role` contradictorio con los subárboles.
pub const CODE_SUBTREE: &str = "UKJ-SCHEMA-204";
/// Densidad de un tensor contradictoria con el manifiesto.
pub const CODE_TENSOR_DENSITY: &str = "UKJ-SCHEMA-205";
/// Mapa `.subs` v2 contradictorio.
pub const CODE_SUBS: &str = "UKJ-SCHEMA-206";
/// Fuera del techo de RAM.
pub const CODE_RAM: &str = "UKJ-SCHEMA-207";

/// Tabla pública de códigos: `(código, severidad, significado)`.
///
/// La usa la documentación y las pruebas para que el conjunto no pueda crecer
/// ni cambiar sin que algo falle.
pub fn code_table() -> &'static [(&'static str, &'static str, &'static str)] {
    &[
        (
            CODE_MANIFEST_ABSENT,
            "warning",
            "sin manifiesto en la cabecera",
        ),
        (CODE_REQUIRED, "error", "falta un campo obligatorio"),
        (CODE_TYPE, "error", "tipo JSON incorrecto"),
        (
            CODE_VALUE,
            "error",
            "valor fuera del conjunto o patrón permitido",
        ),
        (CODE_SHAPE, "error", "forma incoherente"),
        (CODE_RANGE, "error", "dimensión fuera de rango"),
        (CODE_VERSION, "warning", "versión no soportada"),
        (
            CODE_BUDGET,
            "error",
            "bytes activos declarados ≠ recalculados",
        ),
        (
            CODE_UNKNOWN_QUANT,
            "error",
            "cuantización desconocida para la aritmética de bytes",
        ),
        (CODE_CONTAINER, "error", "manifiesto ≠ contenedor"),
        (
            CODE_SUBTREE,
            "error",
            "density_by_role contradice densities.subtrees",
        ),
        (
            CODE_TENSOR_DENSITY,
            "error",
            "densidad de un tensor contradice manifiesto o subárbol",
        ),
        (CODE_SUBS, "error", "mapa .subs v2 incoherente"),
        (CODE_RAM, "error", "no cabe en el techo de RAM decimal"),
    ]
}

// ---------------------------------------------------------------------------
// Informe
// ---------------------------------------------------------------------------

/// Severidad de un hallazgo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
}

/// Un hallazgo con código estable y la ruta JSON donde ocurrió.
#[derive(Debug, Clone, Serialize)]
pub struct SchemaIssue {
    /// `UKJ-SCHEMA-nnn`.
    pub code: String,
    pub severity: Severity,
    /// Ruta dentro del manifiesto (`/layer/0/quant/attn_q`) o `<container>`
    /// cuando el hallazgo no pertenece al manifiesto.
    pub path: String,
    pub message: String,
}

/// Resultado de una validación.
#[derive(Debug, Clone, Serialize)]
pub struct SchemaReport {
    /// `true` cuando no hay errores. Los avisos no lo bajan.
    pub ok: bool,
    /// De dónde salió el manifiesto: `ukj:<ruta>` o `json`.
    pub source: String,
    /// `false` si el contenedor no trae manifiesto.
    pub present: bool,
    /// Comprobaciones atómicas ejecutadas (para comparar coberturas).
    pub checks: usize,
    pub errors: usize,
    pub warnings: usize,
    pub issues: Vec<SchemaIssue>,
    /// Desglose recalculado con la aritmética GGML (F5.1).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub breakdown: Option<Breakdown>,
    /// `active_bytes_per_token` que declara el manifiesto.
    pub declared_bytes_per_token: u64,
    /// Lo que este validador recalculó.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub computed_bytes_per_token: Option<u64>,
    /// Techo de RAM en MB decimales usado en la comprobación (0 = sin techo).
    #[serde(skip_serializing_if = "is_zero")]
    pub ram_budget_mb: u64,
}

fn is_zero(v: &u64) -> bool {
    *v == 0
}

impl SchemaReport {
    fn new(source: &str) -> Self {
        SchemaReport {
            ok: true,
            source: source.to_string(),
            present: true,
            checks: 0,
            errors: 0,
            warnings: 0,
            issues: Vec::new(),
            breakdown: None,
            declared_bytes_per_token: 0,
            computed_bytes_per_token: None,
            ram_budget_mb: 0,
        }
    }

    fn check(&mut self) {
        self.checks += 1;
    }

    fn error(&mut self, code: &str, path: &str, message: impl Into<String>) {
        self.errors += 1;
        self.ok = false;
        self.issues.push(SchemaIssue {
            code: code.to_string(),
            severity: Severity::Error,
            path: path.to_string(),
            message: message.into(),
        });
    }

    fn warn(&mut self, code: &str, path: &str, message: impl Into<String>) {
        self.warnings += 1;
        self.issues.push(SchemaIssue {
            code: code.to_string(),
            severity: Severity::Warning,
            path: path.to_string(),
            message: message.into(),
        });
    }

    /// `true` si el informe contiene ese código (error o aviso).
    pub fn has(&self, code: &str) -> bool {
        self.issues.iter().any(|i| i.code == code)
    }

    /// Primer mensaje con ese código, para las pruebas.
    pub fn message_of(&self, code: &str) -> Option<&str> {
        self.issues
            .iter()
            .find(|i| i.code == code)
            .map(|i| i.message.as_str())
    }

    /// Códigos de error distintos que disparó el informe, en orden.
    pub fn error_codes(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        for i in &self.issues {
            if i.severity != Severity::Error {
                continue;
            }
            let code = code_table()
                .iter()
                .find(|(c, _, _)| *c == i.code)
                .map(|(c, _, _)| *c)
                .unwrap_or("");
            if !out.contains(&code) {
                out.push(code);
            }
        }
        out
    }
}

/// Opciones de validación.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Ruta del `.subs` que debe contrastarse con el manifiesto.
    pub subs: Option<PathBuf>,
    /// Techo de RAM en MB decimales (1 GB = 1000 MB). `0` = sin techo.
    pub ram_budget_mb: u64,
    /// Con `true`, un contenedor sin manifiesto es error en vez de aviso.
    pub require_manifest: bool,
}

// ---------------------------------------------------------------------------
// Auxiliares de forma
// ---------------------------------------------------------------------------

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "nulo",
        Value::Bool(_) => "booleano",
        Value::Number(_) => "número",
        Value::String(_) => "cadena",
        Value::Array(_) => "array",
        Value::Object(_) => "objeto",
    }
}

fn as_obj<'a>(
    v: &'a Value,
    path: &str,
    r: &mut SchemaReport,
) -> Option<&'a serde_json::Map<String, Value>> {
    r.check();
    match v.as_object() {
        Some(o) => Some(o),
        None => {
            r.error(
                CODE_TYPE,
                path,
                format!("se espera un objeto, no {}", type_name(v)),
            );
            None
        }
    }
}

/// Lee un entero `>= min` de `v`.
fn uint(v: &Value, path: &str, min: u64, r: &mut SchemaReport) -> Option<u64> {
    r.check();
    match v {
        Value::Number(n) => match n.as_u64() {
            Some(u) if u >= min => Some(u),
            Some(u) => {
                r.error(
                    CODE_RANGE,
                    path,
                    format!("{u} está fuera de rango (mínimo {min})"),
                );
                None
            }
            None => {
                r.error(
                    CODE_RANGE,
                    path,
                    format!("{n} no es un entero mayor o igual que {min}"),
                );
                None
            }
        },
        other => {
            r.error(
                CODE_TYPE,
                path,
                format!(
                    "se espera un entero mayor o igual que {min}, no {}",
                    type_name(other)
                ),
            );
            None
        }
    }
}

fn string<'a>(v: &'a Value, path: &str, r: &mut SchemaReport) -> Option<&'a str> {
    r.check();
    match v.as_str() {
        Some(s) => Some(s),
        None => {
            r.error(
                CODE_TYPE,
                path,
                format!("se espera una cadena, no {}", type_name(v)),
            );
            None
        }
    }
}

/// Comprueba que `v` es una cuantización que la aritmética de bytes entiende.
fn quant_value(v: &Value, path: &str, r: &mut SchemaReport) {
    if let Some(code) = string(v, path, r) {
        r.check();
        if !arch::is_known_quant(code) {
            r.error(
                CODE_UNKNOWN_QUANT,
                path,
                format!("{path}: cuantización GGML desconocida {code:?}"),
            );
        }
    }
}

/// Comprueba que `v` es un código de densidad `p_p` válido (F5.2).
fn density_value(v: &Value, path: &str, r: &mut SchemaReport) {
    let Some(code) = string(v, path, r) else {
        return;
    };
    r.check();
    // `parse_density` (F5.2) admite el alias `p_p` y el experimento `p9_p`…
    // `p12_p`; el esquema publicado solo admite el canónico `p1_p`…`p8_p`.
    let canonical = matches!(
        code,
        "p1_p" | "p2_p" | "p3_p" | "p4_p" | "p5_p" | "p6_p" | "p7_p" | "p8_p"
    );
    if !canonical {
        let why = match parse_density(code) {
            Ok(_) => "no canónico: el esquema admite p1_p…p8_p".to_string(),
            Err(e) => e.to_string(),
        };
        r.error(
            CODE_VALUE,
            path,
            format!("código de densidad inválido: {code:?} ({why})"),
        );
    }
}

fn reject_unknown(
    obj: &serde_json::Map<String, Value>,
    allowed: &[&str],
    path: &str,
    r: &mut SchemaReport,
) {
    for key in obj.keys() {
        r.check();
        if !allowed.contains(&key.as_str()) {
            r.error(
                CODE_VALUE,
                &format!("{path}/{key}"),
                format!(
                    "propiedad desconocida {key:?}; el esquema admite {}",
                    allowed.join(", ")
                ),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Estructura (espejo del JSON Schema)
// ---------------------------------------------------------------------------

/// Propiedades admitidas en la raíz del manifiesto.
const ROOT_KEYS: &[&str] = &[
    "version",
    "kind",
    "hidden",
    "layers",
    "heads",
    "kv_heads",
    "head_dim",
    "vocab",
    "context",
    "active_bytes_per_token",
    "quant_by_role",
    "density_by_role",
    "layer",
];

/// Campos obligatorios: sin ellos el manifiesto no describe nada.
const ROOT_REQUIRED: &[&str] = &[
    "kind",
    "hidden",
    "layers",
    "heads",
    "head_dim",
    "vocab",
    "active_bytes_per_token",
    "layer",
];

const LAYER_KEYS: &[&str] = &[
    "index",
    "width",
    "attention",
    "window",
    "experts",
    "top_k",
    "shared_experts",
    "intermediate",
    "expert_intermediate",
    "post_attention_norm",
    "quant",
];

const LAYER_REQUIRED: &[&str] = &[
    "index",
    "width",
    "attention",
    "experts",
    "top_k",
    "intermediate",
    "quant",
];

const QUANT_KEYS: &[&str] = &[
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_o",
    "expert_gate",
    "expert_up",
    "expert_down",
    "shared_gate",
    "shared_up",
    "shared_down",
    "router",
];

/// Comprueba la forma del manifiesto sobre el JSON crudo.
///
/// Devuelve `true` si no hubo errores de forma; solo entonces tiene sentido
/// pasar a la capa semántica (parsear un manifiesto ya roto solo añade ruido).
fn check_structure(raw: &Value, r: &mut SchemaReport) -> bool {
    r.check();
    let obj = match raw.as_object() {
        Some(o) => o,
        None => {
            r.error(
                CODE_TYPE,
                "/",
                format!("el manifiesto debe ser un objeto, no {}", type_name(raw)),
            );
            return false;
        }
    };

    for key in ROOT_REQUIRED {
        r.check();
        if !obj.contains_key(*key) {
            r.error(
                CODE_REQUIRED,
                "/",
                format!("falta la propiedad obligatoria {key:?}"),
            );
        }
    }
    reject_unknown(obj, ROOT_KEYS, "", r);

    // `version` es opcional (por defecto 1); si está, solo se implementa la 1.
    if let Some(v) = obj.get("version") {
        if let Some(n) = uint(v, "/version", 1, r) {
            r.check();
            if n != 1 {
                r.warn(
                    CODE_VERSION,
                    "/version",
                    format!("versión {n}: este binario implementa la versión 1"),
                );
            }
        }
    }

    if let Some(v) = obj.get("kind") {
        if let Some(s) = string(v, "/kind", r) {
            r.check();
            if s != "moe" && s != "dense" {
                r.error(
                    CODE_VALUE,
                    "/kind",
                    format!("{s:?} no es un valor admitido (moe | dense)"),
                );
            }
        }
    }

    let mut layers: Option<u64> = None;
    for (key, min) in [
        ("hidden", 1),
        ("layers", 1),
        ("heads", 1),
        ("kv_heads", 0),
        ("head_dim", 1),
        ("vocab", 0),
        ("context", 0),
        ("active_bytes_per_token", 0),
    ] {
        if let Some(v) = obj.get(key) {
            let path = format!("/{key}");
            if let Some(n) = uint(v, &path, min, r) {
                if key == "layers" {
                    layers = Some(n);
                }
            }
        }
    }

    // Cuantizaciones fuera de los bloques.
    if let Some(v) = obj.get("quant_by_role") {
        if let Some(map) = as_obj(v, "/quant_by_role", r) {
            reject_unknown(map, &["output", "embedding"], "/quant_by_role", r);
            for key in ["output", "embedding"] {
                if let Some(q) = map.get(key) {
                    quant_value(q, &format!("/quant_by_role/{key}"), r);
                }
            }
        }
    }

    // Densidad por rol (F5.2).
    if let Some(v) = obj.get("density_by_role") {
        if let Some(map) = as_obj(v, "/density_by_role", r) {
            for (role, d) in map {
                let path = format!("/density_by_role/{role}");
                r.check();
                if !DENSITY_ROLES.contains(&role.as_str()) {
                    r.error(
                        CODE_VALUE,
                        &path,
                        format!(
                            "rol desconocido {role:?}; se admite {}",
                            DENSITY_ROLES.join(", ")
                        ),
                    );
                }
                density_value(d, &path, r);
            }
        }
    }

    // `layer[]`: un registro por bloque, en orden.
    let entries = match obj.get("layer") {
        // Ya reportado como obligatorio.
        None => return r.errors == 0,
        Some(v) => {
            r.check();
            match v.as_array() {
                Some(a) => a,
                None => {
                    r.error(
                        CODE_TYPE,
                        "/layer",
                        format!("se espera un array, no {}", type_name(v)),
                    );
                    return false;
                }
            }
        }
    };
    if entries.is_empty() {
        r.error(
            CODE_SHAPE,
            "/layer",
            "el array 'layer' no puede estar vacío",
        );
        return false;
    }
    if let Some(n) = layers {
        r.check();
        if n as usize != entries.len() {
            r.error(
                CODE_SHAPE,
                "/layer",
                format!(
                    "'layers' declara {n} pero 'layer' lista {} entradas",
                    entries.len()
                ),
            );
        }
    }

    for (i, entry) in entries.iter().enumerate() {
        check_layer(entry, i, r);
    }

    r.errors == 0
}

fn check_layer(entry: &Value, pos: usize, r: &mut SchemaReport) {
    let path = format!("/layer/{pos}");
    r.check();
    let obj = match entry.as_object() {
        Some(o) => o,
        None => {
            r.error(
                CODE_TYPE,
                &path,
                format!("se espera un objeto, no {}", type_name(entry)),
            );
            return;
        }
    };

    for key in LAYER_REQUIRED {
        r.check();
        if !obj.contains_key(*key) {
            r.error(
                CODE_REQUIRED,
                &path,
                format!("falta la propiedad obligatoria {key:?}"),
            );
        }
    }
    reject_unknown(obj, LAYER_KEYS, &path, r);

    if let Some(v) = obj.get("index") {
        let p = format!("{path}/index");
        if let Some(n) = uint(v, &p, 0, r) {
            r.check();
            if n as usize != pos {
                r.error(
                    CODE_SHAPE,
                    &p,
                    format!("'index' declara {n} en la posición {pos}"),
                );
            }
        }
    }
    if let Some(v) = obj.get("width") {
        uint(v, &format!("{path}/width"), 1, r);
    }

    let mut sliding = false;
    if let Some(v) = obj.get("attention") {
        if let Some(s) = string(v, &format!("{path}/attention"), r) {
            r.check();
            if s != "full" && s != "sliding" {
                r.error(
                    CODE_VALUE,
                    &format!("{path}/attention"),
                    format!("{s:?} no es un valor admitido (full | sliding)"),
                );
            }
            sliding = s == "sliding";
        }
    }

    // `window` solo es obligario en capas deslizantes; el conversor lo escribe
    // como `null` en las capas `full`, por eso el esquema admite nulo.
    match obj.get("window") {
        None if sliding => r.error(
            CODE_REQUIRED,
            &format!("{path}/window"),
            "attention='sliding' requiere 'window'",
        ),
        Some(v) if !v.is_null() => {
            uint(v, &format!("{path}/window"), 1, r);
        }
        _ => {
            r.check();
        }
    }
    if sliding && obj.get("window").map(|v| v.is_null()).unwrap_or(true) {
        r.check();
        if !r.has(CODE_REQUIRED) || r.message_of(CODE_REQUIRED).is_none() {
            r.error(
                CODE_REQUIRED,
                &format!("{path}/window"),
                "attention='sliding' requiere 'window'",
            );
        }
    }

    for key in [
        "experts",
        "top_k",
        "shared_experts",
        "intermediate",
        "expert_intermediate",
    ] {
        if let Some(v) = obj.get(key) {
            uint(v, &format!("{path}/{key}"), 0, r);
        }
    }

    if let Some(v) = obj.get("post_attention_norm") {
        r.check();
        if !v.is_boolean() {
            r.error(
                CODE_TYPE,
                &format!("{path}/post_attention_norm"),
                format!("se espera un booleano, no {}", type_name(v)),
            );
        }
    }

    if let Some(v) = obj.get("quant") {
        if let Some(map) = as_obj(v, &format!("{path}/quant"), r) {
            reject_unknown(map, QUANT_KEYS, &format!("{path}/quant"), r);
            for (role, q) in map {
                quant_value(q, &format!("{path}/quant/{role}"), r);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Semántica (normativa)
// ---------------------------------------------------------------------------

/// Contexto del contenedor contra el que se cruza el manifiesto.
#[derive(Debug, Clone, Default)]
pub struct Context<'a> {
    pub header: Option<&'a Header>,
    pub subs: Option<&'a SubsFile>,
    /// Techo de RAM en MB decimales (1 GB = 1000 MB). `0` = sin techo.
    pub ram_budget_mb: u64,
    /// Con `true`, un contenedor sin manifiesto es error en vez de aviso.
    pub require_manifest: bool,
}

/// Recálculo de bytes activos por token con la aritmética GGML (F5.1).
///
/// Reutiliza [`arch::breakdown`] y [`arch::validate`]: la tolerancia y el
/// desglose los define `arch`, aquí solo se traduce el error a código estable.
fn check_budget(m: &Architecture, r: &mut SchemaReport) {
    r.declared_bytes_per_token = m.active_bytes_per_token;

    r.check();
    match arch::breakdown(m) {
        Ok(b) => {
            r.computed_bytes_per_token = Some(b.total);
            r.breakdown = Some(b);
        }
        Err(e) => {
            // Tras la capa de forma solo queda desbordamiento o una relación
            // entre campos que el esquema no puede expresar.
            r.error(CODE_SHAPE, "/", e.to_string());
            return;
        }
    }

    r.check();
    if let Err(e) = arch::validate(m) {
        r.error(CODE_BUDGET, "/active_bytes_per_token", e.to_string());
    }
}

fn meta_u64(header: &Header, suffix: &str) -> Option<u64> {
    let arch = header.model.architecture.as_deref()?;
    let md = header.model.metadata.as_object()?;
    md.get(&format!("{arch}.{suffix}")).and_then(|v| v.as_u64())
}

/// Comprueba que el manifiesto describe al contenedor que lo aloja (F5.5).
///
/// Reproduce las mismas fuentes de las que el conversor deriva el manifiesto
/// (`build_architecture_manifest`): los metadatos `{arquitectura}.*` del GGUF,
/// las dimensiones de `token_embd.weight`/`output.weight` y los índices
/// `blk.N` de la cabecera.
fn check_container(m: &Architecture, header: &Header, r: &mut SchemaReport) {
    // --- metadatos `olmoe.block_count`, `gpt-oss.embedding_length`, … --------
    for (suffix, mine, field, nonzero) in [
        ("block_count", m.layers as u64, "layers", true),
        ("embedding_length", m.hidden as u64, "hidden", true),
        ("attention.head_count", m.heads as u64, "heads", true),
        (
            "attention.head_count_kv",
            m.kv_heads as u64,
            "kv_heads",
            false,
        ),
        ("context_length", m.context as u64, "context", false),
        ("attention.key_length", m.head_dim as u64, "head_dim", false),
    ] {
        let Some(theirs) = meta_u64(header, suffix) else {
            continue;
        };
        // `0` en el manifiesto significa "no declarado" en los campos
        // opcionales; no hay nada que contradecir.
        if !nonzero && mine == 0 {
            continue;
        }
        r.check();
        if mine != theirs {
            r.error(
                CODE_CONTAINER,
                &format!("/{field}"),
                format!(
                    "el manifiesto declara {field}={mine} y {suffix} del contenedor vale {theirs}"
                ),
            );
        }
    }

    // --- recuento real de bloques en el payload ------------------------------
    let mut blocks = std::collections::BTreeSet::new();
    for t in &header.tensors {
        if let Some(rest) = t.name.strip_prefix("blk.") {
            if let Some((n, _)) = rest.split_once('.') {
                if let Ok(v) = n.parse::<usize>() {
                    blocks.insert(v);
                }
            }
        }
    }
    if let Some(&last) = blocks.iter().max() {
        r.check();
        if blocks.len() != m.layers || last + 1 != m.layers {
            r.error(
                CODE_CONTAINER,
                "/layers",
                format!(
                    "el manifiesto declara {} capas y la cabecera tiene bloques blk.0..blk.{last} ({} distintos)",
                    m.layers,
                    blocks.len()
                ),
            );
        }
    }

    // --- vocabulario y ancho declarados por las matrices de salida ----------
    let dims_of = |name: &str| -> Option<&Vec<u64>> {
        header
            .tensors
            .iter()
            .find(|t| t.name == name)
            .map(|t| &t.dims)
    };
    if m.vocab > 0 {
        if let Some(dims) = dims_of("output.weight").or_else(|| dims_of("token_embd.weight")) {
            if let Some(&vocab) = dims.get(1) {
                r.check();
                if vocab as usize != m.vocab {
                    r.error(
                        CODE_CONTAINER,
                        "/vocab",
                        format!(
                            "el manifiesto declara vocab={} y la matriz mide {vocab} columnas",
                            m.vocab
                        ),
                    );
                }
            }
        }
    }
    if let Some(dims) = dims_of("token_embd.weight") {
        if let Some(&hidden) = dims.first() {
            r.check();
            if hidden as usize != m.hidden {
                r.error(
                    CODE_CONTAINER,
                    "/hidden",
                    format!(
                        "el manifiesto declara hidden={} y token_embd.weight mide {hidden} filas",
                        m.hidden
                    ),
                );
            }
        }
    }
}

/// Relación manifiesto ↔ subárboles de densidad (F5.2).
///
/// Usa [`subtree_owners`], la misma función que el lector aplica al abrir el
/// contenedor: aquí solo se añaden los códigos estables.
fn check_subtrees(m: &Architecture, header: &Header, r: &mut SchemaReport) {
    if header.densities.subtrees.is_empty() {
        r.check();
        if !m.density_by_role.is_empty() {
            r.warn(
                CODE_SUBTREE,
                "/density_by_role",
                "el manifiesto declara densidades por rol pero la cabecera no tiene subárboles F5.2",
            );
        }
        return;
    }
    let owners = match subtree_owners(header) {
        Ok(o) => o,
        Err(e) => {
            r.check();
            r.error(CODE_SUBTREE, "<container>", e.to_string());
            return;
        }
    };

    // manifiesto → subárbol: lo que el manifiesto afirma debe estar respaldado.
    for (role, code) in &m.density_by_role {
        r.check();
        match owners.get(role.as_str()) {
            Some((id, covered)) if *covered == code.as_str() => {}
            Some((id, covered)) => r.error(
                CODE_SUBTREE,
                &format!("/density_by_role/{role}"),
                format!("declara {role}={code} y el subárbol '{id}' usa {covered}"),
            ),
            None => r.error(
                CODE_SUBTREE,
                &format!("/density_by_role/{role}"),
                format!("declara {role}={code} pero ningún subárbol de densities.subtrees cubre ese rol"),
            ),
        }
    }

    // subárbol → manifiesto: una omisión es un aviso, no una contradicción.
    for (role, (id, covered)) in &owners {
        r.check();
        match m.density_by_role.get(*role) {
            Some(declared) if declared == covered => {}
            Some(declared) => r.error(
                CODE_SUBTREE,
                &format!("/density_by_role/{role}"),
                format!("el subárbol '{id}' declara {role}={covered} y el manifiesto declara {declared}"),
            ),
            None => r.warn(
                CODE_SUBTREE,
                "/density_by_role",
                format!("el subárbol '{id}' declara {role}={covered} y el manifiesto no lo declara"),
            ),
        }
    }
}

/// Densidad de cada tensor contra lo que afirman manifiesto y subárboles.
fn check_tensor_density(m: &Architecture, header: &Header, r: &mut SchemaReport) {
    let owners = if header.densities.subtrees.is_empty() {
        None
    } else {
        match subtree_owners(header) {
            Ok(o) => Some(o),
            Err(_) => None,
        }
    };

    for t in &header.tensors {
        let role = density_role(&t.name);
        let declared = m.density_by_role.get(role).map(String::as_str);
        let from_subtree = owners.as_ref().and_then(|o| o.get(role)).map(|(_, c)| *c);
        // Sin declaración no hay nada que contradecir: el lector ya validó la
        // densidad del tensor contra sus subparámetros en `validate_header`.
        let Some(expected) = declared.or(from_subtree) else {
            continue;
        };
        let Some(actual) = t.density.as_deref() else {
            continue;
        };
        r.check();
        if actual != expected {
            r.error(
                CODE_TENSOR_DENSITY,
                &format!("<container>/tensors/{}", t.name),
                format!("el tensor declara {actual} y el manifiesto/subárbol exige {expected} para el rol {role:?}"),
            );
        }
    }
}

/// Mapa `.subs` v2 contra el manifiesto y la cabecera (F5.3).
///
/// La validación de offsets, sha y rol la hace [`SubsFile::open`]; aquí se
/// añaden los códigos estables y el cruce con `density_by_role`.
fn check_subs(subs: &SubsFile, header: &Header, m: Option<&Architecture>, r: &mut SchemaReport) {
    if subs.header.model_id != header.model.id {
        r.check();
        r.error(
            CODE_SUBS,
            "<subs>/model_id",
            format!(
                "el .subs pertenece a {:?} y el .ukj a {:?}",
                subs.header.model_id, header.model.id
            ),
        );
        return;
    }

    let v2 = subs.header.version >= 2;
    let mut roles: BTreeMap<String, u64> = BTreeMap::new();
    let mut affinities: BTreeMap<String, u64> = BTreeMap::new();

    for (i, e) in subs.header.entries.iter().enumerate() {
        *roles.entry(e.role.clone()).or_default() += 1;
        *affinities.entry(e.affinity.clone()).or_default() += 1;
        if !v2 {
            continue;
        }
        r.check();
        let path = format!("<subs>/entries/{i}");
        if !es_rol_valido(&e.role) {
            r.error(CODE_SUBS, &path, format!("rol desconocido {:?}", e.role));
            continue;
        }
        let esperado = density_role(&e.tensor);
        if e.role != esperado {
            r.error(
                CODE_SUBS,
                &path,
                format!(
                    "rol {:?} para {:?}; el nombre del tensor pide {:?}",
                    e.role, e.tensor, esperado
                ),
            );
        }
        let afinidad = subs_affinity(&e.role);
        if !es_afinidad_valida(&e.affinity) {
            r.error(
                CODE_SUBS,
                &path,
                format!("afinidad desconocida {:?}", e.affinity),
            );
        } else if e.affinity != afinidad {
            r.error(
                CODE_SUBS,
                &path,
                format!(
                    "afinidad {:?}; el rol {:?} usa {:?}",
                    e.affinity, e.role, afinidad
                ),
            );
        }
        if let Some(m) = m {
            if let Some(code) = m.density_by_role.get(&e.role) {
                match e.density.as_deref() {
                    Some(d) if d == code.as_str() => {}
                    Some(d) => r.error(
                        CODE_SUBS,
                        &path,
                        format!(
                            "densidad {:?} y el manifiesto declara {code:?} para el rol {:?}",
                            d, e.role
                        ),
                    ),
                    None => r.error(
                        CODE_SUBS,
                        &path,
                        format!(
                            "sin densidad y el manifiesto declara {code:?} para el rol {:?}",
                            e.role
                        ),
                    ),
                }
            }
        }
    }

    if !v2 {
        r.check();
        r.warn(
            CODE_SUBS,
            "<subs>",
            format!(
                ".subs versión {} sin mapa de ejecución v2",
                subs.header.version
            ),
        );
        return;
    }

    let Some(exec) = &subs.header.execution else {
        r.check();
        r.error(
            CODE_SUBS,
            "<subs>/execution",
            "el .subs v2 no trae mapa de ejecución",
        );
        return;
    };
    r.check();
    if exec.entries != subs.header.entries.len() {
        r.error(
            CODE_SUBS,
            "<subs>/execution/entries",
            format!(
                "el mapa declara {} entradas y el .subs tiene {}",
                exec.entries,
                subs.header.entries.len()
            ),
        );
    }
    if exec.roles != roles {
        r.check();
        r.error(
            CODE_SUBS,
            "<subs>/execution/roles",
            format!(
                "el mapa declara {:?} y el contenido mide {:?}",
                exec.roles, roles
            ),
        );
    }
    if exec.affinities != affinities {
        r.check();
        r.error(
            CODE_SUBS,
            "<subs>/execution/affinities",
            format!(
                "el mapa declara {:?} y el contenido mide {:?}",
                exec.affinities, affinities
            ),
        );
    }
}

/// Validación semántica completa de un manifiesto ya parseado.
fn validate_semantics(m: &Architecture, ctx: &Context<'_>, r: &mut SchemaReport) {
    check_budget(m, r);

    if let Some(header) = ctx.header {
        check_container(m, header, r);
        check_subtrees(m, header, r);
        check_tensor_density(m, header, r);
    }

    if ctx.ram_budget_mb > 0 {
        r.check();
        r.ram_budget_mb = ctx.ram_budget_mb;
        let budget_bytes = ctx.ram_budget_mb.saturating_mul(crate::budget::MB);
        if let Err(e) = arch::budget_error(m, budget_bytes) {
            r.error(CODE_RAM, "/active_bytes_per_token", e.to_string());
        }
    }

    if let (Some(subs), Some(header)) = (ctx.subs, ctx.header) {
        check_subs(subs, header, Some(m), r);
    }
}

// ---------------------------------------------------------------------------
// Puntos de entrada
// ---------------------------------------------------------------------------

/// Valida un manifiesto en crudo (JSON suelto o el campo `architecture` de
/// una cabecera), con el contexto de contenedor que se tenga.
///
/// `raw = null` significa que el contenedor no trae manifiesto: F5.1 lo
/// permite y el hallazgo sale como aviso `UKJ-SCHEMA-001`, salvo que
/// [`Options::require_manifest`] lo convierta en error.
pub fn validate_value(raw: &Value, ctx: &Context<'_>, source: &str) -> SchemaReport {
    let mut r = SchemaReport::new(source);

    if raw.is_null() {
        r.present = false;
        r.check();
        let msg = "el contenedor no trae manifiesto de arquitectura (F5.1 lo permite; el presupuesto queda desconocido)";
        if ctx.ram_budget_mb > 0 || ctx.subs.is_some() || ctx.require_manifest {
            // Exigir presupuesto o cruzar con un mapa sin manifiesto es
            // imposible: sin manifiesto no hay nada que presupuestar.
            r.error(CODE_MANIFEST_ABSENT, "<container>/architecture", msg);
        } else {
            r.warn(CODE_MANIFEST_ABSENT, "<container>/architecture", msg);
        }
        return r;
    }

    if !check_structure(raw, &mut r) {
        return r;
    }

    r.check();
    match serde_json::from_value::<Architecture>(raw.clone()) {
        Ok(m) => validate_semantics(&m, ctx, &mut r),
        Err(e) => r.error(
            CODE_TYPE,
            "/",
            format!("el manifiesto no se puede interpretar: {e}"),
        ),
    }
    r
}

/// Opciones de [`validate_ukj`].
pub type UkjOptions = Options;

/// Valida el manifiesto embebido en un `.ukj`.
///
/// No rehace la verificación de payload (eso es `cabrita verify`): abre la
/// cabecera —que ya pasa `validate_header` de F5.1–F5.3— y contrasta el
/// manifiesto con el contenedor, el techo de RAM y, si se pasa, con el `.subs`.
pub fn validate_ukj(path: &Path, opts: &Options) -> Result<SchemaReport> {
    let ukj = UkjFile::open(path, false, false)?;
    let source = format!("ukj:{}", path.display());

    let raw_header: Value = serde_json::from_slice(&ukj.container.header_bytes).map_err(|e| {
        crate::error::Error::new(format!("{}: cabecera JSON inválida: {e}", path.display()))
    })?;
    let raw_manifest = raw_header
        .get("architecture")
        .cloned()
        .unwrap_or(Value::Null);

    let subs = match &opts.subs {
        Some(p) => Some(SubsFile::open(p, false, false)?),
        None => None,
    };

    let ctx = Context {
        header: Some(&ukj.header),
        subs: subs.as_ref(),
        ram_budget_mb: opts.ram_budget_mb,
        require_manifest: opts.require_manifest,
    };
    Ok(validate_value(&raw_manifest, &ctx, &source))
}

/// Resumen de una línea para la salida sin `--json`.
pub fn summary(report: &SchemaReport) -> String {
    let verdict = if report.ok { "VÁLIDO" } else { "INVÁLIDO" };
    let mut line = format!(
        "{verdict} · {} comprobaciones · {} error(es) · {} aviso(s)",
        report.checks, report.errors, report.warnings
    );
    if report.present {
        match report.computed_bytes_per_token {
            Some(c) => line.push_str(&format!(
                " · bytes/token declarados {} → calculados {}",
                report.declared_bytes_per_token, c
            )),
            None => line.push_str(&format!(
                " · bytes/token declarados {}",
                report.declared_bytes_per_token
            )),
        }
    } else {
        line.push_str(" · sin manifiesto");
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Manifiesto mínimo coherente: 1 capa, 4 de ancho, 2 expertos, F32.
    fn tiny_manifest() -> Value {
        json!({
            "version": 1,
            "kind": "moe",
            "hidden": 4,
            "layers": 1,
            "heads": 1,
            "kv_heads": 1,
            "head_dim": 4,
            "vocab": 260,
            "context": 64,
            "active_bytes_per_token": 0,
            "quant_by_role": {"output": "F32", "embedding": "F32"},
            "layer": [{
                "index": 0,
                "width": 4,
                "attention": "full",
                "window": null,
                "experts": 2,
                "top_k": 1,
                "shared_experts": 0,
                "intermediate": 4,
                "expert_intermediate": 4,
                "post_attention_norm": false,
                "quant": {"attn_q": "F32", "attn_k": "F32", "attn_v": "F32",
                          "attn_o": "F32", "expert_gate": "F32", "expert_up": "F32",
                          "expert_down": "F32", "router": "F32"}
            }]
        })
    }

    fn validate(raw: &Value) -> SchemaReport {
        validate_value(raw, &Context::default(), "json:test")
    }

    #[test]
    fn tabla_de_codigos_completa_y_unica() {
        let table = code_table();
        assert_eq!(table.len(), 14, "los 14 códigos documentados");
        let mut seen = std::collections::HashSet::new();
        for (code, severity, meaning) in table {
            assert!(seen.insert(*code), "código duplicado: {code}");
            assert!(code.starts_with("UKJ-SCHEMA-"), "formato de código: {code}");
            assert!(
                *severity == "error" || *severity == "warning",
                "severidad desconocida: {severity}"
            );
            assert!(!meaning.is_empty(), "{code} sin significado");
        }
    }

    /// Carga el espejo JSON publicado en `docs/schema/`.
    fn published_schema() -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("docs")
            .join("schema")
            .join("architecture-manifest.schema.json");
        let raw = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("no se pudo leer {}: {e}", path.display()));
        serde_json::from_str(&raw).expect("el espejo JSON debe parsear")
    }

    fn str_array(v: Option<&Value>, what: &str) -> Vec<String> {
        let arr = v
            .and_then(|v| v.as_array())
            .unwrap_or_else(|| panic!("{what} debe ser array"));
        arr.iter()
            .map(|s| {
                s.as_str()
                    .unwrap_or_else(|| panic!("{what} debe contener strings"))
                    .to_string()
            })
            .collect()
    }

    fn obj_keys(v: Option<&Value>, what: &str) -> Vec<String> {
        let obj = v
            .and_then(|v| v.as_object())
            .unwrap_or_else(|| panic!("{what} debe ser objeto"));
        obj.keys().cloned().collect()
    }

    /// El espejo `docs/schema/architecture-manifest.schema.json` y el
    /// validador normativo no pueden divergir en la forma: mismas
    /// obligatoriedades, mismas claves admitidas, misma tabla de cuantización.
    #[test]
    fn espejo_json_y_validador_no_divergen() {
        let schema = published_schema();

        let mut root_required = str_array(schema.get("required"), "required raíz");
        root_required.sort();
        let mut expected: Vec<String> = ROOT_REQUIRED.iter().map(|s| s.to_string()).collect();
        expected.sort();
        assert_eq!(
            root_required, expected,
            "required raíz del espejo ≠ ROOT_REQUIRED del validador"
        );

        let mut root_keys = obj_keys(schema.get("properties"), "properties raíz");
        root_keys.sort();
        let mut expected: Vec<String> = ROOT_KEYS.iter().map(|s| s.to_string()).collect();
        expected.sort();
        assert_eq!(
            root_keys, expected,
            "properties raíz del espejo ≠ ROOT_KEYS del validador"
        );

        let layer = schema
            .get("$defs")
            .and_then(|d| d.get("layer"))
            .expect("$defs/layer");
        let mut layer_required = str_array(layer.get("required"), "required de layer");
        layer_required.sort();
        let mut expected: Vec<String> = LAYER_REQUIRED.iter().map(|s| s.to_string()).collect();
        expected.sort();
        assert_eq!(
            layer_required, expected,
            "required de layer ≠ LAYER_REQUIRED del validador"
        );

        let mut layer_keys = obj_keys(layer.get("properties"), "properties de layer");
        layer_keys.sort();
        let mut expected: Vec<String> = LAYER_KEYS.iter().map(|s| s.to_string()).collect();
        expected.sort();
        assert_eq!(
            layer_keys, expected,
            "properties de layer ≠ LAYER_KEYS del validador"
        );

        let mut quant_keys = obj_keys(
            layer
                .get("properties")
                .and_then(|q| q.get("quant"))
                .and_then(|q| q.get("properties")),
            "properties de layer/quant",
        );
        quant_keys.sort();
        let mut expected: Vec<String> = QUANT_KEYS.iter().map(|s| s.to_string()).collect();
        expected.sort();
        assert_eq!(
            quant_keys, expected,
            "properties de layer/quant ≠ QUANT_KEYS del validador"
        );

        let mut quants = str_array(
            schema
                .get("$defs")
                .and_then(|d| d.get("quant"))
                .and_then(|q| q.get("enum")),
            "$defs/quant enum",
        );
        quants.sort();
        let mut expected: Vec<String> = arch::known_quants().map(|s| s.to_string()).collect();
        expected.sort();
        assert_eq!(
            quants, expected,
            "enum de cuantizaciones del espejo ≠ tabla QUANT_FRACTIONS del validador"
        );
        assert!(
            quants.iter().all(|q| arch::is_known_quant(q)),
            "el espejo admite una cuantización que la aritmética de bytes no conoce"
        );

        // Roles de `density_by_role` = DENSITY_ROLES (F5.2).
        let mut roles = str_array(
            schema
                .get("properties")
                .and_then(|p| p.get("density_by_role"))
                .and_then(|d| d.get("propertyNames"))
                .and_then(|p| p.get("enum")),
            "density_by_role/propertyNames",
        );
        roles.sort();
        let mut expected: Vec<String> = DENSITY_ROLES.iter().map(|s| s.to_string()).collect();
        expected.sort();
        assert_eq!(
            roles, expected,
            "roles del espejo ≠ DENSITY_ROLES del validador"
        );

        // `quant_by_role` solo admite output y embedding (igual que el validador).
        let mut qbr = obj_keys(
            schema
                .get("properties")
                .and_then(|p| p.get("quant_by_role"))
                .and_then(|q| q.get("properties")),
            "quant_by_role/properties",
        );
        qbr.sort();
        let mut expected = vec!["embedding".to_string(), "output".to_string()];
        expected.sort();
        assert_eq!(qbr, expected, "claves de quant_by_role ≠ las del validador");

        // El patrón de densidad del espejo debe aceptar exactamente p1_p…p8_p,
        // igual que `density_value` (el alias p_p y p9_p…p12_p de F5.2 quedan
        // fuera a propósito; ver `density_value`).
        let pattern = schema
            .get("$defs")
            .and_then(|d| d.get("density"))
            .and_then(|d| d.get("pattern"))
            .and_then(|p| p.as_str())
            .expect("$defs/density/pattern");
        let re = fancy_regex::Regex::new(pattern).expect("patrón de densidad compilable");
        for n in 1..=8 {
            assert!(
                re.is_match(&format!("p{n}_p")).unwrap(),
                "el patrón {pattern} rechaza p{n}_p"
            );
        }
        for outside in ["p_p", "p9_p", "p12_p", "p0_p", "x"] {
            assert!(
                !re.is_match(outside).unwrap(),
                "el patrón {pattern} acepta {outside}, pero density_value lo rechaza con 103"
            );
        }
    }

    #[test]
    fn manifiesto_minimo_valido_no_produce_errores() {
        let r = validate(&tiny_manifest());
        assert!(r.ok, "esperaba ok, hallazgos: {:?}", r.issues);
        assert!(r.present);
        assert!(r.checks > 0);
        assert!(
            r.computed_bytes_per_token.is_some(),
            "debe recalcular bytes"
        );
    }

    #[test]
    fn campo_obligatorio_ausente_da_101() {
        let mut raw = tiny_manifest();
        raw.as_object_mut().unwrap().remove("hidden");
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_REQUIRED), "{:?}", r.issues);
    }

    #[test]
    fn tipo_incorrecto_da_102() {
        let mut raw = tiny_manifest();
        raw["hidden"] = json!("cuatro");
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_TYPE), "{:?}", r.issues);
    }

    #[test]
    fn kind_invalido_da_103() {
        let mut raw = tiny_manifest();
        raw["kind"] = json!("transformer");
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_VALUE), "{:?}", r.issues);
    }

    #[test]
    fn propiedad_desconocida_da_103() {
        let mut raw = tiny_manifest();
        raw["ancho_magico"] = json!(7);
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_VALUE), "{:?}", r.issues);
        assert!(r.message_of(CODE_VALUE).unwrap().contains("ancho_magico"));
    }

    #[test]
    fn layers_distinto_de_layer_da_104() {
        let mut raw = tiny_manifest();
        raw["layers"] = json!(3);
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_SHAPE), "{:?}", r.issues);
    }

    #[test]
    fn index_desalineado_da_104() {
        let mut raw = tiny_manifest();
        raw["layer"][0]["index"] = json!(5);
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_SHAPE), "{:?}", r.issues);
    }

    #[test]
    fn hidden_cero_da_105() {
        let mut raw = tiny_manifest();
        raw["hidden"] = json!(0);
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_RANGE), "{:?}", r.issues);
    }

    #[test]
    fn sliding_sin_window_da_101() {
        let mut raw = tiny_manifest();
        raw["layer"][0]["attention"] = json!("sliding");
        raw["layer"][0]["window"] = Value::Null;
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_REQUIRED), "{:?}", r.issues);
        assert!(r.message_of(CODE_REQUIRED).unwrap().contains("window"));
    }

    #[test]
    fn version_futura_solo_avisa() {
        let mut raw = tiny_manifest();
        raw["version"] = json!(9);
        let r = validate(&raw);
        assert!(r.ok, "una versión futura no debe rechazar: {:?}", r.issues);
        assert!(r.has(CODE_VERSION), "{:?}", r.issues);
        assert_eq!(r.warnings, 1);
    }

    #[test]
    fn cuantizacion_desconocida_da_202() {
        let mut raw = tiny_manifest();
        raw["layer"][0]["quant"]["attn_q"] = json!("Q7_Z");
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_UNKNOWN_QUANT), "{:?}", r.issues);
        assert!(r.message_of(CODE_UNKNOWN_QUANT).unwrap().contains("attn_q"));
    }

    #[test]
    fn densidad_invalida_da_103() {
        let mut raw = tiny_manifest();
        raw["density_by_role"] = json!({"expert": "p9_p"});
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_VALUE), "{:?}", r.issues);
    }

    #[test]
    fn rol_desconocido_en_density_by_role_da_103() {
        let mut raw = tiny_manifest();
        raw["density_by_role"] = json!({"experts": "p8_p"});
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_VALUE), "{:?}", r.issues);
    }

    #[test]
    fn presupuesto_declarado_incoherente_da_201() {
        let mut raw = tiny_manifest();
        let m: Architecture = serde_json::from_value(raw.clone()).unwrap();
        let real = arch::breakdown(&m).unwrap().total;
        raw["active_bytes_per_token"] = json!(real * 2);
        let r = validate(&raw);
        assert!(!r.ok);
        assert!(r.has(CODE_BUDGET), "{:?}", r.issues);
        let msg = r.message_of(CODE_BUDGET).unwrap();
        assert!(
            msg.contains(&real.to_string()),
            "el mensaje trae el recálculo: {msg}"
        );

        // Con el valor exacto, en cambio, cuadra.
        raw["active_bytes_per_token"] = json!(real);
        let r = validate(&raw);
        assert!(r.ok, "{:?}", r.issues);
        assert_eq!(r.computed_bytes_per_token, Some(real));
        assert_eq!(r.declared_bytes_per_token, real);
    }

    /// Manifiesto lo bastante grande para que el techo en MB decimales
    /// signifique algo: con el minimo de 1 MB cualquier techo ≥ 1 MB cabe.
    fn big_manifest() -> Value {
        let mut raw = tiny_manifest();
        raw["hidden"] = json!(4096);
        raw["layers"] = json!(48);
        raw["heads"] = json!(32);
        raw["kv_heads"] = json!(8);
        raw["head_dim"] = json!(128);
        raw["vocab"] = json!(32000);
        raw["context"] = json!(4096);
        let layer = |i: u64| {
            json!({
                "index": i,
                "width": 4096,
                "attention": "full",
                "window": null,
                "experts": 8,
                "top_k": 2,
                "shared_experts": 1,
                "intermediate": 11008,
                "expert_intermediate": 2048,
                "post_attention_norm": false,
                "quant": {"attn_q": "F32", "attn_k": "F32", "attn_v": "F32",
                          "attn_o": "F32", "expert_gate": "F32", "expert_up": "F32",
                          "expert_down": "F32", "router": "F32"}
            })
        };
        raw["layer"] = json!((0..48).map(layer).collect::<Vec<_>>());
        let m: Architecture = serde_json::from_value(raw.clone()).unwrap();
        let real = arch::breakdown(&m).unwrap().total;
        raw["active_bytes_per_token"] = json!(real);
        raw
    }

    #[test]
    fn techo_de_ram_decimal_es_207() {
        let raw = big_manifest();
        let m: Architecture = serde_json::from_value(raw.clone()).unwrap();
        let total = arch::breakdown(&m).unwrap().total;
        assert!(
            total > crate::budget::MB,
            "el manifiesto debe pasar de 1 MB"
        );

        // Un techo por debajo del desglose no cabe (MB decimales: 1 GB = 1000 MB).
        // `mb * MB < total` porque restamos 1 byte antes de dividir.
        let mb = (total - 1) / crate::budget::MB;
        let ctx = Context {
            ram_budget_mb: mb,
            ..Context::default()
        };
        let r = validate_value(&raw, &ctx, "json:test");
        assert!(!r.ok, "con techo {mb} MB debería rechazar");
        assert!(r.has(CODE_RAM), "{:?}", r.issues);
        assert_eq!(r.ram_budget_mb, mb);
        assert!(
            mb * crate::budget::MB < total,
            "el techo queda por debajo del desglose"
        );

        // Un MB por encima del desglose cabe.
        let ctx = Context {
            ram_budget_mb: mb + 1,
            ..Context::default()
        };
        let r = validate_value(&raw, &ctx, "json:test");
        assert!(r.ok, "{:?}", r.issues);
    }

    #[test]
    fn manifiesto_ausente_es_aviso() {
        let r = validate_value(&Value::Null, &Context::default(), "json:test");
        assert!(r.ok, "F5.1 permite contenedores sin manifiesto");
        assert!(!r.present);
        assert_eq!(r.warnings, 1);
        assert!(r.has(CODE_MANIFEST_ABSENT));
    }

    #[test]
    fn manifiesto_ausente_con_presupuesto_es_error() {
        let ctx = Context {
            ram_budget_mb: 1024,
            ..Context::default()
        };
        let r = validate_value(&Value::Null, &ctx, "json:test");
        assert!(!r.ok, "sin manifiesto no se puede presupuestar");
        assert!(r.has(CODE_MANIFEST_ABSENT));
    }

    #[test]
    fn raiz_no_objeto_da_102() {
        let r = validate(&json!([1, 2, 3]));
        assert!(!r.ok);
        assert!(r.has(CODE_TYPE), "{:?}", r.issues);
    }
}
