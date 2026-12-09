use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

pub const MAGIC: &[u8; 4] = b"UKJ1";
pub const VERSION: u32 = 1;
pub const PREAMBLE_LEN: u64 = 88;
pub const TRAILER_LEN: u64 = 32;
pub const ALIGN: u64 = 64;
pub const SUBS_MAGIC: &[u8; 4] = b"SUBS";
pub const SUBS_VERSION: u32 = 1;
pub const MAX_HEADER: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Header {
    pub format: String,
    pub version: u32,
    #[serde(default)]
    pub created_at: Option<String>,
    /// Número total de partes cuando el modelo está repartido. Ausente o 1 = fichero único.
    #[serde(default)]
    pub partes: Option<u32>,
    /// Índice 1-based de esta parte. Ausente o 1 cuando partes es 1.
    #[serde(default)]
    pub parte: Option<u32>,
    #[serde(default)]
    pub generator: Option<String>,
    #[serde(default)]
    pub layout: serde_json::Value,
    #[serde(default)]
    pub model: Model,
    pub payload: Payload,
    pub routes: Vec<Route>,
    pub operators: Vec<serde_json::Value>,
    pub densities: Densities,
    pub tensors: Vec<Tensor>,
    /// Taxonomías de mundos embebidas (una por arquitectura). Un contenedor
    /// antiguo no las trae y el runtime cae al `worlds/<arch>.json` externo.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub worlds: Vec<EmbeddedWorlds>,
    /// Manifiesto de arquitectura (F5.1). Opcional: los `.ukj` anteriores no
    /// lo traen y cargan con presupuesto "desconocido".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<Architecture>,
}

/// Manifiesto de arquitectura embebido en la cabecera (F5.1).
///
/// Describe la arquitectura capa a capa y declara el máximo de bytes activos
/// por token que el contenedor dice necesitar. El runtime recalcula ese número
/// desde los campos estructurales y rechaza la carga si no cuadra.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Architecture {
    #[serde(default = "arch_version")]
    pub version: u32,
    /// `moe` o `dense`.
    #[serde(default)]
    pub kind: String,
    pub hidden: usize,
    pub layers: usize,
    #[serde(default)]
    pub heads: usize,
    #[serde(default)]
    pub kv_heads: usize,
    #[serde(default)]
    pub head_dim: usize,
    #[serde(default)]
    pub vocab: usize,
    #[serde(default)]
    pub context: usize,
    /// Presupuesto declarado: máximo de bytes activos por token.
    pub active_bytes_per_token: u64,
    /// Cuantización por rol fuera de las capas: `output`, `embedding`.
    #[serde(default)]
    pub quant_by_role: BTreeMap<String, String>,
    #[serde(default)]
    pub layer: Vec<ArchLayer>,
}

fn arch_version() -> u32 {
    1
}

/// Una capa del manifiesto: ancho, routing, atención y cuantización por rol.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ArchLayer {
    #[serde(default)]
    pub index: usize,
    #[serde(default)]
    pub width: usize,
    /// `full` o `sliding`.
    #[serde(default)]
    pub attention: String,
    #[serde(default)]
    pub window: Option<usize>,
    #[serde(default)]
    pub experts: usize,
    #[serde(default)]
    pub top_k: usize,
    #[serde(default)]
    pub shared_experts: usize,
    /// Ancho del FFN denso/compartido.
    #[serde(default)]
    pub intermediate: usize,
    /// Ancho del FFN de cada experto (si difiere del compartido).
    #[serde(default)]
    pub expert_intermediate: usize,
    #[serde(default)]
    pub post_attention_norm: bool,
    /// Cuantización por rol: `attn_q`, `attn_k`, `attn_v`, `attn_o`,
    /// `expert_gate`, `expert_up`, `expert_down`, `shared_*`, `router`.
    #[serde(default)]
    pub quant: BTreeMap<String, String>,
}

/// Taxonomía de mundos guardada dentro de la cabecera.
///
/// `worlds` es el array que consume el router y `checksum` su huella
/// canónica (`sha256:<hex>`), para detectar cabeceras manipuladas o
/// convertidas con otro archivo de mundos.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EmbeddedWorlds {
    pub id: String,
    pub architecture: String,
    pub feature_dim: usize,
    #[serde(default = "embedded_worlds_version")]
    pub version: u32,
    pub worlds: serde_json::Value,
    pub checksum: String,
}

fn embedded_worlds_version() -> u32 {
    1
}

/// JSON canónico: claves ordenadas, sin espacios y sin decimales (los
/// enteros se escriben tal cual). Lo usan el conversor (Python) y el
/// verificador (Rust) para que la huella coincida en ambos lados.
pub fn canonical_json(value: &serde_json::Value) -> crate::error::Result<String> {
    let mut out = String::new();
    write_canonical(value, &mut out)?;
    Ok(out)
}

fn write_canonical(value: &serde_json::Value, out: &mut String) -> crate::error::Result<()> {
    use serde_json::Value;
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                let f = n.as_f64().unwrap_or(0.0);
                if !f.is_finite() || f.fract() != 0.0 {
                    return Err(crate::error::Error::new(
                        "el checksum canónico no admite números decimales; usa enteros",
                    ));
                }
                out.push_str(&(f as i64).to_string());
            }
        }
        Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(key).unwrap_or_default());
                out.push(':');
                write_canonical(&map[*key], out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// `sha256:<hex>` del JSON canónico de `value`.
pub fn canonical_checksum(value: &serde_json::Value) -> crate::error::Result<String> {
    use sha2::{Digest, Sha256};
    let text = canonical_json(value)?;
    Ok(format!(
        "sha256:{}",
        hex::encode(Sha256::digest(text.as_bytes()))
    ))
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Model {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default)]
    pub quantization: Option<String>,
    #[serde(default)]
    pub tensor_count: Option<u64>,
    #[serde(default)]
    pub parameter_count: Option<u64>,
    #[serde(default)]
    pub metadata_sha256: Option<String>,
    #[serde(default)]
    pub source: serde_json::Value,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Payload {
    pub length: u64,
    #[serde(default)]
    pub alignment: u64,
    #[serde(default)]
    pub sha256: Option<String>,
    /// Tensor original cuando esta entrada nació de `continue parameter`.
    #[serde(default)]
    pub continued_from: Option<String>,
    /// Parámetro independiente sin subparámetros propios.
    #[serde(default)]
    pub independent: bool,
    /// Offset del corte dentro del tensor original.
    #[serde(default)]
    pub source_offset: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Route {
    pub id: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub auto: bool,
    #[serde(default)]
    pub tensors: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Densities {
    pub default: String,
    #[serde(default)]
    pub allowed: Vec<String>,
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
    #[serde(default)]
    pub declarations: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tensor {
    pub name: String,
    #[serde(default)]
    pub dims: Vec<u64>,
    #[serde(default)]
    pub ggml_type: u32,
    #[serde(rename = "type", default)]
    pub type_name: String,
    pub offset: u64,
    pub nbytes: u64,
    #[serde(default)]
    pub rows: Option<u64>,
    #[serde(default)]
    pub route: Option<String>,
    #[serde(default)]
    pub density: Option<String>,
    pub subs: Vec<Sub>,
    #[serde(default)]
    pub sha256: Option<String>,
    /// Tensor original cuando esta entrada nació de `continue parameter`.
    #[serde(default)]
    pub continued_from: Option<String>,
    /// Parámetro independiente sin subparámetros propios.
    #[serde(default)]
    pub independent: bool,
    /// Offset del corte dentro del tensor original.
    #[serde(default)]
    pub source_offset: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sub {
    pub index: u32,
    #[serde(default)]
    pub row_start: u64,
    #[serde(default)]
    pub row_count: u64,
    pub byte_offset: u64,
    pub nbytes: u64,
}

pub fn parse_density(code: &str) -> Result<u32> {
    let lower = code.trim().to_ascii_lowercase();
    let canonical = match lower.as_str() {
        "p_p" | "p" => "p1_p".to_string(),
        _ => lower,
    };
    let rest = canonical
        .strip_prefix('p')
        .and_then(|s| s.strip_suffix("_p"))
        .ok_or_else(|| {
            Error::new(format!(
                "densidad '{code}' inválida; usa p1_p…p8_p (p_p equivale a p1_p)"
            ))
        })?;
    let n: u32 = rest.parse().map_err(|_| {
        Error::new(format!(
            "densidad '{code}' inválida; usa p1_p…p8_p (p_p equivale a p1_p)"
        ))
    })?;
    if !(1..=12).contains(&n) || n.to_string() != rest {
        return Err(Error::new(format!(
            "densidad '{code}' inválida; usa p1_p…p8_p; p9_p…p12_p son solo para el experimento >p8_p"
        )));
    }
    Ok(n)
}

pub fn validate_header(header: &Header, payload_len: u64) -> Result<()> {
    if header.format != "UKJ" {
        return Err(Error::new("la cabecera no declara format=UKJ"));
    }
    if header.version != VERSION {
        return Err(Error::new(format!(
            "versión de esquema {} no soportada (se espera {VERSION})",
            header.version
        )));
    }
    if let Some(partes) = header.partes {
        if partes < 1 {
            return Err(Error::new("el campo 'partes' debe ser un entero >= 1"));
        }
        if let Some(parte) = header.parte {
            if parte < 1 || parte > partes {
                return Err(Error::new(format!(
                    "el campo 'parte' debe estar entre 1 y {partes}"
                )));
            }
            if partes == 1 && parte != 1 {
                return Err(Error::new(
                    "el campo 'parte' debe ser 1 cuando 'partes' es 1",
                ));
            }
        } else if partes != 1 {
            return Err(Error::new(
                "la cabecera declara 'partes' pero falta 'parte'",
            ));
        }
    } else if header.parte.is_some() {
        return Err(Error::new("la cabecera declara 'parte' pero no 'partes'"));
    }
    if header.tensors.is_empty() {
        return Err(Error::new("la cabecera no contiene tensores"));
    }
    if header.payload.length != payload_len {
        return Err(Error::new(format!(
            "payload.length {} no coincide con el contenedor {payload_len}",
            header.payload.length
        )));
    }

    let mut names: HashSet<&str> = HashSet::new();
    let mut intervals: Vec<(u64, u64, &str)> = Vec::new();
    for t in &header.tensors {
        if t.name.is_empty() || !names.insert(t.name.as_str()) {
            return Err(Error::new(format!(
                "tensor inválido o duplicado: {:?}",
                t.name
            )));
        }
        if t.nbytes == 0 {
            return Err(Error::new(format!("tensor '{}': nbytes inválido", t.name)));
        }
        let end = t
            .offset
            .checked_add(t.nbytes)
            .ok_or_else(|| Error::new(format!("tensor '{}': offset desbordado", t.name)))?;
        if end > payload_len {
            return Err(Error::new(format!(
                "tensor '{}' fuera del payload ({end} > {payload_len})",
                t.name
            )));
        }
        intervals.push((t.offset, end, t.name.as_str()));

        // Los subparámetros deben ser contiguos y sumar el tensor completo.
        if t.subs.is_empty() {
            return Err(Error::new(format!(
                "tensor '{}': sin subparámetros",
                t.name
            )));
        }
        let mut cursor = 0u64;
        for (i, s) in t.subs.iter().enumerate() {
            if s.index as usize != i {
                return Err(Error::new(format!(
                    "tensor '{}': índices de subparámetro no consecutivos",
                    t.name
                )));
            }
            if s.byte_offset != cursor {
                return Err(Error::new(format!(
                    "tensor '{}': subparámetros no contiguos",
                    t.name
                )));
            }
            if s.nbytes == 0 {
                return Err(Error::new(format!(
                    "tensor '{}': subparámetro con tamaño inválido",
                    t.name
                )));
            }
            cursor += s.nbytes;
        }
        if cursor != t.nbytes {
            return Err(Error::new(format!(
                "tensor '{}': los subparámetros suman {cursor} y el tensor {}",
                t.name, t.nbytes
            )));
        }
        if let Some(density) = &t.density {
            let p = parse_density(density)?;
            if p as usize != t.subs.len() {
                return Err(Error::new(format!(
                    "tensor '{}': densidad {density} no coincide con {} subparámetros",
                    t.name,
                    t.subs.len()
                )));
            }
        }
    }

    intervals.sort_by_key(|x| x.0);
    let mut prev_end = 0u64;
    let mut prev_name = "";
    for (start, end, name) in intervals {
        if start < prev_end {
            return Err(Error::new(format!(
                "tensores solapados: '{prev_name}' y '{name}'"
            )));
        }
        prev_end = end;
        prev_name = name;
    }

    if header.routes.is_empty() {
        return Err(Error::new("la cabecera no contiene rutas"));
    }
    let mut route_ids: HashSet<&str> = HashSet::new();
    let mut referenced: HashSet<&str> = HashSet::new();
    for r in &header.routes {
        if r.id.is_empty() || !route_ids.insert(r.id.as_str()) {
            return Err(Error::new(format!("ruta inválida o duplicada: {:?}", r.id)));
        }
        for name in &r.tensors {
            if !names.contains(name.as_str()) {
                return Err(Error::new(format!(
                    "ruta '{}' referencia un tensor inexistente: '{name}'",
                    r.id
                )));
            }
            if !referenced.insert(name.as_str()) {
                return Err(Error::new(format!(
                    "tensor '{name}' asignado a más de una ruta"
                )));
            }
        }
    }
    if referenced.len() != names.len() {
        let missing = names.len() - referenced.len();
        return Err(Error::new(format!(
            "{missing} tensores sin ruta en la cabecera"
        )));
    }

    if header.operators.is_empty() {
        return Err(Error::new("la cabecera no contiene operadores"));
    }
    for op in &header.operators {
        if op.get("name").and_then(|v| v.as_str()).is_none() {
            return Err(Error::new("operador sin nombre"));
        }
    }
    parse_density(&header.densities.default)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_worlds() -> serde_json::Value {
        json!([{
            "id": "codigo",
            "label": "Código",
            "priority": 10,
            "provisional": false,
            "examples": ["escribe una función"],
            "routes": [],
            "experts": [0, 1],
            "experts_by_layer": [[0], [1]]
        }])
    }

    /// La huella debe coincidir byte a byte con `canonical_checksum` de
    /// `converter/ukj_convert/format.py`; si cambia, los `.ukj` convertidos
    /// dejan de verificar. Valor fijado con esa implementación.
    #[test]
    fn canonical_checksum_matches_converter() {
        let checksum = canonical_checksum(&sample_worlds()).unwrap();
        assert_eq!(
            checksum,
            "sha256:1431b00130ec69a5a2fdf463740323428a839cf02413c20ccbdbef9546c853b5"
        );
    }

    #[test]
    fn embedded_worlds_roundtrip() {
        let worlds = sample_worlds();
        let e = EmbeddedWorlds {
            id: "gpt-oss".into(),
            architecture: "gpt-oss".into(),
            feature_dim: 1024,
            version: 1,
            checksum: canonical_checksum(&worlds).unwrap(),
            worlds,
        };
        let text = serde_json::to_string(&e).unwrap();
        let back: EmbeddedWorlds = serde_json::from_str(&text).unwrap();
        assert_eq!(e, back);
    }

    /// Una cabecera antigua (sin `worlds`) sigue deserializando y deja el
    /// vector vacío, que es lo que espera el runtime.
    #[test]
    fn header_without_worlds_deserializes_empty() {
        let minimal = json!({
            "format": "UKJ",
            "version": 1,
            "created_at": "2026-01-01T00:00:00Z",
            "generator": "test",
            "layout": {"header": "json-utf8"},
            "model": {"id": "m", "name": "m", "architecture": "gpt-oss",
                      "quantization": "q4_k_s", "tensor_count": 1,
                      "parameter_count": 1, "metadata_sha256": "00"},
            "payload": {"length": 64, "alignment": 64, "sha256": "00"},
            "routes": [],
            "operators": [],
            "densities": {"default": "p1_p"},
            "tensors": []
        });
        let h: Header = serde_json::from_value(minimal).unwrap();
        assert!(h.worlds.is_empty());
    }
}
