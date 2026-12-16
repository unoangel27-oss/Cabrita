use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

pub const MAGIC: &[u8; 4] = b"UKJ1";
pub const VERSION: u32 = 1;
pub const PREAMBLE_LEN: u64 = 88;
pub const TRAILER_LEN: u64 = 32;
pub const ALIGN: u64 = 64;
pub const SUBS_MAGIC: &[u8; 4] = b"SUBS";
/// v2: mapa de ejecución (rol, afinidad, orden de carga) y payload denso.
pub const SUBS_VERSION: u32 = 2;
/// Los `.subs` v1 siguen siendo legibles; solo se regeneran para v2.
pub const SUBS_VERSION_MIN: u32 = 1;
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
    /// Densidad `p_p` declarada por rol arquitectónico (F5.2). Debe coincidir
    /// con los subárboles de `densities.subtrees`; un `.ukj` antiguo no la trae.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub density_by_role: BTreeMap<String, String>,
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
    /// Densidad fina por subárbol arquitectónico (F5.2). Opcional: los `.ukj`
    /// anteriores reparten la densidad por tensor o por ruta.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subtrees: Vec<DensitySubtree>,
}

/// Densidad `p_p` de un subárbol: un conjunto de roles arquitectónicos con la
/// misma granularidad de subparámetros. Los recuentos son los reales que el
/// conversor midió al escribir el contenedor (0 = no declarados).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DensitySubtree {
    /// Identificador legible, p. ej. `expertos` o `densos`.
    pub id: String,
    /// Densidad que cumplen todos los tensores del subárbol.
    pub code: String,
    /// Selectores que cubre: roles (`expert`, `attention`, …) o grupos
    /// (`experts`, `dense`).
    pub roles: Vec<String>,
    #[serde(default)]
    pub tensors: usize,
    #[serde(default)]
    pub subs: usize,
    /// Bytes que ocupan en la cabecera las entradas de índice de sus tensores.
    #[serde(default)]
    pub index_bytes: u64,
}

/// Roles arquitectónicos que entiende la densidad por subárbol.
pub const DENSITY_ROLES: &[&str] = &[
    "expert",
    "attention",
    "router",
    "shared",
    "embedding",
    "output",
    "norm",
    "other",
];

/// Nombre del rol de un tensor, sin el sufijo de `continue parameter`.
pub fn density_role(name: &str) -> &'static str {
    let name = strip_continued_suffix(name);
    if name.ends_with("_exps.weight") {
        "expert"
    } else if name.ends_with("ffn_gate_inp.weight") {
        "router"
    } else if name.ends_with("_shexp.weight") {
        "shared"
    } else if name.ends_with(".attn_q.weight")
        || name.ends_with(".attn_k.weight")
        || name.ends_with(".attn_v.weight")
        || name.ends_with(".attn_output.weight")
    {
        "attention"
    } else if name == "token_embd.weight" {
        "embedding"
    } else if name == "output.weight" {
        "output"
    } else if name.ends_with("_norm.weight") {
        "norm"
    } else {
        "other"
    }
}

/// Afinidad de routing que consume una copia según su rol. Es la única
/// correspondencia válida: el mapa de ejecución del `.subs` v2 la declara
/// explícitamente y el lector la contrasta con el rol.
pub fn subs_affinity(role: &str) -> &'static str {
    match role {
        "expert" => "experts",
        "router" => "router",
        "shared" => "shared",
        "attention" => "attention",
        "embedding" => "embedding",
        "output" => "output",
        "norm" => "norm",
        _ => "dense",
    }
}

fn strip_continued_suffix(name: &str) -> &str {
    if let Some((base, tail)) = name.rsplit_once(".c") {
        if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) {
            return base;
        }
    }
    name
}

/// Roles que cubre un selector. Devuelve `None` si el selector no existe.
pub fn density_selector_roles(selector: &str) -> Option<&'static [&'static str]> {
    match selector {
        "expert" | "experts" => Some(&["expert"]),
        "attention" => Some(&["attention"]),
        "router" => Some(&["router"]),
        "shared" => Some(&["shared"]),
        "embedding" => Some(&["embedding"]),
        "output" => Some(&["output"]),
        "norm" => Some(&["norm"]),
        "other" => Some(&["other"]),
        "dense" => Some(&[
            "attention",
            "router",
            "shared",
            "embedding",
            "output",
            "norm",
            "other",
        ]),
        _ => None,
    }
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
    validate_subtrees(header)?;
    Ok(())
}

/// Rol → (subárbol, densidad) que lo posee. Los selectores de rol exacto
/// ganan sobre los grupos `dense`/`experts`; dos subárboles con la misma
/// especificidad sobre un rol son un error.
/// Resuelve qué subárbol (F5.2) cubre cada rol arquitectónico y con qué
/// código de densidad, aplicando la precedencia de selectores (los roles
/// concretos ganan a los grupos `experts`/`dense`).
///
/// Público para que el validador F5.5 (`schema.rs`) lea la misma relación
/// que `validate_subtrees` valida al abrir; no debe reimplementarse fuera.
pub fn subtree_owners(header: &Header) -> Result<std::collections::HashMap<&str, (&str, &str)>> {
    let mut candidates: std::collections::HashMap<&str, Vec<(u8, &str, &str)>> =
        std::collections::HashMap::new();
    let mut ids: HashSet<&str> = HashSet::new();
    for st in &header.densities.subtrees {
        if st.id.is_empty() || !ids.insert(st.id.as_str()) {
            return Err(Error::new(format!(
                "subárbol de densidad inválido o duplicado: {:?}",
                st.id
            )));
        }
        parse_density(&st.code)?;
        if st.roles.is_empty() {
            return Err(Error::new(format!(
                "subárbol '{}': no declara ningún rol",
                st.id
            )));
        }
        for selector in &st.roles {
            let roles = density_selector_roles(selector).ok_or_else(|| {
                Error::new(format!(
                    "subárbol '{}': selector desconocido '{selector}'; usa expert/experts, attention, router, shared, embedding, output, norm, other o dense",
                    st.id
                ))
            })?;
            let specificity = if selector == "dense" || selector == "experts" {
                0
            } else {
                1
            };
            for role in roles {
                candidates.entry(role).or_default().push((
                    specificity,
                    st.id.as_str(),
                    st.code.as_str(),
                ));
            }
        }
    }
    let mut owner: std::collections::HashMap<&str, (&str, &str)> = std::collections::HashMap::new();
    for (role, mut cands) in candidates {
        cands.sort_by_key(|c| std::cmp::Reverse(c.0));
        if cands.len() > 1 && cands[0].0 == cands[1].0 {
            return Err(Error::new(format!(
                "el rol '{role}' está cubierto por los subárboles '{}' y '{}'",
                cands[0].1, cands[1].1
            )));
        }
        owner.insert(role, (cands[0].1, cands[0].2));
    }
    Ok(owner)
}

/// Valida la densidad por subárbol (F5.2) y su coherencia con los
/// subparámetros reales de cada tensor y con el manifiesto de arquitectura.
fn validate_subtrees(header: &Header) -> Result<()> {
    let owner = subtree_owners(header)?;

    // Cada tensor de un rol cubierto debe declarar exactamente esa densidad.
    let mut counts: std::collections::HashMap<&str, (usize, usize)> =
        std::collections::HashMap::new();
    for t in &header.tensors {
        let Some((id, code)) = owner.get(density_role(&t.name)).copied() else {
            continue;
        };
        let actual = t.density.as_deref().ok_or_else(|| {
            Error::new(format!(
                "tensor '{}' del subárbol '{id}': falta 'density' (el subárbol declara {code})",
                t.name
            ))
        })?;
        if actual != code {
            return Err(Error::new(format!(
                "tensor '{}' del subárbol '{id}': densidad {actual} no coincide con la declarada {code} ({} subparámetros)",
                t.name,
                t.subs.len()
            )));
        }
        let entry = counts.entry(id).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += t.subs.len();
    }
    for st in &header.densities.subtrees {
        let (n_tensors, n_subs) = counts.get(st.id.as_str()).copied().unwrap_or((0, 0));
        if n_tensors == 0 {
            return Err(Error::new(format!(
                "subárbol '{}': no cubre ningún tensor (roles: {})",
                st.id,
                st.roles.join(", ")
            )));
        }
        if st.tensors != 0 && st.tensors != n_tensors {
            return Err(Error::new(format!(
                "subárbol '{}': declara {} tensores y tiene {n_tensors}",
                st.id, st.tensors
            )));
        }
        if st.subs != 0 && st.subs != n_subs {
            return Err(Error::new(format!(
                "subárbol '{}': declara {} subparámetros y tiene {n_subs}",
                st.id, st.subs
            )));
        }
    }

    // El manifiesto de arquitectura (F5.1) y los subárboles deben coincidir.
    if let Some(arch) = &header.architecture {
        for (role, code) in &arch.density_by_role {
            if !DENSITY_ROLES.contains(&role.as_str()) {
                return Err(Error::new(format!(
                    "el manifiesto declara densidad para un rol desconocido: '{role}'"
                )));
            }
            match owner.get(role.as_str()) {
                Some((id, covered)) if *covered == code.as_str() => {}
                Some((id, covered)) => {
                    return Err(Error::new(format!(
                        "el manifiesto declara {role}={code} y el subárbol '{id}' usa {covered}"
                    )))
                }
                None => {
                    let present = header
                        .tensors
                        .iter()
                        .any(|t| density_role(&t.name) == role.as_str());
                    if present {
                        return Err(Error::new(format!(
                            "el manifiesto declara {role}={code} y la cabecera no tiene ningún subárbol que cubra ese rol"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Valida los `index_bytes` declarados contra el tamaño real de las entradas
/// de tensor en la cabecera JSON original. Se mide sobre los bytes escritos
/// (claves ordenadas y JSON compacto), no sobre una reserialización tipada.
pub fn validate_subtree_index(header: &Header, raw: &serde_json::Value) -> Result<()> {
    if header.densities.subtrees.is_empty() {
        return Ok(());
    }
    let owner = subtree_owners(header)?;
    let Some(list) = raw.get("tensors").and_then(|v| v.as_array()) else {
        return Ok(());
    };
    let mut measured: std::collections::HashMap<&str, u64> = std::collections::HashMap::new();
    for entry in list {
        let Some(name) = entry.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some((id, _)) = owner.get(density_role(name)).copied() else {
            continue;
        };
        let bytes = serde_json::to_vec(entry)
            .map(|b| b.len() as u64)
            .unwrap_or(0);
        *measured.entry(id).or_insert(0) += bytes;
    }
    for st in &header.densities.subtrees {
        let actual = measured.get(st.id.as_str()).copied().unwrap_or(0);
        if st.index_bytes != actual {
            return Err(Error::new(format!(
                "subárbol '{}': declara {} bytes de índice y mide {actual}",
                st.id, st.index_bytes
            )));
        }
    }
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

    #[test]
    fn density_roles_classify_tensors() {
        assert_eq!(density_role("blk.0.ffn_gate_exps.weight"), "expert");
        assert_eq!(density_role("blk.3.ffn_up_exps.weight.c1"), "expert");
        assert_eq!(density_role("blk.0.ffn_gate_inp.weight"), "router");
        assert_eq!(density_role("blk.0.ffn_gate_shexp.weight"), "shared");
        assert_eq!(density_role("blk.0.attn_q.weight"), "attention");
        assert_eq!(density_role("blk.0.attn_output.weight"), "attention");
        assert_eq!(density_role("token_embd.weight"), "embedding");
        assert_eq!(density_role("output.weight"), "output");
        assert_eq!(density_role("blk.0.attn_norm.weight"), "norm");
        assert_eq!(density_role("blk.0.attn_bias"), "other");
        assert_eq!(density_role("blk.0.weight.c12"), "other");
    }

    fn subtree_header_json(subtrees: serde_json::Value, density: &str) -> serde_json::Value {
        json!({
            "format": "UKJ",
            "version": 1,
            "model": {"id": "m"},
            "payload": {"length": 64, "alignment": 8},
            "routes": [{"id": "global", "tensors": ["token_embd.weight"]}],
            "operators": [{"name": "stop-subparameter"}],
            "densities": {"default": "p1_p", "subtrees": subtrees},
            "tensors": [{
                "name": "token_embd.weight",
                "dims": [2],
                "ggml_type": 0,
                "type": "F32",
                "offset": 0,
                "nbytes": 8,
                "rows": 1,
                "density": density,
                "subs": [{"index": 0, "row_start": 0, "row_count": 0,
                          "byte_offset": 0, "nbytes": 8}]
            }]
        })
    }

    fn subtree_header(subtrees: serde_json::Value, density: &str) -> Header {
        serde_json::from_value(subtree_header_json(subtrees, density)).unwrap()
    }

    fn coherent_subtree() -> serde_json::Value {
        json!([{"id": "densos", "code": "p1_p", "roles": ["dense"],
                "tensors": 1, "subs": 1, "index_bytes": 120}])
    }

    #[test]
    fn subtree_density_accepts_coherent_header() {
        let h = subtree_header(coherent_subtree(), "p1_p");
        validate_header(&h, 64).unwrap();
    }

    #[test]
    fn subtree_density_rejects_code_mismatch() {
        let h = subtree_header(coherent_subtree(), "p1_p");
        let mut h2 = h.clone();
        h2.densities.subtrees[0].code = "p2_p".into();
        let err = validate_header(&h2, 64).unwrap_err().to_string();
        assert!(err.contains("no coincide con la declarada"), "{err}");
        assert!(err.contains("token_embd.weight"), "{err}");
    }

    #[test]
    fn subtree_density_specific_selector_wins_over_group() {
        let trees = json!([
            {"id": "embedding", "code": "p1_p", "roles": ["embedding"]},
            {"id": "dense", "code": "p1_p", "roles": ["dense"]}
        ]);
        let h = subtree_header(trees, "p1_p");
        // El rol exacto `embedding` gana sobre el grupo `dense`, que lo cubre.
        let owners = subtree_owners(&h).unwrap();
        assert_eq!(owners["embedding"].0, "embedding");
    }

    #[test]
    fn subtree_density_rejects_duplicate_specificity() {
        let trees = json!([
            {"id": "a", "code": "p1_p", "roles": ["attention"]},
            {"id": "b", "code": "p1_p", "roles": ["attention"]}
        ]);
        let h = subtree_header(trees, "p1_p");
        let err = validate_header(&h, 64).unwrap_err().to_string();
        assert!(err.contains("cubierto por los subárboles"), "{err}");
    }

    #[test]
    fn subtree_density_rejects_no_coverage() {
        let trees = json!([{"id": "x", "code": "p1_p", "roles": ["attention"]}]);
        let h = subtree_header(trees, "p1_p");
        let err = validate_header(&h, 64).unwrap_err().to_string();
        assert!(err.contains("no cubre ningún tensor"), "{err}");
    }

    #[test]
    fn subtree_index_must_match_measured() {
        let raw = subtree_header_json(coherent_subtree(), "p1_p");
        let mut h: Header = serde_json::from_value(raw.clone()).unwrap();
        let measured = serde_json::to_vec(&raw["tensors"][0]).unwrap().len() as u64;
        h.densities.subtrees[0].index_bytes = measured;
        validate_subtree_index(&h, &raw).unwrap();

        h.densities.subtrees[0].index_bytes = measured + 1;
        let err = validate_subtree_index(&h, &raw).unwrap_err().to_string();
        assert!(err.contains("bytes de índice"), "{err}");
    }

    #[test]
    fn subtree_density_rejects_unknown_selector() {
        let trees = json!([{"id": "x", "code": "p1_p", "roles": ["experto"]}]);
        let h = subtree_header(trees, "p1_p");
        let err = validate_header(&h, 64).unwrap_err().to_string();
        assert!(err.contains("selector desconocido"), "{err}");
    }

    #[test]
    fn subtree_density_rejects_wrong_counts() {
        let trees = json!([{"id": "densos", "code": "p1_p", "roles": ["dense"],
                            "tensors": 2, "subs": 1}]);
        let h = subtree_header(trees, "p1_p");
        let err = validate_header(&h, 64).unwrap_err().to_string();
        assert!(err.contains("declara 2 tensores"), "{err}");
    }

    #[test]
    fn subtree_density_cross_checks_manifest() {
        let h = subtree_header(coherent_subtree(), "p1_p");
        let mut h2 = h.clone();
        h2.architecture = Some(Architecture {
            density_by_role: BTreeMap::from([("embedding".into(), "p2_p".into())]),
            ..Default::default()
        });
        let err = validate_header(&h2, 64).unwrap_err().to_string();
        assert!(
            err.contains("el manifiesto declara embedding=p2_p"),
            "{err}"
        );

        // Un rol sin tensores en el modelo puede declararse sin subárbol.
        let mut h3 = subtree_header(json!([]), "p1_p");
        h3.architecture = Some(Architecture {
            density_by_role: BTreeMap::from([("shared".into(), "p2_p".into())]),
            ..Default::default()
        });
        validate_header(&h3, 64).unwrap();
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
