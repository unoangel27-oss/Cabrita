use std::io::Cursor;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::container::{read_container, read_container_versions, Container};
use crate::error::{Error, Result};
use crate::format::{
    validate_header, validate_subtree_index, Header, ALIGN, MAGIC, SUBS_MAGIC, SUBS_VERSION,
    SUBS_VERSION_MIN, VERSION,
};
use crate::loadprof::PhaseTimer;

#[derive(Debug, Clone)]
pub struct UkjFile {
    pub container: Container,
    pub header: Header,
}

impl UkjFile {
    pub fn open(path: &Path, verify_payload: bool, verify_trailer: bool) -> Result<Self> {
        let container = read_container(path, MAGIC, VERSION, verify_payload, verify_trailer)?;
        let parse_timer = PhaseTimer::parse();
        let header: Header = serde_json::from_slice(&container.header_bytes)
            .map_err(|e| Error::new(format!("{}: cabecera JSON inválida: {e}", path.display())))?;
        drop(parse_timer);
        let _validate_timer = PhaseTimer::validate();
        validate_header(&header, container.payload_len)?;
        if !header.densities.subtrees.is_empty() {
            // El tamaño del índice se mide sobre la cabecera tal como se
            // escribió; solo hace falta el parseo crudo si hay subárboles.
            let raw: serde_json::Value =
                serde_json::from_slice(&container.header_bytes).map_err(|e| {
                    Error::new(format!("{}: cabecera JSON inválida: {e}", path.display()))
                })?;
            validate_subtree_index(&header, &raw)?;
        }
        Ok(Self { container, header })
    }

    pub fn path(&self) -> &Path {
        &self.container.path
    }

    pub fn payload_len(&self) -> u64 {
        self.container.payload_len
    }

    /// Reconstruye un tensor a partir de sus partes en orden de offset.
    /// Valida que los fragmentos sean contiguos (sin huecos ni solapes) y devuelve
    /// los bytes concatenados.
    pub fn reconstruct(&self, tensor_name: &str) -> Result<Vec<u8>> {
        let (offset, total) = self.reconstruct_continued(tensor_name)?;
        let mut out = vec![0u8; total as usize];
        let mut f = self.container.open_file()?;
        self.container
            .copy_range_with(&mut f, offset, total, &mut Cursor::new(&mut out[..]))?;
        Ok(out)
    }

    /// Reconstruye un tensor continued desde sus fragmentos mmap,
    /// validando que los offsets sean contiguos (sin huecos ni solapes).
    /// Devuelve (offset_inicial, nbytes_totales) o un error si hay inconsistencia.
    pub fn reconstruct_continued(&self, tensor_name: &str) -> Result<(u64, u64)> {
        let tensor = self
            .header
            .tensors
            .iter()
            .find(|t| t.name == tensor_name)
            .ok_or_else(|| Error::new(format!("tensor '{}' no encontrado", tensor_name)))?;
        let Some(base) = &tensor.continued_from else {
            return Err(Error::new(format!(
                "tensor '{}' no es un tensor continued",
                tensor_name
            )));
        };
        // Collect fragment offsets/nbytes from header tensors with this continued_from
        let fragments: Vec<_> = self
            .header
            .tensors
            .iter()
            .filter(|t| t.continued_from.as_deref() == Some(base))
            .map(|t| (t.offset, t.nbytes))
            .collect();
        if fragments.is_empty() {
            return Err(Error::new(format!(
                "grupo continued '{}' sin fragmentos asociados",
                base
            )));
        }
        // Sort by offset and validate contiguity
        let mut frags: Vec<(u64, u64)> = fragments;
        frags.sort_by_key(|(o, _)| *o);
        let mut expected = frags[0].0;
        let mut total = 0u64;
        let mut contiguo = true;
        for (offset, nbytes) in &frags {
            if *offset != expected {
                contiguo = false;
                break;
            }
            expected += *nbytes;
            total += *nbytes;
        }
        if !contiguo {
            return Err(Error::new(format!(
                "grupo continued '{}' no contiguo: hay huecos o solapes en los offsets",
                base
            )));
        }
        Ok((frags[0].0, total))
    }

    pub fn model_id(&self) -> &str {
        &self.header.model.id
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsSource {
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub size: u64,
    pub header_sha256: String,
    pub payload_sha256: String,
    pub payload_len: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsEntry {
    pub tensor: String,
    pub index: u32,
    pub offset: u64,
    pub nbytes: u64,
    pub sha256: String,
    /// Rol arquitectónico (`expert`, `attention`, `norm`, …). v2.
    #[serde(default)]
    pub role: String,
    /// Afinidad de routing (`experts`, `router`, `shared`, `attention`, …). v2.
    #[serde(default)]
    pub affinity: String,
    /// Código de densidad `p_p` del tensor. v2.
    #[serde(default)]
    pub density: Option<String>,
    /// Posición en el orden de ejecución/precarga. v2.
    #[serde(default)]
    pub load_order: u32,
    /// Rango de filas dentro del tensor. v2.
    #[serde(default)]
    pub row_start: u64,
    #[serde(default)]
    pub row_count: u64,
}

/// Resumen del mapa de ejecución v2.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsExecution {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub payload: String,
    #[serde(default)]
    pub order: String,
    #[serde(default)]
    pub entries: usize,
    #[serde(default)]
    pub roles: std::collections::BTreeMap<String, u64>,
    #[serde(default)]
    pub affinities: std::collections::BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsHeader {
    pub format: String,
    pub version: u32,
    #[serde(default)]
    pub created_at: Option<String>,
    pub model_id: String,
    pub source: SubsSource,
    #[serde(default)]
    pub execution: Option<SubsExecution>,
    /// Copia de la cabecera UKJ original en JSON crudo: permite ejecutar solo
    /// con el .subs sin pagar su parseo dos veces (se parsea una vez a `Header`).
    #[serde(default)]
    pub ukj_header: Option<Box<serde_json::value::RawValue>>,
    pub entries: Vec<SubsEntry>,
}

#[derive(Debug, Clone)]
pub struct SubsFile {
    pub container: Container,
    pub header: SubsHeader,
    /// Cabecera UKJ embebida ya parseada una sola vez al abrir el `.subs`.
    embedded_header: Option<Header>,
}

impl SubsFile {
    pub fn open(path: &Path, verify_payload: bool, verify_trailer: bool) -> Result<Self> {
        let container = read_container_versions(
            path,
            SUBS_MAGIC,
            SUBS_VERSION,
            SUBS_VERSION_MIN,
            verify_payload,
            verify_trailer,
        )?;
        let parse_timer = PhaseTimer::parse();
        let header: SubsHeader = serde_json::from_slice(&container.header_bytes)
            .map_err(|e| Error::new(format!("{}: cabecera .subs inválida: {e}", path.display())))?;
        drop(parse_timer);
        let validate_timer = PhaseTimer::validate();
        if header.format != "SUBS" {
            return Err(Error::new(format!(
                "{}: la cabecera no declara format=SUBS",
                path.display()
            )));
        }
        if header.version > SUBS_VERSION || header.version < SUBS_VERSION_MIN {
            return Err(Error::new(format!(
                "{}: versión .subs {} no soportada",
                path.display(),
                header.version
            )));
        }
        if header.model_id.is_empty() {
            return Err(Error::new(format!(
                "{}: .subs sin model_id",
                path.display()
            )));
        }

        let v2 = header.version >= 2;
        let mut orders: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut roles: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
        let mut affinities: std::collections::BTreeMap<String, u64> =
            std::collections::BTreeMap::new();
        let mut cursor = 0u64;
        for e in &header.entries {
            let off_valida = if v2 {
                e.offset == cursor
            } else {
                e.offset % ALIGN == 0 && e.offset >= cursor
            };
            if e.nbytes == 0 || !off_valida {
                return Err(Error::new(format!(
                    "{}: entrada .subs inválida para {} sub {}",
                    path.display(),
                    e.tensor,
                    e.index
                )));
            }
            if e.sha256.len() != 64 {
                return Err(Error::new(format!(
                    "{}: sha256 inválido en {} sub {}",
                    path.display(),
                    e.tensor,
                    e.index
                )));
            }
            if v2 {
                if !es_rol_valido(&e.role) {
                    return Err(Error::new(format!(
                        "{}: rol desconocido en {} sub {}: {:?}",
                        path.display(),
                        e.tensor,
                        e.index,
                        e.role
                    )));
                }
                // El rol no se declara a mano: sale del nombre del tensor. Un
                // mapa que lo cambie es tan inválido como uno con un rol
                // inventado, y Python ya lo rechazaba.
                let esperado = crate::format::density_role(&e.tensor);
                if e.role != esperado {
                    return Err(Error::new(format!(
                        "{}: rol incoherente en {} sub {}: {:?} (se espera {:?})",
                        path.display(),
                        e.tensor,
                        e.index,
                        e.role,
                        esperado
                    )));
                }
                // La afinidad se deriva del rol: el par debe casar. Sin esta
                // comprobación un mapa podía mover una copia de caja de routing
                // manteniendo los recuentos y pasaba como válido.
                let afinidad = crate::format::subs_affinity(&e.role);
                if e.affinity != afinidad {
                    return Err(Error::new(format!(
                        "{}: afinidad incoherente en {} sub {}: {:?} (el rol {:?} usa {:?})",
                        path.display(),
                        e.tensor,
                        e.index,
                        e.affinity,
                        e.role,
                        afinidad
                    )));
                }
                if !es_afinidad_valida(&e.affinity) {
                    return Err(Error::new(format!(
                        "{}: afinidad desconocida en {} sub {}: {:?}",
                        path.display(),
                        e.tensor,
                        e.index,
                        e.affinity
                    )));
                }
                if !orders.insert(e.load_order) {
                    return Err(Error::new(format!(
                        "{}: load_order duplicado en {} sub {}",
                        path.display(),
                        e.tensor,
                        e.index
                    )));
                }
                *roles.entry(e.role.clone()).or_default() += 1;
                *affinities.entry(e.affinity.clone()).or_default() += 1;
            }
            cursor = e
                .offset
                .checked_add(e.nbytes)
                .ok_or_else(|| Error::new("desbordamiento en .subs"))?;
            if cursor > container.payload_len {
                return Err(Error::new(format!(
                    "{}: entrada .subs fuera del payload",
                    path.display()
                )));
            }
        }
        let mut embedded_header: Option<Header> = None;
        if v2 {
            if orders.len() != header.entries.len()
                || orders.iter().any(|o| *o as usize >= header.entries.len())
            {
                return Err(Error::new(format!(
                    "{}: load_order no forma una permutación",
                    path.display()
                )));
            }
            let Some(exec) = &header.execution else {
                return Err(Error::new(format!(
                    "{}: .subs v2 sin mapa de ejecución",
                    path.display()
                )));
            };
            if exec.version != 1 || exec.entries != header.entries.len() {
                return Err(Error::new(format!(
                    "{}: mapa de ejecución incoherente (version {} · {} entradas)",
                    path.display(),
                    exec.version,
                    exec.entries
                )));
            }
            if exec.roles != roles || exec.affinities != affinities {
                return Err(Error::new(format!(
                    "{}: los recuentos del mapa de ejecución no coinciden",
                    path.display()
                )));
            }
            let Some(embedded_raw) = &header.ukj_header else {
                return Err(Error::new(format!(
                    "{}: .subs v2 sin cabecera UKJ embebida",
                    path.display()
                )));
            };
            // La cabecera embebida se parsea una sola vez a `Header`: no se
            // guarda como `Value` ni se vuelve a recorrer al ejecutar solo.
            drop(validate_timer);
            let embedded_timer = PhaseTimer::embedded();
            let embedded: Header = serde_json::from_str(embedded_raw.get()).map_err(|e| {
                Error::new(format!(
                    "{}: cabecera UKJ embebida inválida: {e}",
                    path.display()
                ))
            })?;
            drop(embedded_timer);
            let _validate_timer = PhaseTimer::validate();
            // Cada entrada debe existir en el índice embebido: el mapa no puede
            // inventar copias que el modelo no declara.
            let declarados: std::collections::HashSet<&str> =
                embedded.tensors.iter().map(|t| t.name.as_str()).collect();
            for e in &header.entries {
                if !declarados.contains(e.tensor.as_str()) {
                    return Err(Error::new(format!(
                        "{}: la entrada {} sub {} no está en el índice embebido",
                        path.display(),
                        e.tensor,
                        e.index
                    )));
                }
            }
            embedded_header = Some(embedded);
        }
        Ok(Self {
            container,
            header,
            embedded_header,
        })
    }

    pub fn path(&self) -> &Path {
        &self.container.path
    }

    /// Cabecera UKJ autocontenida con los offsets retargeteados al payload
    /// denso del `.subs` v2. Permite abrir el modelo sin el `.ukj`.
    pub fn standalone_header(&self) -> Result<Header> {
        if self.header.version < 2 {
            return Err(Error::new(
                "el .subs v1 no contiene mapa de ejecución; regenéralo con 'cabrita subs extract'",
            ));
        }
        let embedded = self
            .embedded_header
            .clone()
            .ok_or_else(|| Error::new("el .subs no embebe la cabecera UKJ"))?;
        retarget_standalone_header(&self.container, &self.header, embedded)
    }

    /// Como [`Self::standalone_header`] pero consume el `.subs` y evita clonar
    /// la cabecera embebida. Devuelve también las partes del `.subs` para que
    /// el motor lea el mapa de ejecución sin volver a abrir nada.
    pub fn into_standalone_header(self) -> Result<(Header, SubsHeader, Container)> {
        let SubsFile {
            container,
            header,
            embedded_header,
        } = self;
        if header.version < 2 {
            return Err(Error::new(
                "el .subs v1 no contiene mapa de ejecución; regenéralo con 'cabrita subs extract'",
            ));
        }
        let embedded =
            embedded_header.ok_or_else(|| Error::new("el .subs no embebe la cabecera UKJ"))?;
        let expanded = retarget_standalone_header(&container, &header, embedded)?;
        Ok((expanded, header, container))
    }
}

fn retarget_standalone_header(
    container: &Container,
    subs: &SubsHeader,
    mut header: Header,
) -> Result<Header> {
    let _embedded_timer = PhaseTimer::embedded();
    if header.model.id != subs.model_id {
        return Err(Error::new("la cabecera embebida pertenece a otro model_id"));
    }
    header.payload.length = container.payload_len;
    header.payload.sha256 = Some(container.payload_sha.clone());

    let mut by_tensor: std::collections::HashMap<&str, Vec<&SubsEntry>> =
        std::collections::HashMap::new();
    for e in &subs.entries {
        by_tensor.entry(e.tensor.as_str()).or_default().push(e);
    }
    for t in &mut header.tensors {
        let mut list = by_tensor
            .remove(t.name.as_str())
            .ok_or_else(|| Error::new(format!("tensor '{}' sin entradas .subs", t.name)))?;
        list.sort_by_key(|e| e.index);
        if list.len() != t.subs.len() || list.is_empty() {
            return Err(Error::new(format!(
                "tensor '{}': {} entradas .subs para {} subparámetros",
                t.name,
                list.len(),
                t.subs.len()
            )));
        }
        let base = list[0].offset;
        let mut total = 0u64;
        for (i, (s, e)) in t.subs.iter_mut().zip(list.iter()).enumerate() {
            if e.index as usize != i {
                return Err(Error::new(format!(
                    "tensor '{}': índices .subs no consecutivos",
                    t.name
                )));
            }
            s.byte_offset = e.offset - base;
            s.nbytes = e.nbytes;
            total += e.nbytes;
        }
        t.offset = base;
        t.nbytes = total;
    }
    Ok(header)
}

/// Roles arquitectónicos que el mapa `.subs` v2 acepta. Los comparte el
/// validador F5.5 (`schema.rs`) para no tener una segunda lista.
pub fn es_rol_valido(role: &str) -> bool {
    matches!(
        role,
        "expert" | "attention" | "router" | "shared" | "embedding" | "output" | "norm" | "other"
    )
}

/// Afinidades de routing que el mapa `.subs` v2 acepta.
pub fn es_afinidad_valida(affinity: &str) -> bool {
    matches!(
        affinity,
        "embedding" | "norm" | "attention" | "router" | "shared" | "dense" | "experts" | "output"
    )
}

/// Nombre de fichero para una parte de un modelo repartido.
pub fn part_file_name(base_stem: &str, parte: u32, partes: u32) -> String {
    format!("{base_stem}.part{parte}of{partes}.ukj")
}

/// Dado la ruta de una parte (o del fichero base), devuelve el stem base y los índices.
/// Retorna (base_stem, parte, partes).
pub fn parse_part_file_name(name: &str) -> Option<(String, u32, u32)> {
    let without_ext = name
        .strip_suffix(".ukj")
        .or_else(|| name.strip_suffix(".UKJ"))?;
    let idx = without_ext.rfind(".part")?;
    let suffix = &without_ext[idx + 5..]; // "KofN"
    let (k_str, n_str) = suffix.split_once("of")?;
    let k: u32 = k_str.parse().ok()?;
    let n: u32 = n_str.parse().ok()?;
    Some((without_ext[..idx].to_string(), k, n))
}

/// Dado la ruta de una parte, devuelve el stem base sin `.partKofN.ukj`.
pub fn part_base_name(name: &str) -> Option<String> {
    parse_part_file_name(name).map(|(base, _, _)| base)
}

/// Descubre todas las rutas de partes para un modelo shardeado.
pub fn discover_part_paths(path: &Path, partes: u32) -> Result<Vec<PathBuf>> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::new(format!("ruta inválida: {}", path.display())))?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let base_stem = if let Some((base, _, _)) = parse_part_file_name(name) {
        base
    } else {
        name.strip_suffix(".ukj")
            .or_else(|| name.strip_suffix(".UKJ"))
            .unwrap_or(name)
            .to_string()
    };
    let mut paths = Vec::with_capacity(partes as usize);
    for k in 1..=partes {
        let p = dir.join(part_file_name(&base_stem, k, partes));
        if !p.exists() {
            return Err(Error::new(format!(
                "falta la parte {k}/{partes}: {}",
                p.display()
            )));
        }
        paths.push(p);
    }
    Ok(paths)
}

pub fn default_subs_root() -> PathBuf {
    if let Some(root) = std::env::var_os("CABRITA_HOME") {
        return PathBuf::from(root).join("models");
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".cabrita").join("models")
}

pub fn subs_path_for(model_id: &str, root: Option<&Path>) -> Result<PathBuf> {
    if model_id.is_empty()
        || model_id.contains('/')
        || model_id.contains('\\')
        || model_id == "."
        || model_id == ".."
    {
        return Err(Error::new(format!(
            "model_id inválido para la ruta .subs: {model_id:?}"
        )));
    }
    let root = root
        .map(Path::to_path_buf)
        .unwrap_or_else(default_subs_root);
    Ok(root.join(model_id).join("subs.subs"))
}
