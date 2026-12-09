use std::io::Cursor;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::container::{read_container, Container};
use crate::error::{Error, Result};
use crate::format::{
    validate_header, validate_subtree_index, Header, ALIGN, MAGIC, SUBS_MAGIC, SUBS_VERSION,
    VERSION,
};

#[derive(Debug, Clone)]
pub struct UkjFile {
    pub container: Container,
    pub header: Header,
}

impl UkjFile {
    pub fn open(path: &Path, verify_payload: bool, verify_trailer: bool) -> Result<Self> {
        let container = read_container(path, MAGIC, VERSION, verify_payload, verify_trailer)?;
        let header: Header = serde_json::from_slice(&container.header_bytes)
            .map_err(|e| Error::new(format!("{}: cabecera JSON inválida: {e}", path.display())))?;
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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsHeader {
    pub format: String,
    pub version: u32,
    #[serde(default)]
    pub created_at: Option<String>,
    pub model_id: String,
    pub source: SubsSource,
    pub entries: Vec<SubsEntry>,
}

#[derive(Debug, Clone)]
pub struct SubsFile {
    pub container: Container,
    pub header: SubsHeader,
}

impl SubsFile {
    pub fn open(path: &Path, verify_payload: bool, verify_trailer: bool) -> Result<Self> {
        let container = read_container(
            path,
            SUBS_MAGIC,
            SUBS_VERSION,
            verify_payload,
            verify_trailer,
        )?;
        let header: SubsHeader = serde_json::from_slice(&container.header_bytes)
            .map_err(|e| Error::new(format!("{}: cabecera .subs inválida: {e}", path.display())))?;
        if header.format != "SUBS" {
            return Err(Error::new(format!(
                "{}: la cabecera no declara format=SUBS",
                path.display()
            )));
        }
        if header.version != SUBS_VERSION {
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
        let mut cursor = 0u64;
        for e in &header.entries {
            if e.nbytes == 0 || e.offset % ALIGN != 0 || e.offset < cursor {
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
        Ok(Self { container, header })
    }

    pub fn path(&self) -> &Path {
        &self.container.path
    }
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
