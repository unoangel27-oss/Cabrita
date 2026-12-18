//! Banco de arquitecturas candidatas (F5.6 · ISS-42).
//!
//! Un banco toma **manifiesto + pesos**, construye el `.ukj` de cada
//! candidata y la evalúa sobre el mismo corpus y el mismo hardware. Este
//! módulo contiene la parte pura: construcción del contenedor, estadística de
//! las corridas y la tabla comparativa. La medición (tok/s, RSS, Cached) y la
//! calidad (puerta F5.5) las orquesta la CLI reutilizando `cabrita bench` y
//! `gate`, sin reinventar métricas.
//!
//! ## Construcción
//!
//! Los pesos llegan en un `.ukj` fuente ya convertido (el conversor no cambia
//! en esta fase). Construir una candidata es copiar ese payload sin tocar un
//! byte e inyectar el manifiesto como `architecture`, recalculando los
//! checksums del contenedor: el resultado es un `.ukj` normal que `verify`,
//! `inspect`, `chat` y la puerta abren igual que cualquier otro.
//!
//! ## Comparabilidad
//!
//! Todas las candidatas de un banco comparten corpus, hardware y flags: la
//! tabla solo es válida dentro de una misma corrida del banco.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::container::Container;
use crate::error::{Error, Result};
use crate::reader::UkjFile;

/// Una candidata del banco: nombre + manifiesto + pesos.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// Nombre corto, único en el banco; nombra el `.ukj` construido.
    pub name: String,
    /// Fichero JSON del manifiesto de arquitectura.
    pub manifest_path: PathBuf,
    /// `.ukj` fuente del que salen los pesos.
    pub weights: PathBuf,
    /// Manifiesto ya parseado; se llena con [`load_manifest`].
    pub manifest: Value,
}

/// `.ukj` construido para una candidata.
#[derive(Debug, Clone, Serialize)]
pub struct Build {
    pub path: PathBuf,
    /// Tamaño total del fichero construido.
    pub bytes: u64,
    /// Bytes del payload (idénticos a la fuente: no se requantiza nada).
    pub payload_bytes: u64,
    /// SHA-256 de la cabecera nueva (hex).
    pub header_sha256: String,
}

/// Parsea una candidata en la forma `nombre=manifiesto.json,pesos.ukj`.
///
/// El nombre no puede contener `=` ni `,` ni separadores de ruta: nombra el
/// `.ukj` construido.
pub fn parse_candidate(spec: &str) -> Result<Candidate> {
    let (name, rest) = spec.split_once('=').ok_or_else(|| {
        Error::new(format!(
            "candidata inválida {spec:?}: se espera nombre=manifiesto.json,pesos.ukj"
        ))
    })?;
    let name = name.trim();
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name == "."
        || name == ".."
        || name.contains(',')
    {
        return Err(Error::new(format!(
            "nombre de candidata inválido {name:?}: sin rutas ni separadores"
        )));
    }
    let (manifest, weights) = rest.split_once(',').ok_or_else(|| {
        Error::new(format!(
            "candidata inválida {spec:?}: falta ,pesos.ukj después del manifiesto"
        ))
    })?;
    if manifest.trim().is_empty() || weights.trim().is_empty() {
        return Err(Error::new(format!(
            "candidata inválida {spec:?}: manifiesto y pesos no pueden estar vacíos"
        )));
    }
    Ok(Candidate {
        name: name.to_string(),
        manifest_path: PathBuf::from(manifest.trim()),
        weights: PathBuf::from(weights.trim()),
        manifest: Value::Null,
    })
}

/// Lee y parsea el manifiesto de la candidata en `candidate.manifest`.
///
/// Acepta el objeto suelto o la envoltura `{"architecture": {...}}`. Un
/// fichero con `null` significa "candidata sin manifiesto" (el validador
/// avisa con `UKJ-SCHEMA-001`); cualquier otra raíz no objeto se rechaza.
pub fn load_manifest(candidate: &mut Candidate) -> Result<()> {
    let path = &candidate.manifest_path;
    let raw = std::fs::read_to_string(path).map_err(|e| {
        Error::new(format!(
            "no se puede leer el manifiesto {}: {e}",
            path.display()
        ))
    })?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| {
        Error::new(format!(
            "manifiesto {} no es JSON válido: {e}",
            path.display()
        ))
    })?;
    if v.is_null() {
        candidate.manifest = Value::Null;
        return Ok(());
    }
    if !v.is_object() {
        return Err(Error::new(format!(
            "manifiesto {}: la raíz debe ser un objeto (o null si la candidata no lleva manifiesto)",
            path.display()
        )));
    }
    candidate.manifest = if v.get("architecture").is_some_and(|a| a.is_object()) {
        v["architecture"].clone()
    } else {
        v
    };
    Ok(())
}

/// Construye el `.ukj` de la candidata: copia los pesos del `.ukj` fuente e
/// inyecta `architecture` con el manifiesto, recalculando cabecera y trailer.
///
/// El payload se copia en streaming (sin cargarlo en RAM) y sus bytes no
/// cambian: los pesos son los de la fuente, verificados al abrirla.
pub fn build(candidate: &Candidate, out_dir: &Path) -> Result<Build> {
    if !candidate.weights.is_file() {
        return Err(Error::new(format!(
            "pesos de la candidata {}: no existe {}",
            candidate.name,
            candidate.weights.display()
        )));
    }
    // Con verificación completa: si los pesos están corruptos, la candidata no
    // se construye encima de basura.
    let src: UkjFile = UkjFile::open(&candidate.weights, true, true)?;
    let container: &Container = &src.container;

    let mut header: Value = serde_json::from_slice(&container.header_bytes)
        .map_err(|e| Error::new(format!("cabecera de {}: {e}", candidate.weights.display())))?;
    if !header.is_object() {
        return Err(Error::new(format!(
            "cabecera de {} no es un objeto",
            candidate.weights.display()
        )));
    }
    let obj = header.as_object_mut().expect("cabecera objeto");
    if candidate.manifest.is_null() {
        obj.remove("architecture");
    } else {
        obj.insert("architecture".into(), candidate.manifest.clone());
    }
    // El payload no cambia: se reafirma su longitud y su hash declarados.
    let payload_obj = obj
        .entry("payload")
        .or_insert_with(|| serde_json::json!({}));
    if !payload_obj.is_object() {
        return Err(Error::new(
            "el campo payload de la cabecera debe ser un objeto",
        ));
    }
    let payload_obj = payload_obj.as_object_mut().expect("payload objeto");
    payload_obj.insert("length".into(), serde_json::json!(container.payload_len));
    payload_obj.insert("sha256".into(), serde_json::json!(container.payload_sha));

    let header_bytes = serde_json::to_vec(&header)
        .map_err(|e| Error::new(format!("la cabecera no es serializable: {e}")))?;
    let header_sha = Sha256::digest(&header_bytes);
    let payload_sha = hex_to_bytes(&container.payload_sha).ok_or_else(|| {
        Error::new(format!(
            "sha256 de payload inválido en la cabecera: {:?}",
            container.payload_sha
        ))
    })?;
    if payload_sha.len() != 32 {
        return Err(Error::new("el sha256 del payload debe tener 32 bytes"));
    }

    let mut preamble = [0u8; 88];
    preamble[0..4].copy_from_slice(crate::format::MAGIC);
    preamble[4..8].copy_from_slice(&crate::format::VERSION.to_le_bytes());
    preamble[8..16].copy_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    preamble[16..48].copy_from_slice(&header_sha);
    preamble[48..56].copy_from_slice(&container.payload_len.to_le_bytes());
    preamble[56..88].copy_from_slice(&payload_sha);

    std::fs::create_dir_all(out_dir).map_err(|e| {
        Error::new(format!(
            "no se puede crear el directorio de salida {}: {e}",
            out_dir.display()
        ))
    })?;
    let dest = out_dir.join(format!("{}.ukj", candidate.name));
    if dest.exists() {
        std::fs::remove_file(&dest)
            .map_err(|e| Error::new(format!("no se puede reescribir {}: {e}", dest.display())))?;
    }

    let mut src_file = File::open(&candidate.weights).map_err(|e| {
        Error::new(format!(
            "no se puede abrir {}: {e}",
            candidate.weights.display()
        ))
    })?;
    src_file.seek(SeekFrom::Start(container.payload_offset))?;
    let mut out = std::io::BufWriter::new(
        File::create(&dest)
            .map_err(|e| Error::new(format!("no se puede crear {}: {e}", dest.display())))?,
    );

    let mut hasher = Sha256::new();
    for chunk in [&preamble[..], &header_bytes[..]] {
        out.write_all(chunk)?;
        hasher.update(chunk);
    }

    // Streaming: el payload de un gpt-oss son 11,6 GB, no caben en RAM.
    let mut buf = vec![0u8; 1 << 20];
    let mut left = container.payload_len;
    while left > 0 {
        let want = std::cmp::min(left, buf.len() as u64) as usize;
        let n = src_file.read(&mut buf[..want])?;
        if n == 0 {
            return Err(Error::new(format!(
                "{}: el payload termina antes de sus {} bytes declarados",
                candidate.weights.display(),
                container.payload_len
            )));
        }
        out.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        left -= n as u64;
    }
    let trailer: [u8; 32] = hasher.finalize().into();
    out.write_all(&trailer)?;
    out.flush()?;
    drop(out);

    let bytes = std::fs::metadata(&dest).map(|m| m.len()).unwrap_or(0);
    Ok(Build {
        path: dest,
        bytes,
        payload_bytes: container.payload_len,
        header_sha256: format!("{header_sha:x}"),
    })
}

/// Convierte un SHA-256 en hex a bytes; `None` si el hex no es válido.
fn hex_to_bytes(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok())
        .collect()
}

/// Mínimo, mediana y máximo de una serie (la mediana de una serie par es la
/// media de los dos centrales, como en F5.4).
pub fn stats(values: &[f64]) -> Option<(f64, f64, f64)> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    };
    Some((median, sorted[0], sorted[n - 1]))
}

/// Fila de la tabla comparativa: una candidata con todo lo medido.
#[derive(Debug, Clone, Serialize, Default)]
pub struct Row {
    pub name: String,
    /// Ruta del `.ukj` construido, si se construyó.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ukj: Option<String>,
    /// `true` si el `.ukj` se construyó y el esquema lo validó.
    pub schema_ok: bool,
    /// Códigos `UKJ-SCHEMA-*` del rechazo (vacío si el esquema pasa).
    pub schema_codes: Vec<String>,
    /// tok/s del decode: `[mediana, mínimo, máximo]` de las corridas.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tok_s: Option<[f64; 3]>,
    /// RSS pico (MB decimales) reportado por la última corrida de `bench`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rss_mb: Option<f64>,
    /// Página de caché del fichero (bytes) medida por `bench`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cached_bytes: Option<u64>,
    /// Bytes activos por token (aritmética F5.1 sobre el manifiesto).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes_per_token: Option<u64>,
    /// Perplejidad de la puerta F5.5.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub perplexity: Option<f64>,
    /// Acuerdo top-1 con el maestro.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top1: Option<f64>,
    /// Aciertos de la suite de tareas.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qa: Option<f64>,
    /// Veredicto de la puerta F5.5 (`true` = aceptado). `Some(false)` también
    /// cubre el rechazo temprano por esquema; `None` si la puerta no llegó a
    /// emitirlo (error de E-S o candidata sin evaluar).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accepted: Option<bool>,
    /// Por qué no hay número (error de build, esquema, techo o E/S).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// `true` si todas las filas llegaron a la puerta y la aceptaron.
pub fn todas_aceptadas(rows: &[Row]) -> bool {
    !rows.is_empty() && rows.iter().all(|r| r.accepted == Some(true))
}

/// `true` si alguna fila no cabe en el techo de RAM (exit 3, como F5.4).
pub fn alguna_sin_techo(rows: &[Row]) -> bool {
    rows.iter().any(|r| {
        r.note
            .as_deref()
            .is_some_and(|n| n.contains("techo de RAM"))
    })
}

/// Código de salida del banco con precedencia 2 → 3 → 1 → 0.
///
/// `error_uso` cubre parseo, construcción y cualquier subcomando que no
/// devuelva el contrato 0/1 (gate/schema) o 0/3 (bench). En `--build-only`
/// solo cuenta si todas las filas tienen esquema válido.
pub fn codigo_salida(rows: &[Row], error_uso: bool, build_only: bool) -> u8 {
    if error_uso {
        return 2;
    }
    if build_only {
        return if !rows.is_empty() && rows.iter().all(|r| r.schema_ok) {
            0
        } else {
            1
        };
    }
    if alguna_sin_techo(rows) {
        3
    } else if todas_aceptadas(rows) {
        0
    } else {
        1
    }
}

/// Tabla comparativa en texto, con las columnas del criterio de cierre.
///
/// Los números ausentes pintan `—`: una candidata que no llegó a medirse no
/// debe parecer un cero.
pub fn table(rows: &[Row]) -> String {
    let headers = [
        "candidata".to_string(),
        "esquema".to_string(),
        "tok/s (mediana [min-max])".to_string(),
        "RSS pico MB".to_string(),
        "Cached MB".to_string(),
        "bytes/token".to_string(),
        "ppl".to_string(),
        "top1".to_string(),
        "qa".to_string(),
        "veredicto".to_string(),
    ];
    let mut body: Vec<[String; 10]> = Vec::new();
    for r in rows {
        let esquema = if r.schema_ok {
            "válido".to_string()
        } else if r.schema_codes.is_empty() {
            "—".to_string()
        } else {
            r.schema_codes.join(",")
        };
        let tok = match r.tok_s {
            Some([m, lo, hi]) => format!("{m:.2} [{lo:.2}-{hi:.2}]"),
            None => "—".to_string(),
        };
        let veredicto = match (&r.note, r.accepted) {
            // El motivo manda: explica por qué la fila está incompleta.
            (Some(n), _) => n.clone(),
            (None, Some(true)) => "ACEPTADO".to_string(),
            (None, Some(false)) => "RECHAZADO".to_string(),
            (None, None) => "no medido".to_string(),
        };
        body.push([
            r.name.clone(),
            esquema,
            tok,
            r.rss_mb
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "—".into()),
            r.cached_bytes
                .map(|b| format!("{:.1}", b as f64 / 1e6))
                .unwrap_or_else(|| "—".into()),
            r.bytes_per_token
                .map(|b| b.to_string())
                .unwrap_or_else(|| "—".into()),
            r.perplexity
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "—".into()),
            r.top1
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "—".into()),
            r.qa.map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "—".into()),
            veredicto,
        ]);
    }

    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for row in &body {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }
    fn line(cells: &[String], widths: &[usize]) -> String {
        cells
            .iter()
            .enumerate()
            .map(|(i, cell)| {
                let pad = widths[i].saturating_sub(cell.chars().count());
                // Primera y última columna pegadas a la izquierda.
                if i == 0 || i + 1 == cells.len() {
                    format!("{cell}{}", " ".repeat(pad))
                } else {
                    format!("{}{cell}", " ".repeat(pad))
                }
            })
            .collect::<Vec<_>>()
            .join("  ")
    }
    let mut out = line(&headers, &widths);
    out.push('\n');
    let sep: Vec<String> = widths.iter().map(|w| "-".repeat(*w)).collect();
    out.push_str(&line(&sep, &widths));
    for row in &body {
        out.push('\n');
        out.push_str(&line(row, &widths));
    }
    out.push('\n');
    out
}

/// Entorno del banco: lo que hace comparable la tabla.
#[derive(Debug, Clone, Serialize)]
pub struct Environment {
    pub cpu: String,
    pub ram_total_mb: u64,
    /// `true` si cada corrida de `bench` purgó la page cache del `.ukj`.
    pub drop_page_cache: bool,
    /// Corridas por candidata (la tabla usa la mediana).
    pub runs: usize,
    pub ctx: usize,
    pub tokens: usize,
}

/// Modelo de CPU y RAM total de `/proc` (Linux).
///
/// Si no se puede leer devuelve cadenas vacías: la tabla se emite igual y el
/// JSON deja constancia de que el entorno no se pudo determinar.
pub fn environment() -> (String, u64) {
    let mut cpu = String::new();
    if let Ok(raw) = std::fs::read_to_string("/proc/cpuinfo") {
        if let Some(line) = raw.lines().find(|l| l.starts_with("model name")) {
            cpu = line.split(':').nth(1).unwrap_or("").trim().to_string();
        }
    }
    let mut ram = 0u64;
    if let Ok(raw) = std::fs::read_to_string("/proc/meminfo") {
        if let Some(line) = raw.lines().find(|l| l.starts_with("MemTotal:")) {
            ram = line
                .split_whitespace()
                .nth(1)
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kb| kb / 1024)
                .unwrap_or(0);
        }
    }
    (cpu, ram)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parsea_candidata_completa() {
        let c = parse_candidate("alpha=docs/cand/alpha.json,out/weights.ukj").unwrap();
        assert_eq!(c.name, "alpha");
        assert_eq!(c.manifest_path, PathBuf::from("docs/cand/alpha.json"));
        assert_eq!(c.weights, PathBuf::from("out/weights.ukj"));
        assert_eq!(c.manifest, Value::Null);
    }

    #[test]
    fn candidata_mal_formada_se_rechaza() {
        for spec in [
            "alpha",
            "=a.json,b.ukj",
            "a/b=a.json,b.ukj",
            "a\\b=a.json,b.ukj",
            "a=a.json",
            "a=,b.ukj",
            "a=a.json,",
        ] {
            assert!(parse_candidate(spec).is_err(), "debió rechazar {spec:?}");
        }
    }

    #[test]
    fn manifiesto_envuelto_y_raiz_no_objeto() {
        let dir = tempfile::tempdir().unwrap();
        let mut write = |name: &str, body: &str| {
            let p = dir.path().join(name);
            std::fs::write(&p, body).unwrap();
            parse_candidate(&format!("x={},w", p.display())).unwrap()
        };

        let mut wrapped = write("wrapped.json", r#"{"architecture":{"version":1}}"#);
        load_manifest(&mut wrapped).unwrap();
        assert_eq!(wrapped.manifest["version"], 1);

        let mut plain = write("plain.json", r#"{"version":1}"#);
        load_manifest(&mut plain).unwrap();
        assert_eq!(plain.manifest["version"], 1);

        let mut nulo = write("null.json", "null");
        load_manifest(&mut nulo).unwrap();
        assert!(nulo.manifest.is_null());

        let mut list = write("list.json", "[1,2]");
        assert!(load_manifest(&mut list).is_err());

        let mut broken = write("broken.json", "{no json");
        assert!(load_manifest(&mut broken).is_err());
    }

    #[test]
    fn mediana_rango_y_serie_vacia() {
        assert_eq!(stats(&[]), None);
        assert_eq!(stats(&[5.0]), Some((5.0, 5.0, 5.0)));
        assert_eq!(stats(&[3.0, 1.0, 2.0]), Some((2.0, 1.0, 3.0)));
        // Serie par: media de los dos centrales.
        assert_eq!(stats(&[4.0, 1.0, 3.0, 2.0]), Some((2.5, 1.0, 4.0)));
    }

    #[test]
    fn tabla_con_columnas_del_criterio() {
        let ok = Row {
            name: "alpha".into(),
            schema_ok: true,
            tok_s: Some([5.95, 5.90, 6.01]),
            rss_mb: Some(1377.3),
            cached_bytes: Some(3_940_200_000),
            bytes_per_token: Some(2_296_974_780),
            perplexity: Some(10.0423),
            top1: Some(1.0),
            qa: Some(0.8),
            accepted: Some(true),
            ..Row::default()
        };
        let bad = Row {
            name: "beta".into(),
            schema_ok: false,
            schema_codes: vec!["UKJ-SCHEMA-203".into()],
            note: Some("rechazada por el esquema".into()),
            ..Row::default()
        };

        let t = table(&[ok.clone(), bad.clone()]);
        for h in [
            "candidata",
            "esquema",
            "tok/s (mediana [min-max])",
            "RSS pico MB",
            "Cached MB",
            "bytes/token",
            "ppl",
            "top1",
            "qa",
            "veredicto",
        ] {
            assert!(t.contains(h), "falta la columna {h}:\n{t}");
        }
        assert!(t.contains("5.95 [5.90-6.01]"), "{t}");
        assert!(t.contains("ACEPTADO"), "{t}");
        assert!(t.contains("UKJ-SCHEMA-203"), "{t}");
        // Una candidata que no llegó a medir expone su motivo, no un cero.
        assert!(t.contains("rechazada por el esquema"), "{t}");
        assert!(!t.contains("0.0000"), "{t}");

        // La puerta corrió y rechazó: la fila dice RECHAZADO.
        let gate = Row {
            name: "gamma".into(),
            schema_ok: true,
            perplexity: Some(10.0423),
            accepted: Some(false),
            ..Row::default()
        };
        let t = table(&[ok, bad, gate]);
        assert!(t.contains("RECHAZADO"), "{t}");
    }

    #[test]
    fn veredicto_del_banco() {
        let ok = Row {
            name: "a".into(),
            accepted: Some(true),
            ..Row::default()
        };
        let mal = Row {
            name: "b".into(),
            accepted: Some(false),
            ..Row::default()
        };
        let esq = Row {
            name: "c".into(),
            schema_ok: false,
            note: Some("rechazada por el esquema".into()),
            ..Row::default()
        };
        assert!(todas_aceptadas(&[ok.clone()]));
        assert!(!todas_aceptadas(&[ok.clone(), mal]));
        assert!(!todas_aceptadas(&[ok, esq]));
        assert!(!todas_aceptadas(&[]));

        let techo = Row {
            name: "d".into(),
            note: Some("no cabe en el techo de RAM (1 MB)".into()),
            ..Row::default()
        };
        assert!(!alguna_sin_techo(&[Row::default()]));
        assert!(alguna_sin_techo(&[techo]));
    }

    #[test]
    fn codigo_de_salida_con_precedencia() {
        let ok = Row {
            name: "a".into(),
            schema_ok: true,
            accepted: Some(true),
            ..Row::default()
        };
        let mal = Row {
            name: "b".into(),
            accepted: Some(false),
            ..Row::default()
        };
        let techo = Row {
            name: "c".into(),
            accepted: Some(true),
            note: Some("no cabe en el techo de RAM (1 MB)".into()),
            ..Row::default()
        };
        // 0: todas aceptadas; 1: rechazo de puerta o esquema.
        assert_eq!(codigo_salida(&[ok.clone()], false, false), 0);
        assert_eq!(codigo_salida(&[ok.clone(), mal.clone()], false, false), 1);
        // 3 gana a 1 y a 0: el techo manda aunque la calidad acepte.
        assert_eq!(codigo_salida(&[techo.clone()], false, false), 3);
        assert_eq!(codigo_salida(&[techo.clone(), mal], false, false), 3);
        // 2 gana a todo, también al techo y a un rechazo.
        assert_eq!(codigo_salida(&[ok.clone(), techo.clone()], true, false), 2);
        // --build-only: 0 solo si todas tienen esquema válido; 2 manda.
        assert_eq!(codigo_salida(&[ok], false, true), 0);
        let esq = Row {
            name: "d".into(),
            schema_ok: false,
            ..Row::default()
        };
        assert_eq!(codigo_salida(&[esq], false, true), 1);
        assert_eq!(codigo_salida(&[techo], true, true), 2);
    }
}
