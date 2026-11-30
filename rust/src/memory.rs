//! Memoria persistente ligera (.mem) — F2.1 toji.
//!
//! Guarda estado de conversación en `~/.cabrita/` para que Cabrita recuerde
//! entre turnos. El formato es JSON inspeccionable; si no existe el archivo,
//! el modo tradicional sigue funcionando igual.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::checkpoint::atomic_write;
use crate::error::{Error, Result};
use crate::tokenizer::ChatMessage;
#[cfg(test)]
use crate::tokenizer::Role;

pub const MEMORY_VERSION: u32 = 1;
pub const DEFAULT_MEMORY_FILE: &str = "memory.mem";

/// Estado persistido en un archivo `.mem`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryState {
    pub version: u32,
    #[serde(default)]
    pub updated_at: String,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessage>,
    /// Notas ligeras escritas con `cabrita memory write --text`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

impl Default for MemoryState {
    fn default() -> Self {
        Self {
            version: MEMORY_VERSION,
            updated_at: now_rfc3339(),
            system: None,
            messages: Vec::new(),
            notes: Vec::new(),
        }
    }
}

impl MemoryState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn touch(&mut self) {
        self.updated_at = now_rfc3339();
    }

    /// Aplica memoria a una sesión de chat. No toca el caché KV si no hay nada
    /// que restaurar; la sesión reconstruye el prefijo en el siguiente turno.
    pub fn apply_to_chat(&self, system: &mut Option<String>, messages: &mut Vec<ChatMessage>) {
        if system.is_none() {
            *system = self.system.clone();
        }
        if !self.messages.is_empty() {
            *messages = self.messages.clone();
        }
    }

    /// Captura el estado actual de una conversación.
    pub fn from_chat(system: Option<&str>, messages: &[ChatMessage]) -> Self {
        Self {
            version: MEMORY_VERSION,
            updated_at: now_rfc3339(),
            system: system.map(str::to_string),
            messages: messages.to_vec(),
            notes: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
            && self.notes.is_empty()
            && self.system.as_deref().unwrap_or("").is_empty()
    }
}

/// Directorio base de Cabrita: `~/.cabrita/`.
pub fn cabrita_dir() -> Result<PathBuf> {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or_else(|| Error::new("HOME no está definido; no se puede ubicar ~/.cabrita/"))?;
    Ok(home.join(".cabrita"))
}

/// Ruta por defecto del `.mem`.
pub fn default_path() -> Result<PathBuf> {
    Ok(cabrita_dir()?.join(DEFAULT_MEMORY_FILE))
}

/// Resuelve una ruta de memoria: explícita o la ruta por defecto.
pub fn resolve_path(explicit: Option<&Path>) -> Result<PathBuf> {
    match explicit {
        Some(p) => Ok(p.to_path_buf()),
        None => default_path(),
    }
}

/// Carga memoria. Si el archivo no existe o está vacío, devuelve estado vacío.
pub fn load_optional(path: &Path) -> Result<MemoryState> {
    if !path.exists() {
        return Ok(MemoryState::new());
    }
    let bytes = std::fs::read(path)?;
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(MemoryState::new());
    }
    let mut state: MemoryState = serde_json::from_slice(&bytes)
        .map_err(|e| Error::new(format!("memoria .mem inválida en {}: {e}", path.display())))?;
    if state.version == 0 {
        state.version = MEMORY_VERSION;
    }
    Ok(state)
}

/// Carga memoria desde disco.
pub fn load(path: &Path) -> Result<MemoryState> {
    let bytes = fs::read(path)
        .map_err(|e| Error::new(format!("no se puede leer {}: {e}", path.display())))?;
    let mut state: MemoryState = serde_json::from_slice(&bytes)
        .map_err(|e| Error::new(format!("memoria .mem inválida en {}: {e}", path.display())))?;
    if state.version == 0 {
        state.version = MEMORY_VERSION;
    }
    Ok(state)
}

/// Guarda memoria de forma atómica.
pub fn save(path: &Path, state: &MemoryState) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| Error::new(format!("no se puede crear {}: {e}", parent.display())))?;
    }
    let mut buf = serde_json::to_vec_pretty(state)
        .map_err(|e| Error::new(format!("no se puede serializar memoria .mem: {e}")))?;
    buf.push(b'\n');
    atomic_write(path, &buf)
}

/// Escribe texto ligero en el `.mem` (comando `memory write --text`).
pub fn write_text(path: &Path, text: &str) -> Result<MemoryState> {
    let mut state = load_optional(path)?;
    let text = text.trim().to_string();
    if !text.is_empty() {
        state.notes.push(text);
    }
    state.touch();
    save(path, &state)?;
    Ok(state)
}

/// Guarda el estado actual de la conversación en el `.mem`.
pub fn save_chat(path: &Path, system: Option<&str>, messages: &[ChatMessage]) -> Result<()> {
    let mut state = load_optional(path)?;
    state.system = system.map(str::to_string);
    state.messages = messages.to_vec();
    state.version = MEMORY_VERSION;
    state.touch();
    save(path, &state)
}

/// Carga memoria y devuelve (system, messages) para restaurar una sesión.
/// Si no hay archivo, o está vacío, devuelve `None`.
pub fn load_chat(path: &Path) -> Result<Option<MemoryState>> {
    if !path.exists() {
        return Ok(None);
    }
    let state = load_optional(path)?;
    if state.is_empty() {
        return Ok(None);
    }
    Ok(Some(state))
}

/// Borra la memoria persistente (vuelve a estado vacío).
pub fn clear(path: &Path) -> Result<()> {
    save(path, &MemoryState::new())
}

/// Formato breve para inspección humana.
pub fn inspect(path: &Path) -> Result<String> {
    if !path.exists() {
        return Ok(format!("{}: (no existe)", path.display()));
    }
    let state = load_optional(path)?;
    let msgs = state.messages.len();
    let notes = state.notes.len();
    let sys = state
        .system
        .as_ref()
        .map(|s| {
            let preview: String = s.chars().take(60).collect();
            if s.chars().count() > 60 {
                format!("{preview}…")
            } else {
                preview
            }
        })
        .unwrap_or_else(|| "(sin system)".to_string());
    Ok(format!(
        "path: {}\nversion: {}\nupdated_at: {}\nsystem: {}\nmessages: {}\nnotes: {}",
        path.display(),
        state.version,
        if state.updated_at.is_empty() {
            "(sin fecha)"
        } else {
            &state.updated_at
        },
        sys,
        msgs,
        notes
    ))
}

fn now_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    // Formato UTC simple sin dependencia chrono.
    let days = secs / 86_400;
    let time_of_day = secs % 86_400;
    let hour = time_of_day / 3_600;
    let min = (time_of_day % 3_600) / 60;
    let sec = time_of_day % 60;
    let (year, month, day) = civil_from_days(days as i64);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Algoritmo civil_from_days (Howard Hinnant, dominio público).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as i64, d as i64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: Role::User,
                content: "hola".to_string(),
            },
            ChatMessage {
                role: Role::Assistant,
                content: "hola, ¿en qué te ayudo?".to_string(),
            },
        ]
    }

    #[test]
    fn memory_roundtrip_write_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memory.mem");
        let state = MemoryState {
            version: MEMORY_VERSION,
            updated_at: now_rfc3339(),
            system: Some("eres útil".to_string()),
            messages: sample_messages(),
            notes: vec!["nota".to_string()],
        };
        save(&path, &state).unwrap();
        let loaded = load(&path).unwrap();
        assert_eq!(loaded.version, MEMORY_VERSION);
        assert_eq!(loaded.system.as_deref(), Some("eres útil"));
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.messages[0].role, Role::User);
        assert_eq!(loaded.messages[0].content, "hola");
        assert_eq!(loaded.messages[1].role, Role::Assistant);
        assert_eq!(loaded.notes, vec!["nota"]);
    }

    #[test]
    fn memory_missing_file_is_optional() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nope.mem");
        let loaded = load_optional(&path).unwrap();
        assert_eq!(loaded.version, MEMORY_VERSION);
        assert!(loaded.messages.is_empty());
        assert!(loaded.system.is_none());
    }

    #[test]
    fn memory_write_text_appends_note() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memory.mem");
        write_text(&path, "primera").unwrap();
        write_text(&path, "segunda").unwrap();
        let loaded = load(&path).unwrap();
        assert_eq!(loaded.notes, vec!["primera", "segunda"]);
    }

    #[test]
    fn memory_save_chat_and_restart_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("memory.mem");

        // "Proceso" 1: escribe estado de conversación.
        let msgs = sample_messages();
        save_chat(&path, Some("system"), &msgs).unwrap();

        // "Reinicio": nuevo proceso lee el .mem.
        let loaded = load_optional(&path).unwrap();
        assert_eq!(loaded.system.as_deref(), Some("system"));
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.messages[0].content, "hola");
        assert_eq!(loaded.messages[1].content, "hola, ¿en qué te ayudo?");

        // Simula continuación: se añaden mensajes y se vuelve a guardar.
        let mut continued = loaded.messages.clone();
        continued.push(ChatMessage {
            role: Role::User,
            content: "¿sigo?".to_string(),
        });
        continued.push(ChatMessage {
            role: Role::Assistant,
            content: "sí, seguimos".to_string(),
        });
        save_chat(&path, loaded.system.as_deref(), &continued).unwrap();

        let again = load(&path).unwrap();
        assert_eq!(again.messages.len(), 4);
        assert_eq!(again.messages[3].content, "sí, seguimos");
    }

    #[test]
    fn inspect_reports_missing_and_existing() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.mem");
        let report = inspect(&missing).unwrap();
        assert!(report.contains("(no existe)"));

        let path = dir.path().join("memory.mem");
        save_chat(&path, Some("sys"), &sample_messages()).unwrap();
        let report = inspect(&path).unwrap();
        assert!(report.contains("messages: 2"));
        assert!(report.contains("version: 1"));
    }

    #[test]
    fn empty_file_is_treated_as_empty_state() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("empty.mem");
        std::fs::write(&path, b"").unwrap();
        let state = load_optional(&path).unwrap();
        assert!(state.is_empty());
        let report = inspect(&path).unwrap();
        assert!(report.contains("messages: 0"));
        let state = write_text(&path, "nota tras vacío").unwrap();
        assert_eq!(state.notes.len(), 1);
        let loaded = load(&path).unwrap();
        assert_eq!(loaded.notes, vec!["nota tras vacío".to_string()]);
    }

    #[test]
    fn now_rfc3339_looks_like_timestamp() {
        let ts = now_rfc3339();
        assert_eq!(ts.len(), 20);
        assert_eq!(&ts[4..5], "-");
        assert_eq!(&ts[10..11], "T");
        assert!(ts.ends_with('Z'));
    }
}
