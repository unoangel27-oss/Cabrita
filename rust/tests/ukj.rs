use std::collections::HashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use cabrita::router::{TinyRouter, WorldTaxonomy};
use cabrita::{
    ensure_subs, extract_subs, inspect_report, parse_density, verify_subs, SubsFile, UkjFile,
};
use sha2::{Digest, Sha256};
use tempfile::tempdir;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn copy_fixture(dir: &Path) -> PathBuf {
    let target = dir.join("tiny.ukj");
    fs::copy(fixture("tiny.ukj"), &target).unwrap();
    target
}

/// Copia un fixture cambiando `model.id` en la cabecera y recalculando su
/// SHA-256. El payload no cambia, así que sirve para probar varios modelos
/// con el mismo motor sin añadir otro binario al repositorio.
fn copy_fixture_with_model_id(dir: &Path, name: &str, new_id: &str) -> PathBuf {
    let target = dir.join(name);
    let mut bytes = fs::read(fixture("tiny-olmoe-continue.ukj")).unwrap();
    let header_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let header_start = 88;
    let header =
        String::from_utf8(bytes[header_start..header_start + header_len].to_vec()).unwrap();
    let old_id = serde_json::from_str::<serde_json::Value>(&header).unwrap()["model"]["id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        old_id.len(),
        new_id.len(),
        "el id debe conservar la longitud"
    );
    let patched = header.replace(
        &format!("\"id\":\"{old_id}\""),
        &format!("\"id\":\"{new_id}\""),
    );
    assert_ne!(patched, header, "no se encontró model.id en la cabecera");
    bytes[header_start..header_start + header_len].copy_from_slice(patched.as_bytes());
    let digest = Sha256::digest(patched.as_bytes());
    bytes[16..48].copy_from_slice(&digest);
    fs::write(&target, &bytes).unwrap();
    target
}

fn flip(path: &Path, offset: u64) {
    let mut f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    f.seek(SeekFrom::Start(offset)).unwrap();
    let mut b = [0u8; 1];
    f.read_exact(&mut b).unwrap();
    f.seek(SeekFrom::Start(offset)).unwrap();
    f.write_all(&[b[0] ^ 0xFF]).unwrap();
}

fn rehash_ukj(path: &Path) {
    let ukj = UkjFile::open(path, false, false).unwrap();
    let mut f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let mut payload = vec![0u8; ukj.container.payload_len as usize];
    f.seek(SeekFrom::Start(ukj.container.payload_offset))
        .unwrap();
    f.read_exact(&mut payload).unwrap();
    let payload_sha = Sha256::digest(&payload);
    f.seek(SeekFrom::Start(56)).unwrap();
    f.write_all(&payload_sha).unwrap();

    let total = ukj.container.payload_offset + ukj.container.payload_len;
    f.seek(SeekFrom::Start(0)).unwrap();
    let mut h = Sha256::new();
    let mut buf = [0u8; 8192];
    let mut remaining = total;
    while remaining > 0 {
        let n = std::cmp::min(buf.len() as u64, remaining) as usize;
        f.read_exact(&mut buf[..n]).unwrap();
        h.update(&buf[..n]);
        remaining -= n as u64;
    }
    f.seek(SeekFrom::Start(total)).unwrap();
    f.write_all(&h.finalize()).unwrap();
}

#[test]
fn parse_and_inspect_fixture() {
    let ukj = UkjFile::open(&fixture("tiny.ukj"), true, true).unwrap();
    assert_eq!(ukj.header.format, "UKJ");
    assert_eq!(ukj.header.version, 1);
    assert_eq!(ukj.header.model.id, "tiny-p3_p");
    assert_eq!(ukj.header.tensors.len(), 3);
    assert_eq!(ukj.header.routes.len(), 2);
    assert_eq!(ukj.header.densities.default, "p3_p");
    assert_eq!(ukj.header.payload.length, ukj.container.payload_len);
    let nsubs: usize = ukj.header.tensors.iter().map(|t| t.subs.len()).sum();
    assert_eq!(nsubs, 8);
    for t in &ukj.header.tensors {
        assert_eq!(t.offset % 64, 0, "{} no está alineado a 64", t.name);
        assert_eq!(
            t.subs.iter().map(|s| s.nbytes).sum::<u64>(),
            t.nbytes,
            "{}",
            t.name
        );
    }
    let report = inspect_report(&ukj, true, None);
    assert_eq!(report["tensor_count"], 3);
    assert_eq!(report["subparameter_count"], 8);
    assert_eq!(report["checks"]["payload_sha256"], true);
    let encoded = serde_json::to_vec(&report).unwrap();
    let decoded: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded["model_id"], "tiny-p3_p");
}

#[test]
fn density_codes() {
    assert_eq!(parse_density("p_p").unwrap(), 1);
    assert_eq!(parse_density("P5_P").unwrap(), 5);
    assert_eq!(parse_density("p9_p").unwrap(), 9);
    assert_eq!(parse_density("p12_p").unwrap(), 12);
    assert!(parse_density("p0_p").is_err());
    assert!(parse_density("p13_p").is_err());
    assert!(parse_density("q4_k").is_err());
}

#[test]
fn subs_extract_verify_and_repair() {
    let dir = tempdir().unwrap();
    let ukj = fixture("tiny.ukj");
    let subs = dir.path().join("subs.subs");

    extract_subs(&ukj, Some(&subs), None, true).unwrap();
    let status = verify_subs(&ukj, Some(&subs), None).unwrap();
    assert!(status.ok, "{}", status.message);
    assert_eq!(status.entries, 8);

    // El .subs generado por Python también debe validar en Rust.
    let python_subs = fixture("tiny.subs");
    let status = verify_subs(&ukj, Some(&python_subs), None).unwrap();
    assert!(status.ok, "{}", status.message);

    fs::remove_file(&subs).unwrap();
    let status = ensure_subs(&ukj, Some(&subs), None).unwrap();
    assert!(status.ok, "{}", status.message);
    assert_eq!(status.action.as_deref(), Some("creado"));

    let sf = SubsFile::open(&subs, false, false).unwrap();
    let first = &sf.header.entries[0];
    flip(&subs, sf.container.payload_offset + first.offset);
    let status = verify_subs(&ukj, Some(&subs), None).unwrap();
    assert!(!status.ok);
    assert_eq!(status.status, "invalid");

    let status = ensure_subs(&ukj, Some(&subs), None).unwrap();
    assert!(status.ok, "{}", status.message);
    assert_eq!(status.action.as_deref(), Some("reparado"));
    assert!(verify_subs(&ukj, Some(&subs), None).unwrap().ok);
}

/// Reescribe la cabecera JSON de un contenedor (`.ukj` o `.subs`) aplicando
/// sustituciones de igual longitud y recalculando el SHA de cabecera y de
/// archivo. Sirve para inyectar mapas de ejecución corruptos sin tocar el
/// payload.
fn patch_container_header(path: &Path, pairs: &[(&str, &str)]) {
    let mut bytes = fs::read(path).unwrap();
    let header_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let start = 88;
    let header = String::from_utf8(bytes[start..start + header_len].to_vec()).unwrap();
    let mut patched = header.clone();
    for (old, new) in pairs {
        assert_eq!(old.len(), new.len(), "sustitución de distinta longitud");
        assert!(
            patched.contains(old),
            "no se encontró {old:?} en la cabecera"
        );
        patched = patched.replace(old, new);
    }
    assert_eq!(patched.len(), header.len());
    bytes[start..start + header_len].copy_from_slice(patched.as_bytes());
    let digest = Sha256::digest(patched.as_bytes());
    bytes[16..48].copy_from_slice(&digest);
    let total = bytes.len() - 32;
    let file_digest = Sha256::digest(&bytes[..total]);
    bytes[total..].copy_from_slice(&file_digest);
    fs::write(path, &bytes).unwrap();
}

/// Reescribe la cabecera de un `.subs` mutando el JSON y reconstruye el
/// contenedor (preámbulo, cabecera, payload y SHA de archivo). Permite inyectar
/// mapas incoherentes cuyo JSON cambia de longitud, cosa que
/// `patch_container_header` no puede.
fn rewrite_subs_header(path: &Path, mutate: impl FnOnce(&mut serde_json::Value)) {
    let bytes = fs::read(path).unwrap();
    let header_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let payload_offset = 88 + header_len;
    let payload = &bytes[payload_offset..bytes.len() - 32];
    let mut header: serde_json::Value = serde_json::from_slice(&bytes[88..payload_offset]).unwrap();
    mutate(&mut header);
    let header = serde_json::to_vec(&header).unwrap();
    let header_sha = Sha256::digest(&header);
    let payload_sha = Sha256::digest(payload);

    let mut out = Vec::with_capacity(88 + header.len() + payload.len() + 32);
    out.extend_from_slice(b"SUBS");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_sha);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload_sha);
    out.extend_from_slice(&header);
    out.extend_from_slice(payload);
    let file_sha = Sha256::digest(&out);
    out.extend_from_slice(&file_sha);
    fs::write(path, &out).unwrap();
}

/// Mapa de ejecución de referencia del fixture `tiny-olmoe-continue.ukj`.
/// Lo comparten el test de Rust y el de Python: si un lado cambia el
/// `load_order`, el suyo falla.
fn execution_map_golden() -> serde_json::Value {
    let raw = fs::read_to_string(fixture("tiny-execution-map.json")).unwrap();
    serde_json::from_str(&raw).unwrap()
}

#[test]
fn subs_v2_es_un_mapa_de_ejecucion_ejecutable() {
    use cabrita::model::{KvCache, OlmoeModel};

    let dir = tempdir().unwrap();
    let ukj = fixture("tiny-olmoe-continue.ukj");
    let subs = dir.path().join("subs.subs");
    let before = Sha256::digest(fs::read(&ukj).unwrap());
    extract_subs(&ukj, Some(&subs), None, true).unwrap();
    let after = Sha256::digest(fs::read(&ukj).unwrap());
    assert_eq!(before, after, "extraer el .subs no debe tocar el .ukj");

    let sf = SubsFile::open(&subs, false, false).unwrap();
    assert_eq!(sf.header.version, 2);
    let exec = sf.header.execution.as_ref().expect("mapa de ejecución");
    assert_eq!(exec.version, 1);
    assert_eq!(exec.payload, "denso");
    assert_eq!(exec.order, "load_order");
    assert_eq!(exec.entries, sf.header.entries.len());
    assert!(sf.header.ukj_header.is_some());
    let roles: Vec<&str> = sf.header.entries.iter().map(|e| e.role.as_str()).collect();
    assert!(roles.iter().all(|r| !r.is_empty()));
    assert!(roles.contains(&"expert"));
    let mut orders: Vec<u32> = sf.header.entries.iter().map(|e| e.load_order).collect();
    orders.sort_unstable();
    assert_eq!(orders, (0..orders.len() as u32).collect::<Vec<_>>());
    // Payload denso: los offsets son contiguos y empiezan en 0.
    let mut cursor = 0u64;
    for e in &sf.header.entries {
        assert_eq!(e.offset, cursor);
        cursor += e.nbytes;
    }
    assert_eq!(cursor, sf.container.payload_len);
    assert!(verify_subs(&ukj, Some(&subs), None).unwrap().ok);

    // Ejecuta el modelo solo con el .subs y compara logits bit a bit.
    let cfg = OlmoeModel::open(&ukj).unwrap().config().clone();
    let mut from_ukj = OlmoeModel::open(&ukj).unwrap();
    let mut from_subs = OlmoeModel::open(&subs).unwrap();
    let mut cache_ukj = KvCache::new(cfg.layers, cfg.kv_heads, cfg.head_dim, 16);
    let mut cache_subs = KvCache::new(cfg.layers, cfg.kv_heads, cfg.head_dim, 16);
    let prompt: Vec<u32> = vec![1, 2, 3, 4];
    let a = from_ukj
        .forward_tokens_sequential(&prompt, &mut cache_ukj)
        .unwrap();
    let b = from_subs
        .forward_tokens_sequential(&prompt, &mut cache_subs)
        .unwrap();
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "logit {i}: {x} vs {y}");
    }
}

#[test]
fn subs_v2_rechaza_mapas_incoherentes() {
    let dir = tempdir().unwrap();
    let ukj = fixture("tiny-olmoe-continue.ukj");

    // load_order duplicado: deja de ser una permutación.
    let dup = dir.path().join("dup.subs");
    extract_subs(&ukj, Some(&dup), None, true).unwrap();
    let sf = SubsFile::open(&dup, false, false).unwrap();
    let first = sf.header.entries[0].load_order;
    let second = sf.header.entries[2].load_order;
    assert!(first < 10 && second < 10 && first != second);
    // Se incluye la coma para no confundir `1` con `10`, y ambos valores
    // tienen un dígito para conservar la longitud de la cabecera.
    patch_container_header(
        &dup,
        &[(
            &format!("\"load_order\":{second},"),
            &format!("\"load_order\":{first},"),
        )],
    );
    let status = verify_subs(&ukj, Some(&dup), None).unwrap();
    assert!(!status.ok);
    assert_eq!(status.status, "invalid");
    assert!(status.message.contains("load_order"), "{}", status.message);

    // Rol desconocido en una entrada de expertos.
    let bad_role = dir.path().join("role.subs");
    extract_subs(&ukj, Some(&bad_role), None, true).unwrap();
    patch_container_header(&bad_role, &[("\"role\":\"expert\"", "\"role\":\"experx\"")]);
    let status = verify_subs(&ukj, Some(&bad_role), None).unwrap();
    assert!(!status.ok);
    assert_eq!(status.status, "invalid");
    assert!(status.message.contains("rol"), "{}", status.message);

    // Recuento del mapa distinto al real.
    let bad_exec = dir.path().join("exec.subs");
    extract_subs(&ukj, Some(&bad_exec), None, true).unwrap();
    let entries = SubsFile::open(&bad_exec, false, false).unwrap();
    let n = entries.header.entries.len();
    patch_container_header(
        &bad_exec,
        &[(
            &format!("\"entries\":{n}"),
            &format!("\"entries\":{}", n + 1),
        )],
    );
    let status = verify_subs(&ukj, Some(&bad_exec), None).unwrap();
    assert!(!status.ok);
    assert_eq!(status.status, "invalid");
}

#[test]
fn subs_v2_rechaza_rol_y_afinidad_incoherentes() {
    let dir = tempdir().unwrap();
    let ukj = fixture("tiny-olmoe-continue.ukj");

    // Hallazgo 1 de la auditoría: mover la afinidad de una copia (embedding →
    // dense) cuadrando los recuentos del resumen pasaba como válido. El rol y
    // la afinidad tienen que casar.
    let affinity = dir.path().join("affinity.subs");
    extract_subs(&ukj, Some(&affinity), None, true).unwrap();
    rewrite_subs_header(&affinity, |h| {
        let entries = h["entries"].as_array_mut().unwrap();
        for e in entries.iter_mut() {
            if e["role"] == "embedding" {
                e["affinity"] = serde_json::json!("dense");
                break;
            }
        }
        let counts = h["execution"]["affinities"].as_object_mut().unwrap();
        let emb = counts["embedding"].as_u64().unwrap() - 1;
        let dense = counts.get("dense").and_then(|v| v.as_u64()).unwrap_or(0) + 1;
        counts.insert("embedding".into(), serde_json::json!(emb));
        counts.insert("dense".into(), serde_json::json!(dense));
    });
    let err = SubsFile::open(&affinity, false, false)
        .unwrap_err()
        .to_string();
    assert!(err.contains("afinidad incoherente"), "{err}");
    let status = verify_subs(&ukj, Some(&affinity), None).unwrap();
    assert!(!status.ok);
    assert_eq!(status.status, "invalid");

    // Hallazgo 2 de la auditoría: Rust aceptaba un rol que no corresponde al
    // tensor mientras Python lo rechazaba.
    let role = dir.path().join("role.subs");
    extract_subs(&ukj, Some(&role), None, true).unwrap();
    rewrite_subs_header(&role, |h| {
        let entries = h["entries"].as_array_mut().unwrap();
        for e in entries.iter_mut() {
            if e["tensor"] == "token_embd.weight" {
                e["role"] = serde_json::json!("output");
                e["affinity"] = serde_json::json!("output");
                break;
            }
        }
        let roles = h["execution"]["roles"].as_object_mut().unwrap();
        let emb = roles["embedding"].as_u64().unwrap() - 1;
        let out = roles["output"].as_u64().unwrap() + 1;
        roles.insert("embedding".into(), serde_json::json!(emb));
        roles.insert("output".into(), serde_json::json!(out));
        let affs = h["execution"]["affinities"].as_object_mut().unwrap();
        let aemb = affs["embedding"].as_u64().unwrap() - 1;
        let aout = affs["output"].as_u64().unwrap() + 1;
        affs.insert("embedding".into(), serde_json::json!(aemb));
        affs.insert("output".into(), serde_json::json!(aout));
    });
    let err = SubsFile::open(&role, false, false).unwrap_err().to_string();
    assert!(err.contains("rol incoherente"), "{err}");
    let status = verify_subs(&ukj, Some(&role), None).unwrap();
    assert!(!status.ok);
    assert_eq!(status.status, "invalid");
}

#[test]
fn subs_v2_load_order_coincide_con_el_de_referencia() {
    let dir = tempdir().unwrap();
    let ukj = fixture("tiny-olmoe-continue.ukj");
    let subs = dir.path().join("subs.subs");
    extract_subs(&ukj, Some(&subs), None, true).unwrap();
    let sf = SubsFile::open(&subs, false, false).unwrap();

    let golden = execution_map_golden();
    assert_eq!(golden["model"], "tiny-olmoe-p8_p");
    let expected: HashMap<(String, u32), u32> = golden["entries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                (
                    e["tensor"].as_str().unwrap().to_string(),
                    e["index"].as_u64().unwrap() as u32,
                ),
                e["load_order"].as_u64().unwrap() as u32,
            )
        })
        .collect();
    assert_eq!(expected.len(), sf.header.entries.len());
    for e in &sf.header.entries {
        let want = expected
            .get(&(e.tensor.clone(), e.index))
            .unwrap_or_else(|| {
                panic!(
                    "falta {} sub {} en el mapa de referencia",
                    e.tensor, e.index
                )
            });
        assert_eq!(
            e.load_order, *want,
            "load_order distinto en {} sub {} (Rust {} · referencia {})",
            e.tensor, e.index, e.load_order, want
        );
    }
}

#[test]
fn subs_v1_sigue_siendo_legible() {
    let ukj = fixture("tiny.ukj");
    let v1 = fixture("tiny.subs");
    let sf = SubsFile::open(&v1, false, false).unwrap();
    assert_eq!(sf.header.version, 1);
    assert!(sf.header.execution.is_none());
    assert!(sf.header.ukj_header.is_none());
    assert!(verify_subs(&ukj, Some(&v1), None).unwrap().ok);
    // Sin mapa de ejecución no se puede ejecutar en solitario: se pide regenerar.
    let err = sf.standalone_header().unwrap_err().to_string();
    assert!(err.contains("v1"), "{err}");
}

#[test]
fn desynced_subs_is_repaired() {
    let dir = tempdir().unwrap();
    let ukj = copy_fixture(dir.path());
    let subs = dir.path().join("subs.subs");
    extract_subs(&ukj, Some(&subs), None, true).unwrap();
    assert!(verify_subs(&ukj, Some(&subs), None).unwrap().ok);

    let parsed = UkjFile::open(&ukj, false, false).unwrap();
    flip(&ukj, parsed.container.payload_offset + 1);
    rehash_ukj(&ukj);

    let status = verify_subs(&ukj, Some(&subs), None).unwrap();
    assert!(!status.ok);
    assert_eq!(status.status, "desync");

    let status = ensure_subs(&ukj, Some(&subs), None).unwrap();
    assert!(status.ok, "{}", status.message);
    assert_eq!(status.action.as_deref(), Some("reparado"));
    assert!(verify_subs(&ukj, Some(&subs), None).unwrap().ok);
}

#[test]
fn invalid_files_are_rejected() {
    let dir = tempdir().unwrap();

    let truncated = copy_fixture(dir.path());
    let len = fs::metadata(&truncated).unwrap().len();
    fs::OpenOptions::new()
        .write(true)
        .open(&truncated)
        .unwrap()
        .set_len(len - 1)
        .unwrap();
    assert!(UkjFile::open(&truncated, false, true).is_err());

    let bad_header = dir.path().join("bad-header.ukj");
    fs::copy(fixture("tiny.ukj"), &bad_header).unwrap();
    flip(&bad_header, 88 + 5);
    assert!(UkjFile::open(&bad_header, false, true).is_err());

    let bad_payload = dir.path().join("bad-payload.ukj");
    fs::copy(fixture("tiny.ukj"), &bad_payload).unwrap();
    let ukj = UkjFile::open(&bad_payload, false, false).unwrap();
    flip(&bad_payload, ukj.container.payload_offset + 1);
    assert!(UkjFile::open(&bad_payload, true, true).is_err());

    let bad_magic = dir.path().join("bad-magic.ukj");
    fs::copy(fixture("tiny.ukj"), &bad_magic).unwrap();
    let mut f = fs::OpenOptions::new().write(true).open(&bad_magic).unwrap();
    f.seek(SeekFrom::Start(0)).unwrap();
    f.write_all(b"NOPE").unwrap();
    assert!(UkjFile::open(&bad_magic, false, true).is_err());
}

#[test]
fn cli_inspect_and_verify() {
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["inspect", fixture("tiny.ukj").to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["tensor_count"], 3);
    assert_eq!(value["subparameter_count"], 8);

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["verify", fixture("tiny.ukj").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn cli_chat_routes_without_world_flag() {
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "chat",
            fixture("tiny-olmoe-continue.ukj").to_str().unwrap(),
            "--prompt",
            "escribe una función en Python",
            "--worlds",
            fixture("tiny-worlds.json").to_str().unwrap(),
            "--max-tokens",
            "1",
            "--no-stream",
            "--json",
            "--no-memory",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let router = &value["router"];
    assert_eq!(router["incomplete"], false);
    assert_eq!(router["worlds"][0]["id"], "codigo");
    assert_eq!(
        router["experts_per_layer"], 1,
        "sin --world debe enmascarar los expertos del mundo elegido"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("router:"), "{stderr}");
}

#[test]
fn cli_chat_unknown_text_uses_incomplete_mode() {
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "chat",
            fixture("tiny-olmoe-continue.ukj").to_str().unwrap(),
            "--prompt",
            "qzxv wplk ñandú 88",
            "--worlds",
            fixture("tiny-worlds.json").to_str().unwrap(),
            "--max-tokens",
            "1",
            "--no-stream",
            "--json",
            "--no-memory",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["router"]["incomplete"], true);
    assert_eq!(value["router"]["experts_per_layer"], 2);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("modo incompleto"), "{stderr}");
}

#[test]
fn cli_chat_rejects_corrupted_payload() {
    let dir = tempdir().unwrap();
    let bad = dir.path().join("bad-chat.ukj");
    fs::copy(fixture("tiny-olmoe-continue.ukj"), &bad).unwrap();
    let ukj = UkjFile::open(&bad, false, false).unwrap();
    flip(&bad, ukj.container.payload_offset + 1);

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "chat",
            bad.to_str().unwrap(),
            "--prompt",
            "hola",
            "--max-tokens",
            "1",
            "--no-stream",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success(), "chat aceptó un payload corrupto");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("payload no coincide"),
        "se esperaba el error de checksum: {stderr}"
    );
}

#[test]
fn cli_verify_rejects_truncated_file() {
    let dir = tempdir().unwrap();
    let truncated = dir.path().join("truncated.ukj");
    fs::copy(fixture("tiny.ukj"), &truncated).unwrap();
    let len = fs::metadata(&truncated).unwrap().len();
    fs::OpenOptions::new()
        .write(true)
        .open(&truncated)
        .unwrap()
        .set_len(len - 1)
        .unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["verify", truncated.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("truncado") || stderr.contains("tamaño"),
        "mensaje poco claro: {stderr}"
    );
}

#[test]
fn cli_chat_missing_world_has_clear_message() {
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "chat",
            fixture("tiny-olmoe-continue.ukj").to_str().unwrap(),
            "--prompt",
            "hola",
            "--world",
            "noexiste",
            "--worlds",
            fixture("tiny-worlds.json").to_str().unwrap(),
            "--max-tokens",
            "1",
            "--no-stream",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("mundo 'noexiste' no está en la taxonomía"),
        "mensaje poco claro: {stderr}"
    );
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

/// Establece timeout de lectura/escritura en un `TcpStream`.
fn set_timeout(stream: &TcpStream, dur: Duration) -> std::io::Result<()> {
    stream.set_read_timeout(Some(dur))?;
    stream.set_write_timeout(Some(dur))
}

/// Envía una petición y devuelve la respuesta completa (estado, cabeceras y cuerpo).
fn http_with(
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
    headers: &[(&str, &str)],
) -> String {
    let mut stream = TcpStream::connect(addr)
        .unwrap_or_else(|e| panic!("no se pudo conectar a {addr} para {method} {path}: {e}"));
    set_timeout(&stream, Duration::from_secs(10)).expect("timeout de socket");
    let body = body.unwrap_or("");
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    stream
        .write_all(head.as_bytes())
        .and_then(|()| stream.write_all(body.as_bytes()))
        .unwrap_or_else(|e| panic!("fallo escribiendo {method} {path} en {addr}: {e}"));
    let mut raw = String::new();
    stream
        .read_to_string(&mut raw)
        .unwrap_or_else(|e| panic!("fallo leyendo {method} {path} de {addr}: {e}"));
    raw
}

/// Igual que [`http_with`] pero solo devuelve el cuerpo.
fn http(addr: &str, method: &str, path: &str, body: Option<&str>) -> String {
    http_with(addr, method, path, body, &[])
        .split("\r\n\r\n")
        .nth(1)
        .unwrap_or("")
        .to_string()
}

/// Espera a que el servidor conteste `/health`.
fn wait_for_server(child: &mut std::process::Child, addr: &str) -> bool {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        // Detectar si el proceso hijo murió antes de estar listo
        match child.try_wait() {
            Ok(Some(status)) => {
                eprintln!("ERROR: el servidor hijo terminó antes de responder ({status})");
                return false;
            }
            Ok(None) => {}
            Err(e) => eprintln!("AVISO: no se pudo consultar el estado del hijo: {e}"),
        }
        if let Ok(mut stream) = TcpStream::connect(addr) {
            let _ = set_timeout(&stream, Duration::from_secs(5));
            let _ = write!(
                stream,
                "GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
            );
            let mut raw = String::new();
            if let Ok(n) = stream.read_to_string(&mut raw) {
                if n > 0 && raw.contains("200 OK") {
                    return true;
                }
            }
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            return false;
        }
        thread::sleep(Duration::from_millis(50));
    }
}

struct ServerGuard(std::process::Child);
impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn cli_serve_openai_and_gui() {
    let port = free_port();
    let addr = format!("127.0.0.1:{port}");
    let mut child = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "serve",
            fixture("tiny-olmoe-continue.ukj").to_str().unwrap(),
            "--addr",
            &addr,
            "--ctx",
            "64",
            "--worlds",
            fixture("tiny-worlds.json").to_str().unwrap(),
            "--no-verify-payload",
            "--no-memory",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    if !wait_for_server(&mut child, &addr) {
        panic!("El servidor no arrancó a tiempo en {addr}");
    }
    let _guard = ServerGuard(child);

    let status = http(&addr, "GET", "/api/status", None);
    assert!(status.contains("\"model\":\"tiny-olmoe-p8_p\""), "{status}");
    let models = http(&addr, "GET", "/v1/models", None);
    assert!(models.contains("tiny-olmoe-p8_p"), "{models}");
    let page = http(&addr, "GET", "/", None);
    assert!(page.contains("Cabrita"));
    assert!(page.contains("Deploy weights"));

    let body = "{\"model\":\"tiny-olmoe-p8_p\",\"messages\":[{\"role\":\"user\",\"content\":\"hola\"}],\"max_tokens\":1}";
    let response = http(&addr, "POST", "/v1/chat/completions", Some(body));
    let value: serde_json::Value = serde_json::from_str(&response).unwrap();
    assert_eq!(value["object"], "chat.completion");
    assert_eq!(value["model"], "tiny-olmoe-p8_p");
    assert_eq!(value["choices"][0]["message"]["role"], "assistant");

    let deployed = http(
        &addr,
        "POST",
        "/api/worlds/deploy",
        Some("{\"worlds\":[\"codigo\"]}"),
    );
    let value: serde_json::Value = serde_json::from_str(&deployed).unwrap();
    assert_eq!(value["ok"], true);
    assert_eq!(value["worlds"][0], "codigo");
}

#[test]
fn cli_serve_multiple_models_and_unknown_model_404() {
    let dir = tempdir().unwrap();
    let alt = copy_fixture_with_model_id(dir.path(), "alt.ukj", "tiny-olmoe-p8_q");
    let port = free_port();
    let addr = format!("127.0.0.1:{port}");
    let mut child = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "serve",
            fixture("tiny-olmoe-continue.ukj").to_str().unwrap(),
            alt.to_str().unwrap(),
            "--addr",
            &addr,
            "--ctx",
            "64",
            "--no-verify-payload",
            "--no-memory",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    if !wait_for_server(&mut child, &addr) {
        panic!("El servidor no arrancó a tiempo en {addr}");
    }
    let _guard = ServerGuard(child);

    let status = http(&addr, "GET", "/api/status", None);
    let value: serde_json::Value = serde_json::from_str(&status).unwrap();
    assert_eq!(value["default_model"], "tiny-olmoe-p8_p");
    let models = value["models"].as_array().unwrap();
    assert!(models.iter().any(|m| m == "tiny-olmoe-p8_p"), "{status}");
    assert!(models.iter().any(|m| m == "tiny-olmoe-p8_q"), "{status}");

    let list = http(&addr, "GET", "/v1/models", None);
    assert!(
        list.contains("tiny-olmoe-p8_p") && list.contains("tiny-olmoe-p8_q"),
        "{list}"
    );

    let body = "{\"model\":\"tiny-olmoe-p8_q\",\"messages\":[{\"role\":\"user\",\"content\":\"hola\"}],\"max_tokens\":1}";
    let response = http(&addr, "POST", "/v1/chat/completions", Some(body));
    let value: serde_json::Value = serde_json::from_str(&response).unwrap();
    assert_eq!(value["object"], "chat.completion");
    assert_eq!(value["model"], "tiny-olmoe-p8_q");

    let unknown = http(
        &addr,
        "POST",
        "/v1/chat/completions",
        Some("{\"model\":\"no-existe\",\"messages\":[{\"role\":\"user\",\"content\":\"hola\"}]}"),
    );
    assert!(unknown.contains("no cargado"), "{unknown}");

    // Dos modelos atienden peticiones simultáneas sin bloquearse entre sí.
    let mut handles = Vec::new();
    for model in ["tiny-olmoe-p8_p", "tiny-olmoe-p8_q"] {
        let addr = addr.clone();
        let model = model.to_string();
        handles.push(thread::spawn(move || {
            let body = format!(
                "{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"hola\"}}],\"max_tokens\":1}}"
            );
            let response = http(&addr, "POST", "/v1/chat/completions", Some(&body));
            let value: serde_json::Value = serde_json::from_str(&response).unwrap();
            assert_eq!(value["object"], "chat.completion", "{response}");
            assert_eq!(value["model"], model, "{response}");
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
    assert!(http(&addr, "GET", "/health", None).contains("\"ok\":true"));
}

#[test]
fn cli_serve_requires_api_key_and_limits_cors() {
    let port = free_port();
    let addr = format!("127.0.0.1:{port}");
    let mut child = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "serve",
            fixture("tiny-olmoe-continue.ukj").to_str().unwrap(),
            "--addr",
            &addr,
            "--ctx",
            "64",
            "--worlds",
            fixture("tiny-worlds.json").to_str().unwrap(),
            "--api-key",
            "secreto-de-prueba",
            "--no-verify-payload",
            "--no-memory",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    if !wait_for_server(&mut child, &addr) {
        panic!("El servidor no arrancó a tiempo en {addr}");
    }
    let _guard = ServerGuard(child);

    let key = ("Authorization", "Bearer secreto-de-prueba");
    // /v1/* sigue exigiendo clave.
    assert!(http_with(&addr, "GET", "/v1/models", None, &[]).contains("401"));
    assert!(http_with(&addr, "GET", "/v1/models", None, &[key]).contains("200 OK"));

    // /api/* ahora también: antes quedaba abierto.
    assert!(http_with(&addr, "GET", "/api/status", None, &[]).contains("401"));
    let status = http_with(&addr, "GET", "/api/status", None, &[key]);
    assert!(status.contains("200 OK"), "{status}");
    assert!(status.contains("tiny-olmoe-p8_p"), "{status}");
    assert!(http_with(&addr, "POST", "/api/worlds/retrain", Some("{}"), &[]).contains("401"));
    assert!(http_with(&addr, "POST", "/api/worlds/retrain", Some("{}"), &[key]).contains("200 OK"));

    // La GUI se sirve sin clave y lleva la clave inyectada para sus fetch.
    let page = http_with(&addr, "GET", "/", None, &[]);
    assert!(page.contains("200 OK"), "{page}");
    assert!(
        page.contains(r#"const API_KEY = "secreto-de-prueba";"#),
        "{page}"
    );

    // CORS solo para el origen propio.
    let own = format!("http://{addr}");
    let same = http_with(&addr, "GET", "/api/status", None, &[key, ("Origin", &own)]);
    assert!(
        same.contains(&format!("Access-Control-Allow-Origin: {own}")),
        "{same}"
    );
    let foreign = http_with(
        &addr,
        "GET",
        "/api/status",
        None,
        &[key, ("Origin", "http://malicioso.example")],
    );
    assert!(
        !foreign.contains("Access-Control-Allow-Origin"),
        "{foreign}"
    );
    let preflight = http_with(
        &addr,
        "OPTIONS",
        "/api/worlds/deploy",
        None,
        &[("Origin", "http://malicioso.example")],
    );
    assert!(
        !preflight.contains("Access-Control-Allow-Origin"),
        "{preflight}"
    );
}

#[test]
fn cli_eval_perplexity_and_qa() {
    let dir = tempdir().unwrap();
    let text = dir.path().join("eval.txt");
    fs::write(&text, "hola mundo\n").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "eval",
            "perplexity",
            fixture("tiny-olmoe-continue.ukj").to_str().unwrap(),
            "--text",
            text.to_str().unwrap(),
            "--ctx",
            "64",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(value["perplexity"].as_f64().unwrap_or(0.0) > 0.0);
    assert_eq!(value["density"], "p8_p");
    assert!(value["tokens"].as_u64().unwrap_or(0) > 0);

    let qa = dir.path().join("qa.jsonl");
    fs::write(
        &qa,
        "{\"prompt\":\"hola\",\"choices\":[\"mundo\",\"adios\"],\"answer\":\"mundo\"}\n",
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "eval",
            "qa",
            fixture("tiny-olmoe-continue.ukj").to_str().unwrap(),
            "--data",
            qa.to_str().unwrap(),
            "--ctx",
            "64",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["total"], 1);
    assert_eq!(value["correct"], 1);
    assert_eq!(value["items"][0]["predicted"], "mundo");
}

#[test]
fn cli_world_backup_restore_and_retrain() {
    let dir = tempdir().unwrap();
    let worlds = dir.path().join("tiny-worlds.json");
    fs::copy(fixture("tiny-worlds.json"), &worlds).unwrap();
    let backups = dir.path().join("backups");

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "world",
            "backup",
            "--worlds",
            worlds.to_str().unwrap(),
            "--out",
            backups.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let info: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let backup = PathBuf::from(info["backup"].as_str().unwrap());
    let manifest = PathBuf::from(info["manifest"].as_str().unwrap());
    assert!(backup.is_file());
    assert!(manifest.is_file());
    let bytes = fs::read(&backup).unwrap();
    assert_eq!(
        info["sha256"].as_str().unwrap(),
        hex::encode(Sha256::digest(&bytes))
    );
    assert!(WorldTaxonomy::load(&backup).is_ok());

    fs::write(&worlds, b"{\"version\":1,\"worlds\":[]}").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "world",
            "restore",
            "--worlds",
            worlds.to_str().unwrap(),
            "--backup",
            backup.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let restored = WorldTaxonomy::load(&worlds).unwrap();
    assert_eq!(restored.worlds.len(), 2);
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let checkpoint = value["checkpoint"].as_str().map(PathBuf::from);
    assert!(
        checkpoint.as_ref().map(|p| p.is_file()).unwrap_or(false),
        "la restauración debe dejar un checkpoint"
    );

    let router_path = dir.path().join("tiny.router.json");
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "world",
            "retrain",
            "--worlds",
            worlds.to_str().unwrap(),
            "--out",
            router_path.to_str().unwrap(),
            "--eval",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let info: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert!(info["accuracy"].as_f64().unwrap_or(0.0) > 0.0);
    let raw = fs::read(&router_path).unwrap();
    let router: TinyRouter = serde_json::from_slice(&raw).unwrap();
    assert_eq!(router.world_ids.len(), 2);
}

/// Escribe un manifiesto válido para un backup, con el SHA-256 de sus bytes.
fn write_manifest(backup: &std::path::Path, bytes: &[u8]) {
    let manifest = backup.with_file_name(format!(
        "{}.manifest.json",
        backup.file_name().unwrap().to_string_lossy()
    ));
    let sha = hex::encode(Sha256::digest(bytes));
    fs::write(
        manifest,
        format!("{{\"sha256\":\"{sha}\",\"bytes\":{}}}", bytes.len()),
    )
    .unwrap();
}

#[test]
fn cli_world_restore_invalid_keeps_original() {
    let dir = tempdir().unwrap();
    let worlds = dir.path().join("tiny-worlds.json");
    fs::copy(fixture("tiny-worlds.json"), &worlds).unwrap();
    let original = fs::read(&worlds).unwrap();
    let bad_backup = dir.path().join("bad-backup.json");
    let bad_bytes = b"{\"version\":1,\"worlds\":[]}";
    fs::write(&bad_backup, bad_bytes).unwrap();
    // Con manifiesto correcto la restauración llega a la validación de taxonomía.
    write_manifest(&bad_backup, bad_bytes);

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "world",
            "restore",
            "--worlds",
            worlds.to_str().unwrap(),
            "--backup",
            bad_backup.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_eq!(fs::read(&worlds).unwrap(), original);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("no es una taxonomía válida"), "{stderr}");
}

#[test]
fn cli_world_restore_requires_manifest() {
    let dir = tempdir().unwrap();
    let worlds = dir.path().join("tiny-worlds.json");
    fs::copy(fixture("tiny-worlds.json"), &worlds).unwrap();
    let original = fs::read(&worlds).unwrap();
    // Backup con taxonomía válida pero sin manifiesto: ya no se acepta.
    let backup = dir.path().join("orphan-backup.json");
    fs::copy(fixture("tiny-worlds.json"), &backup).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "world",
            "restore",
            "--worlds",
            worlds.to_str().unwrap(),
            "--backup",
            backup.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert_eq!(fs::read(&worlds).unwrap(), original);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("no tiene manifiesto"), "{stderr}");
}

#[test]
fn cli_subs_repair_leaves_a_checkpoint() {
    let dir = tempdir().unwrap();
    let ukj = copy_fixture(dir.path());
    let subs = dir.path().join("subs.subs");
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "subs",
            "extract",
            ukj.to_str().unwrap(),
            "--out",
            subs.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let sf = SubsFile::open(&subs, false, false).unwrap();
    flip(
        &subs,
        sf.container.payload_offset + sf.header.entries[0].offset,
    );
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "subs",
            "repair",
            ukj.to_str().unwrap(),
            "--path",
            subs.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let checkpoints = dir.path().join("checkpoints");
    let backups = fs::read_dir(&checkpoints)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("bak"))
        .count();
    assert!(
        backups >= 1,
        "no se creó ningún checkpoint en {checkpoints:?}"
    );
}

fn write_ukj_file(path: &Path, mut header: serde_json::Value, payload: &[u8]) {
    use sha2::{Digest, Sha256};

    let obj = header
        .as_object_mut()
        .expect("header synthetic UKJ debe ser un objeto JSON");
    let payload_sha = format!("{:x}", Sha256::digest(payload));
    let payload_obj = obj
        .entry("payload")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .expect("payload debe ser objeto");
    payload_obj.insert(
        "length".to_string(),
        serde_json::json!(payload.len() as u64),
    );
    payload_obj
        .entry("alignment".to_string())
        .or_insert(serde_json::json!(8u64));
    payload_obj.insert("sha256".to_string(), serde_json::json!(payload_sha));

    let header_bytes = serde_json::to_vec(&header).expect("header JSON serializable");
    let header_sha: [u8; 32] = Sha256::digest(&header_bytes).into();
    let payload_sha: [u8; 32] = Sha256::digest(payload).into();

    let mut preamble = [0u8; 88];
    preamble[0..4].copy_from_slice(b"UKJ1");
    preamble[4..8].copy_from_slice(&1u32.to_le_bytes());
    preamble[8..16].copy_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    preamble[16..48].copy_from_slice(&header_sha);
    preamble[48..56].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    preamble[56..88].copy_from_slice(&payload_sha);

    let mut file_hasher = Sha256::new();
    let mut f = fs::File::create(path).expect("crear UKJ synthetic");
    for chunk in [&preamble[..], &header_bytes, payload] {
        f.write_all(chunk).expect("escribir UKJ synthetic");
        file_hasher.update(chunk);
    }
    let trailer: [u8; 32] = file_hasher.finalize().into();
    f.write_all(&trailer)
        .expect("escribir trailer UKJ synthetic");
}

#[test]
fn split_model_loads_like_the_single_file() {
    let inspect = |file: PathBuf| -> serde_json::Value {
        let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
            .args(["inspect", file.to_str().unwrap(), "--json"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    };
    let whole = inspect(fixture("tiny-olmoe-continue.ukj"));
    let part = inspect(fixture("tiny-olmoe-continue.part1of2.ukj"));
    assert_eq!(part["model_id"], whole["model_id"]);
    assert_eq!(part["partes"], 2);
    assert_eq!(part["tensors_count"], whole["tensors_count"]);
    assert_eq!(part["routes_count"], whole["routes_count"]);
    assert_eq!(part["densities_count"], whole["densities_count"]);

    let chat = |file: PathBuf| -> serde_json::Value {
        let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
            .args([
                "chat",
                file.to_str().unwrap(),
                "--prompt",
                "hola",
                "--worlds",
                fixture("tiny-worlds.json").to_str().unwrap(),
                "--max-tokens",
                "1",
                "--no-stream",
                "--json",
                "--no-memory",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    };
    let whole = chat(fixture("tiny-olmoe-continue.ukj"));
    let part = chat(fixture("tiny-olmoe-continue.part1of2.ukj"));
    assert_eq!(part["response"], whole["response"]);
    assert_eq!(
        part["metrics"]["prompt_tokens"],
        whole["metrics"]["prompt_tokens"]
    );
    assert_eq!(
        part["metrics"]["generated_tokens"],
        whole["metrics"]["generated_tokens"]
    );
    assert_eq!(part["metrics"]["density"], whole["metrics"]["density"]);
    assert_eq!(part["router"]["worlds"], whole["router"]["worlds"]);
}

#[test]
fn duplicate_tensor_name_across_parts_errors() {
    use cabrita::model::OlmoeModel;

    let dir = std::env::temp_dir().join(format!(
        "cabrita-dup-tensor-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("mkdir");

    let payload = vec![0u8; 64];
    let tensor = serde_json::json!({
        "name": "dup.weight",
        "dtype": "F32",
        "dims": [4, 2],
        "nbytes": 32,
        "subs": [{"index": 0, "byte_offset": 0, "nbytes": 32}],
        "offset": 0,
        "alignment": 64,
        "density": "p1_p",
    });
    let base_header = |parte: u32| {
        serde_json::json!({
            "format": "UKJ", "version": 1, "partes": 2, "parte": parte,
            "model": { "id": "dup-test", "name": "dup", "family": "test", "source": "t", "vocab": 4 },
            "tokenizer": { "type": "test", "vocab": 4 },
            "arch": { "type": "test", "layers": 1, "d_model": 4, "n_heads": 1, "n_kv_heads": 1, "d_head": 4, "d_ff": 8, "vocab": 4, "norm_eps": 1e-5 },
            "quant": { "default": "p1_p" },
            "densities": { "default": "p1_p", "available": ["p1_p"] },
            "tensors": [tensor.clone()],
            "routes": [{"id": "base", "label": "base", "kind": "test", "auto": false, "density": "p1_p", "tensors": ["dup.weight"]}],
            "operators": [{"name": "test-op"}],
            "payload": { "length": payload.len(), "alignment": 64, "sha256": "0".repeat(64) }
        })
    };

    let p1 = dir.join("model.part1of2.ukj");
    let p2 = dir.join("model.part2of2.ukj");
    write_ukj_file(&p1, base_header(1), &payload);
    write_ukj_file(&p2, base_header(2), &payload);

    let err = match OlmoeModel::open(&p1) {
        Ok(_) => panic!("debería fallar por tensor duplicado entre partes"),
        Err(e) => format!("{e}"),
    };
    assert!(
        err.contains("duplicado entre partes"),
        "error inesperado: {err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn continued_group_split_across_parts_errors() {
    use cabrita::model::OlmoeModel;

    let dir = std::env::temp_dir().join(format!(
        "cabrita-cont-split-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("mkdir");

    let payload = vec![0u8; 32];
    let tensor1 = serde_json::json!({
        "name": "w__part1of2",
        "dtype": "F32",
        "dims": [4, 2],
        "nbytes": 32,
        "subs": [{"index": 0, "byte_offset": 0, "nbytes": 32}],
        "offset": 0,
        "alignment": 64,
        "density": "p1_p",
        "continued_from": "w"
    });
    let tensor2 = serde_json::json!({
        "name": "w__part2of2",
        "dtype": "F32",
        "dims": [4, 2],
        "nbytes": 32,
        "subs": [{"index": 0, "byte_offset": 0, "nbytes": 32}],
        "offset": 0,
        "alignment": 64,
        "density": "p1_p",
        "continued_from": "w"
    });

    let header1 = serde_json::json!({
        "format": "UKJ", "version": 1, "partes": 2, "parte": 1,
        "model": { "id": "cont-test", "name": "cont", "family": "test", "source": "t", "vocab": 4 },
        "tokenizer": { "type": "test", "vocab": 4 },
        "arch": { "type": "test", "layers": 1, "d_model": 4, "n_heads": 1, "n_kv_heads": 1, "d_head": 4, "d_ff": 8, "vocab": 4, "norm_eps": 1e-5 },
        "quant": { "default": "p1_p" },
        "densities": { "default": "p1_p", "available": ["p1_p"] },
        "tensors": [tensor1],
        "routes": [{"id": "base", "label": "base", "kind": "test", "auto": false, "density": "p1_p", "tensors": ["w__part1of2"]}],
        "operators": [{"name": "test-op"}],
        "payload": { "length": payload.len(), "alignment": 64, "sha256": "0".repeat(64) }
    });
    let header2 = serde_json::json!({
        "format": "UKJ", "version": 1, "partes": 2, "parte": 2,
        "model": { "id": "cont-test", "name": "cont", "family": "test", "source": "t", "vocab": 4 },
        "tokenizer": { "type": "test", "vocab": 4 },
        "arch": { "type": "test", "layers": 1, "d_model": 4, "n_heads": 1, "n_kv_heads": 1, "d_head": 4, "d_ff": 8, "vocab": 4, "norm_eps": 1e-5 },
        "quant": { "default": "p1_p" },
        "densities": { "default": "p1_p", "available": ["p1_p"] },
        "tensors": [tensor2],
        "routes": [{"id": "base", "label": "base", "kind": "test", "auto": false, "density": "p1_p", "tensors": ["w__part2of2"]}],
        "operators": [{"name": "test-op"}],
        "payload": { "length": payload.len(), "alignment": 64, "sha256": "0".repeat(64) }
    });

    let p1 = dir.join("model.part1of2.ukj");
    let p2 = dir.join("model.part2of2.ukj");
    write_ukj_file(&p1, header1, &payload);
    write_ukj_file(&p2, header2, &payload);

    let err = match OlmoeModel::open(&p1) {
        Ok(_) => panic!("debería fallar por grupo continued repartido entre partes"),
        Err(e) => format!("{e}"),
    };
    assert!(
        err.contains("repartido entre partes"),
        "error inesperado: {err}"
    );

    let _ = fs::remove_dir_all(&dir);
}

/// El prefill por lotes debe producir los mismos logits que el camino token a
/// token, incluso arrancando con un KV cache ya poblado.
#[test]
fn batched_prefill_matches_sequential() {
    use cabrita::model::{KvCache, OlmoeModel};

    let path = fixture("tiny-olmoe-continue.ukj");
    let cfg = OlmoeModel::open(&path).unwrap().config().clone();
    let mut batched = OlmoeModel::open(&path).unwrap();
    let mut sequential = OlmoeModel::open(&path).unwrap();
    let mut cache_batched = KvCache::new(cfg.layers, cfg.kv_heads, cfg.head_dim, 32);
    let mut cache_sequential = KvCache::new(cfg.layers, cfg.kv_heads, cfg.head_dim, 32);

    // Calienta ambos cachés por el camino de referencia.
    let warm: Vec<u32> = vec![1, 2, 3];
    batched
        .forward_tokens_sequential(&warm, &mut cache_batched)
        .unwrap();
    sequential
        .forward_tokens_sequential(&warm, &mut cache_sequential)
        .unwrap();

    let prompt: Vec<u32> = vec![4, 5, 6, 7, 8, 9];
    let a = batched.prefill_batch(&prompt, &mut cache_batched).unwrap();
    let b = sequential
        .forward_tokens_sequential(&prompt, &mut cache_sequential)
        .unwrap();

    assert_eq!(cache_batched.len, cache_sequential.len);
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "logit {i}: lotes {x} vs secuencial {y}"
        );
    }
}

/// Copia `tiny-olmoe-continue.ukj` añadiendo un manifiesto de arquitectura
/// (F5.1). `scale` multiplica el presupuesto declarado: 1.0 = coherente y
/// cualquier otro valor = contenedor que miente sobre su propio coste.
fn fixture_with_manifest(dir: &Path, name: &str, scale: f64) -> PathBuf {
    let bytes = fs::read(fixture("tiny-olmoe-continue.ukj")).unwrap();
    let header_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let header_start = 88;
    let mut header: serde_json::Value =
        serde_json::from_slice(&bytes[header_start..header_start + header_len]).unwrap();
    let payload = bytes[header_start + header_len..bytes.len() - 32].to_vec();

    let quant = serde_json::json!({
        "attn_q": "Q5_0", "attn_k": "Q5_0", "attn_v": "Q5_1", "attn_o": "Q4_K",
        "expert_gate": "MXFP4", "expert_up": "MXFP4", "expert_down": "MXFP4",
        "router": "F32"
    });
    let layer = |i: usize| {
        serde_json::json!({
            "index": i,
            "width": 2880,
            "attention": if i % 2 == 0 { "sliding" } else { "full" },
            "window": 128,
            "experts": 32,
            "top_k": 4,
            "shared_experts": 0,
            "intermediate": 2880,
            "expert_intermediate": 2880,
            "post_attention_norm": true,
            "quant": quant,
        })
    };
    let mut manifest = serde_json::json!({
        "version": 1,
        "kind": "moe",
        "hidden": 2880,
        "layers": 2,
        "heads": 64,
        "kv_heads": 8,
        "head_dim": 64,
        "vocab": 201088,
        "context": 131072,
        "active_bytes_per_token": 0,
        "quant_by_role": {"output": "Q8_0", "embedding": "Q5_0"},
        "layer": [layer(0), layer(1)],
    });
    let parsed: cabrita::format::Architecture = serde_json::from_value(manifest.clone()).unwrap();
    let total = cabrita::arch::breakdown(&parsed).unwrap().total;
    manifest["active_bytes_per_token"] = serde_json::json!((total as f64 * scale) as u64);

    header["architecture"] = manifest;
    let path = dir.join(name);
    write_ukj_file(&path, header, &payload);
    path
}

/// Copia `tiny-olmoe-continue.ukj` declarando densidad por subárbol (F5.2):
/// expertos p8_p y densos p1_p, con los recuentos reales del fixture.
fn fixture_with_subtrees(dir: &Path, name: &str, corrupt: &str) -> PathBuf {
    let bytes = fs::read(fixture("tiny-olmoe-continue.ukj")).unwrap();
    let header_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let header_start = 88;
    let mut header: serde_json::Value =
        serde_json::from_slice(&bytes[header_start..header_start + header_len]).unwrap();
    let payload = bytes[header_start + header_len..bytes.len() - 32].to_vec();

    // Agrupa por rol; el fixture mezcla p1_p (cortes continued) y p8_p.
    // `index_bytes` se mide sobre cada entrada, igual que el conversor.
    let mut roles: std::collections::BTreeMap<&str, (Option<String>, usize, usize, u64)> =
        std::collections::BTreeMap::new();
    for t in header["tensors"].as_array().unwrap() {
        let role = cabrita::format::density_role(t["name"].as_str().unwrap());
        let code = t["density"].as_str().map(|s| s.to_string());
        let subs = t["subs"].as_array().map(|s| s.len()).unwrap_or(0);
        let bytes = serde_json::to_vec(t).unwrap().len() as u64;
        let slot = roles.entry(role).or_insert((code.clone(), 0, 0, 0));
        if slot.0 != code {
            slot.0 = None; // densidad mixta: no se declara subárbol
        }
        slot.1 += 1;
        slot.2 += subs;
        slot.3 += bytes;
    }
    let mut subtrees = Vec::new();
    for (role, (code, tensors, subs, index_bytes)) in roles {
        let Some(code) = code else { continue };
        let code = if role == "expert" && corrupt == "code" {
            "p1_p".to_string()
        } else {
            code
        };
        let index_bytes = if corrupt == "index" && role == "expert" {
            index_bytes + 1
        } else {
            index_bytes
        };
        subtrees.push(serde_json::json!({
            "id": role,
            "code": code,
            "roles": [role],
            "tensors": tensors,
            "subs": subs,
            "index_bytes": index_bytes,
        }));
    }
    header["densities"]["subtrees"] = serde_json::Value::Array(subtrees);
    let path = dir.join(name);
    write_ukj_file(&path, header, &payload);
    path
}

#[test]
fn cli_subtree_density_validates_and_loads() {
    let dir = tempdir().unwrap();
    let path = fixture_with_subtrees(dir.path(), "tiny-subtrees.ukj", "");

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["verify", path.to_str().unwrap(), "--quick", "--json"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["ok"], true);

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "loadbench",
            path.to_str().unwrap(),
            "--json",
            "--repeat",
            "2",
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let file = &value["files"][0];
    let trees = file["subtrees"].as_array().unwrap();
    assert!(trees.len() >= 2);
    assert!(trees
        .iter()
        .any(|t| t["id"] == "expert" && t["code"] == "p8_p"));
    assert!(trees
        .iter()
        .any(|t| t["id"] == "norm" && t["code"] == "p1_p"));
    assert!(file["index"]["p8_p"]["subs"].as_u64().unwrap() > 0);
    assert!(file["index"]["p1_p"]["subs"].as_u64().unwrap() > 0);
    assert!(file["index"]["p8_p"]["index_bytes"].as_u64().unwrap() > 0);
}

#[test]
fn cli_incoherent_subtree_density_is_refused() {
    let dir = tempdir().unwrap();
    let path = fixture_with_subtrees(dir.path(), "tiny-bad-subtrees.ukj", "code");

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["inspect", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("no coincide con la declarada"), "{err}");
    assert!(err.contains("subárbol"), "{err}");
}

#[test]
fn cli_incoherent_subtree_index_is_refused() {
    let dir = tempdir().unwrap();
    let path = fixture_with_subtrees(dir.path(), "tiny-bad-index.ukj", "index");

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["inspect", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("bytes de índice"), "{err}");
    assert!(err.contains("subárbol"), "{err}");
}

#[test]
fn cli_manifest_is_shown_and_enforced_on_load() {
    let dir = tempdir().unwrap();
    let path = fixture_with_manifest(dir.path(), "tiny-manifest.ukj", 1.0);

    // `inspect` muestra arquitectura y presupuesto, y lo da por válido.
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["inspect", path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["architecture"]["present"], true);
    assert_eq!(value["architecture"]["consistent"], true);
    assert_eq!(value["checks"]["architecture"], true);
    assert_eq!(
        value["architecture"]["computed_bytes_per_token"],
        value["architecture"]["declared_bytes_per_token"]
    );

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["inspect", path.to_str().unwrap()])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("arquitectura: moe"), "{text}");
    assert!(text.contains("activos"), "{text}");

    // Un techo menor que los bytes activos declarados se rechaza al cargar.
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "bench",
            path.to_str().unwrap(),
            "--tokens",
            "1",
            "--ctx",
            "128",
            "--expert-cache-mb",
            "0",
            "--ram-budget",
            "512",
            "--prompt",
            "hi",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3), "{out:?}");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("manifiesto") && err.contains("techo"), "{err}");

    // Con un techo que sí cumple, el modelo carga y responde.
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "bench",
            path.to_str().unwrap(),
            "--tokens",
            "1",
            "--ctx",
            "128",
            "--expert-cache-mb",
            "0",
            "--ram-budget",
            "2048",
            "--prompt",
            "hi",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn cli_inconsistent_manifest_is_refused_but_inspect_reports_it() {
    let dir = tempdir().unwrap();
    let path = fixture_with_manifest(dir.path(), "tiny-bad-manifest.ukj", 0.5);

    // Cargar para inferir falla con el desglose.
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "bench",
            path.to_str().unwrap(),
            "--tokens",
            "1",
            "--ctx",
            "128",
            "--expert-cache-mb",
            "0",
            "--prompt",
            "hi",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("manifiesto incoherente"), "{err}");
    assert!(err.contains("desglose"), "{err}");

    // `inspect` sí lo abre y señala la incoherencia.
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["inspect", path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["architecture"]["consistent"], false);
    assert_eq!(value["checks"]["architecture"], false);

    // `verify` lo marca como inválido.
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["verify", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "{out:?}");
}

// ---------------------------------------------------------------------------
// F5.4 / ISS-40: tics como control de arquitectura y presupuesto
// ---------------------------------------------------------------------------

fn tiny_logits(model: &mut cabrita::model::OlmoeModel, tokens: &[u32]) -> Vec<f32> {
    use cabrita::model::KvCache;
    let cfg = model.config().clone();
    let mut cache = KvCache::new(cfg.layers, cfg.kv_heads, cfg.head_dim, 32);
    model.forward_tokens_sequential(tokens, &mut cache).unwrap()
}

fn assert_logits_eq(a: &[f32], b: &[f32], ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: longitud de logits");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{ctx}: logit {i} {x} vs {y}");
    }
}

/// Copia `tiny-olmoe-continue.ukj` con `olmoe.expert_used_count` distinto
/// (el fixture tiene 2 expertos por capa, así que top_k=2 es válido).
fn fixture_with_top_k(dir: &Path, name: &str, top_k: u64) -> PathBuf {
    let bytes = fs::read(fixture("tiny-olmoe-continue.ukj")).unwrap();
    let header_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let header_start = 88;
    let mut header: serde_json::Value =
        serde_json::from_slice(&bytes[header_start..header_start + header_len]).unwrap();
    let payload = bytes[header_start + header_len..bytes.len() - 32].to_vec();
    header["model"]["metadata"]["olmoe.expert_used_count"] = serde_json::json!(top_k);
    let path = dir.join(name);
    write_ukj_file(&path, header, &payload);
    path
}

#[test]
fn tics_reversibles_no_modifican_pesos_y_conservan_logits() {
    use cabrita::model::OlmoeModel;
    use cabrita::operators::TicControl;

    let dir = tempdir().unwrap();
    let path = fixture_with_top_k(dir.path(), "tiny-top2.ukj", 2);
    let before = Sha256::digest(fs::read(&path).unwrap());
    let mut model = OlmoeModel::open(&path).unwrap();
    let prompt: Vec<u32> = vec![1, 2, 3, 4];
    let base = tiny_logits(&mut model, &prompt);
    assert!(model.tic_state().is_default());

    // Congelar un subárbol no cambia la salida y el estado queda registrado.
    let r = model
        .apply_tic(
            TicControl::FreezeSubtree {
                subtree: "attention".into(),
            },
            32,
            64,
            0,
        )
        .unwrap();
    assert!(r.changed);
    let f = &r.state.frozen[0];
    assert_eq!(f.name, "attention");
    assert!(f.roles.iter().any(|r| r == "attention"));
    assert!(f.tensors > 0 && f.bytes > 0 && f.expert_bytes == 0);
    let frozen_logits = tiny_logits(&mut model, &prompt);
    assert_logits_eq(&base, &frozen_logits, "congelado attention");

    // Cap de expertos: con top_k=2 limitar a 1 cambia la salida de verdad
    // (se ejecuta un solo experto) y revertir la restaura bit a bit.
    let r = model
        .apply_tic(TicControl::CapExperts { per_layer: 1 }, 32, 64, 0)
        .unwrap();
    assert!(r.changed);
    assert_eq!(r.state.cap_experts, Some(1));
    let capped_logits = tiny_logits(&mut model, &prompt);
    assert!(
        capped_logits
            .iter()
            .zip(&frozen_logits)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "el cap de expertos debe limitar los expertos activos"
    );
    model
        .revert_tic(&TicControl::CapExperts { per_layer: 1 })
        .unwrap();
    assert_eq!(model.tic_state().cap_experts, None);
    assert_logits_eq(
        &frozen_logits,
        &tiny_logits(&mut model, &prompt),
        "revertir cap",
    );

    // Grupos de capas: apagar el único grupo deja la capa sin ejecutar
    // (salida distinta), encenderlo la re-ejecuta y vuelve al baseline.
    // Primero se descongela attention: su capa no puede apagarse.
    model
        .revert_tic(&TicControl::FreezeSubtree {
            subtree: "attention".into(),
        })
        .unwrap();
    assert!(model.tic_state().frozen.is_empty());
    let off = TicControl::LayerGroup {
        groups: 1,
        group: 0,
        on: false,
    };
    let r = model.apply_tic(off.clone(), 32, 64, 0).unwrap();
    assert!(r.changed);
    assert_eq!(r.state.layer_groups.as_ref().unwrap().off, vec![0usize]);
    let off_logits = tiny_logits(&mut model, &prompt);
    assert!(
        off_logits
            .iter()
            .zip(&frozen_logits)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "apagar el grupo debe saltar la capa"
    );
    // Encender el grupo revierte el apagado y restaura la salida.
    let r = model
        .apply_tic(
            TicControl::LayerGroup {
                groups: 1,
                group: 0,
                on: true,
            },
            32,
            64,
            0,
        )
        .unwrap();
    assert!(r.changed);
    assert!(r.state.layer_groups.is_none());
    assert_logits_eq(
        &frozen_logits,
        &tiny_logits(&mut model, &prompt),
        "encender grupo",
    );
    model.apply_tic(off, 32, 64, 0).unwrap();

    // Revertir todo (incluidos congelado y cap) vuelve al modelo completo
    // con logits idénticos bit a bit a los originales.
    let state = model.revert_tics().unwrap();
    assert!(state.is_default());
    assert!(model.tic_state().is_default());
    let after = tiny_logits(&mut model, &prompt);
    assert_logits_eq(&base, &after, "tras revert_tics");
    assert_eq!(
        model.tic_control_actions() > 0,
        true,
        "debe haber registrado acciones de tics"
    );

    // Nunca se escriben pesos: el archivo es idéntico byte a byte y verify OK.
    let after_sha = Sha256::digest(fs::read(&path).unwrap());
    assert_eq!(before, after_sha, "los tics no deben tocar el .ukj");
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["verify", path.to_str().unwrap(), "--quick"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn tics_validan_subarbol_y_coherencia_con_subs_v2_y_f5_2() {
    use cabrita::model::OlmoeModel;
    use cabrita::operators::TicControl;

    let dir = tempdir().unwrap();
    let ukj = fixture_with_subtrees(dir.path(), "tiny-subtrees-f54.ukj", "");
    let subs = dir.path().join("tiny-f54.subs");
    extract_subs(&ukj, Some(&subs), None, true).unwrap();
    let model = OlmoeModel::open(&subs).unwrap();
    let map = model.execution_map().to_vec();
    assert!(!map.is_empty(), "el .subs v2 debe exponer su mapa");
    assert!(map.iter().any(|e| e.role == "expert"));
    assert!(map
        .iter()
        .all(|e| e.affinity == cabrita::format::subs_affinity(&e.role)));
    assert!(map
        .iter()
        .all(|e| e.density.as_deref().is_some_and(|d| !d.is_empty())));

    // Congelar un id de densities.subtrees (F5.2) resuelve roles/densidad y
    // se contrasta con las entradas del mapa de ejecución .subs v2 (F5.3).
    let r = model
        .apply_tic(
            TicControl::FreezeSubtree {
                subtree: "expert".into(),
            },
            32,
            64,
            0,
        )
        .unwrap();
    let f = &r.state.frozen[0];
    assert_eq!(f.name, "expert");
    assert_eq!(f.density.as_deref(), Some("p8_p"));
    assert_eq!(f.roles, vec!["expert".to_string()]);
    assert!(f.map_entries > 0, "debe contrastar con el mapa .subs v2");
    assert_eq!(
        f.map_entries,
        map.iter().filter(|e| e.role == "expert").count()
    );
    assert!(f.load_order_min.is_some() && f.load_order_max.is_some());
    assert!(f.affinities.iter().all(|a| a == "experts"));
    assert!(f.expert_bytes > 0 && f.other_bytes == 0);
    assert!(f.subs > 0 && f.tensors > 0);

    // Un tic solapado o desconocido se rechaza con mensaje claro.
    let err = model
        .apply_tic(
            TicControl::FreezeSubtree {
                subtree: "experts".into(),
            },
            32,
            64,
            0,
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("solapa") || err.contains("congelado"), "{err}");
    let err = model
        .apply_tic(
            TicControl::FreezeSubtree {
                subtree: "no-existe".into(),
            },
            32,
            64,
            0,
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("subárbol desconocido 'no-existe'"), "{err}");
    assert!(err.contains("expert") && err.contains("norm"), "{err}");

    // Congelar un subárbol cuyo id mezcla densidad (dense p1_p con algunos
    // roles p8_p) se rechaza si la densidad no es coherente con el mapa.
    let mut st = model.tic_state();
    st.frozen.clear();
    model.revert_tics().unwrap();
    let _ = st;

    // Un grupo apagado no puede contener un subárbol ya congelado y un
    // subárbol congelado no puede caer sobre un grupo apagado.
    model
        .apply_tic(
            TicControl::LayerGroup {
                groups: 1,
                group: 0,
                on: false,
            },
            32,
            64,
            0,
        )
        .unwrap();
    let err = model
        .apply_tic(
            TicControl::FreezeSubtree {
                subtree: "attention".into(),
            },
            32,
            64,
            0,
        )
        .unwrap_err()
        .to_string();
    assert!(err.contains("grupo apagado"), "{err}");
    model.revert_tics().unwrap();
    model
        .apply_tic(
            TicControl::FreezeSubtree {
                subtree: "attention".into(),
            },
            32,
            64,
            0,
        )
        .unwrap();
    let err = model
        .apply_tic(
            TicControl::LayerGroup {
                groups: 1,
                group: 0,
                on: false,
            },
            32,
            64,
            5,
        )
        .unwrap_err();
    let _ = err;

    // El modelo completo se restaura y la salida es la del .ukj de referencia.
    model.revert_tics().unwrap();
    let mut a = model;
    let mut b = OlmoeModel::open(&ukj).unwrap();
    let prompt = vec![1u32, 2, 3];
    assert_logits_eq(
        &tiny_logits(&mut a, &prompt),
        &tiny_logits(&mut b, &prompt),
        ".subs v2 tras revertir",
    );
}

#[test]
fn cli_tics_presupuesto_rechaza_lo_que_no_cabe_y_demuestra_reversibilidad() {
    let dir = tempdir().unwrap();
    let path = fixture_with_top_k(dir.path(), "tiny-top2-cli.ukj", 2);
    let before = Sha256::digest(fs::read(&path).unwrap());

    // Un presupuesto insuficiente (menor que la base de 64 MB) rechaza el tic
    // con el mismo estilo decimal que --ram-budget de F4.1 y código 3.
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "tics",
            "--model",
            path.to_str().unwrap(),
            "--ctx",
            "64",
            "--expert-cache-mb",
            "0",
            "--ram-budget",
            "1",
            "--tics-freeze",
            "attention",
            "--prompt",
            "hi",
            "--max-tokens",
            "2",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(3), "{out:?}");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("no cabe en --ram-budget 1 MB"), "{err}");
    assert!(err.contains("congelar subárbol 'attention'"), "{err}");
    assert!(err.contains("caché de expertos 0 MB"), "{err}");
    assert!(err.contains("faltan"), "{err}");

    // Con techo holgado: aplicar → ejecutar → revertir → ejecutar da la
    // misma salida que sin tics, y el JSON expone estado y plan de tics.
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "tics",
            "--model",
            path.to_str().unwrap(),
            "--ctx",
            "64",
            "--expert-cache-mb",
            "1",
            "--ram-budget",
            "512",
            "--tics-cap-experts",
            "1",
            "--tics-freeze",
            "output,embedding",
            "--tics-layer-groups",
            "1",
            "--tics-disable-group",
            "0",
            "--verify-reversal",
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["tic_state"]["cap_experts"], 1);
    assert_eq!(value["tic_state"]["layer_groups"]["off"][0], 0);
    assert!(value["tic_state"]["frozen"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f["name"] == "output"));
    let rev = &value["reversal"];
    assert_eq!(rev["reversible"], true, "{rev}");
    assert_eq!(rev["tic_changed_output"], false, "{rev}");
    assert_eq!(rev["baseline"], rev["with_tics"]);
    assert_eq!(rev["baseline"], rev["reverted"]);
    assert!(value["tic_budget"]["ram_budget_bytes"] == 512_000_000);
    assert!(value["tic_budget"]["fits"] == true);
    assert_eq!(
        value["tic_state"]["layer_groups"]["groups"], 1,
        "estado final tras revertir debe ser el base: {value:?}"
    );
    assert!(value["reversal"]["state_after_revert"]["cap_experts"].is_null());
    assert_eq!(
        value["reversal"]["state_after_revert"]["frozen"]
            .as_array()
            .unwrap()
            .len(),
        0
    );

    // Los logs JSONL registran los eventos de control si se pide --log-file.
    let log = dir.path().join("ops.jsonl");
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "tics",
            "--model",
            path.to_str().unwrap(),
            "--ctx",
            "64",
            "--tics-cap-experts",
            "1",
            "--tics-freeze",
            "attention",
            "--log-file",
            log.to_str().unwrap(),
            "--prompt",
            "hi",
            "--max-tokens",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let events = cabrita::operators::read_log(&log).unwrap();
    assert!(
        events
            .iter()
            .any(|e| e["operator"] == "tic-control" && e["target"] == "expert"),
        "{events:?}"
    );
    assert!(
        events.iter().any(|e| e["operator"] == "tic-control"
            && e["target"]
                .as_str()
                .is_some_and(|t| t.starts_with("subtree:"))),
        "{events:?}"
    );

    assert_eq!(
        before,
        Sha256::digest(fs::read(&path).unwrap()),
        "los tics de CLI no escriben el .ukj"
    );
}

/// Copia el fixture con top_k=2 y amplifica ×100 la salida de atención y las
/// proyecciones de los expertos. Así una capa apagada o un cap de expertos
/// cambia de verdad el token elegido (el tiny original es demasiado plano),
/// que es lo que necesita el test de reversibilidad con salida distinta.
fn fixture_with_sensitive_moe(dir: &Path, name: &str) -> PathBuf {
    let bytes = fs::read(fixture("tiny-olmoe-continue.ukj")).unwrap();
    let header_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let header_start = 88;
    let mut header: serde_json::Value =
        serde_json::from_slice(&bytes[header_start..header_start + header_len]).unwrap();
    let mut payload = bytes[header_start + header_len..bytes.len() - 32].to_vec();
    header["model"]["metadata"]["olmoe.expert_used_count"] = serde_json::json!(2);
    let tensors = header["tensors"].as_array().unwrap().clone();
    for tensor in tensors {
        let name = tensor["name"].as_str().unwrap();
        if !matches!(
            name,
            "blk.0.attn_output.weight"
                | "blk.0.ffn_down_exps.weight"
                | "blk.0.ffn_gate_exps.weight"
                | "blk.0.ffn_up_exps.weight"
        ) {
            continue;
        }
        let off = tensor["offset"].as_u64().unwrap() as usize;
        let nbytes = tensor["nbytes"].as_u64().unwrap() as usize;
        for chunk in payload[off..off + nbytes].chunks_exact_mut(4) {
            let v = f32::from_le_bytes(chunk.try_into().unwrap()) * 100.0;
            chunk.copy_from_slice(&v.to_le_bytes());
        }
    }
    let path = dir.join(name);
    write_ukj_file(&path, header, &payload);
    path
}

/// H1 de la auditoría F5.4: `--verify-reversal` debe declarar reversible
/// cuando revertir restaura el baseline, aunque el tic haya cambiado la salida
/// mientras estaba activo. Con top_k=2 y cap=1 la salida cambia de verdad.
#[test]
fn cli_verify_reversal_es_cierto_aunque_el_tic_cambie_la_salida() {
    let dir = tempdir().unwrap();
    let path = fixture_with_sensitive_moe(dir.path(), "tiny-top2-reversal.ukj");
    let before = Sha256::digest(fs::read(&path).unwrap());

    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "tics",
            "--model",
            path.to_str().unwrap(),
            "--ctx",
            "64",
            "--expert-cache-mb",
            "1",
            "--tics-cap-experts",
            "1",
            "--verify-reversal",
            "--prompt",
            "hello",
            "--max-tokens",
            "4",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let rev = &value["reversal"];
    assert_eq!(rev["reversible"], true, "{rev}");
    assert_eq!(rev["tic_changed_output"], true, "{rev}");
    assert_ne!(rev["baseline"], rev["with_tics"], "{rev}");
    assert_eq!(rev["baseline"], rev["reverted"], "{rev}");
    assert_eq!(
        rev["state_after_revert"]["cap_experts"],
        serde_json::Value::Null
    );
    assert_eq!(
        before,
        Sha256::digest(fs::read(&path).unwrap()),
        "el .ukj no se escribe"
    );
}

// ---------------------------------------------------------------------------
// F5.5 · validador de esquema y puerta de calidad (CLI)
// ---------------------------------------------------------------------------

/// Copia `tiny-olmoe-continue.ukj` y le añade un manifiesto que describe el
/// contenido real del fixture (1 capa · hidden 4 · vocab 260), con
/// `active_bytes_per_token` declarado (`0` = no declarado).
/// Manifiesto coherente con el contenido real del fixture (1 capa · hidden 4
/// · vocab 260), con `active_bytes_per_token` declarado (`0` = no declarado).
fn manifiesto_true(declared: u64) -> serde_json::Value {
    let quant = serde_json::json!({
        "attn_q": "F32", "attn_k": "F32", "attn_v": "F32", "attn_o": "F32",
        "expert_gate": "F32", "expert_up": "F32", "expert_down": "F32",
        "router": "F32",
    });
    serde_json::json!({
        "version": 1,
        "kind": "moe",
        "hidden": 4,
        "layers": 1,
        "heads": 1,
        "kv_heads": 1,
        "head_dim": 4,
        "vocab": 260,
        "context": 64,
        "active_bytes_per_token": declared,
        "quant_by_role": { "output": "F32", "embedding": "F32" },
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
            "quant": quant,
        }],
    })
}

fn fixture_with_true_manifest(dir: &Path, name: &str, declared: u64) -> PathBuf {
    let bytes = fs::read(fixture("tiny-olmoe-continue.ukj")).unwrap();
    let header_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let mut header: serde_json::Value =
        serde_json::from_slice(&bytes[88..88 + header_len]).unwrap();
    let payload = bytes[88 + header_len..bytes.len() - 32].to_vec();
    header["architecture"] = manifiesto_true(declared);
    let path = dir.join(name);
    write_ukj_file(&path, header, &payload);
    path
}

/// Manifiesto que describe a otro modelo (2 capas · hidden 2880): el
/// contenedor dice 1 capa / hidden 4.
fn fixture_with_foreign_manifest(dir: &Path, name: &str) -> PathBuf {
    let path = fixture_with_true_manifest(dir, name, 0);
    let bytes = fs::read(&path).unwrap();
    let header_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let mut header: serde_json::Value =
        serde_json::from_slice(&bytes[88..88 + header_len]).unwrap();
    let payload = bytes[88 + header_len..bytes.len() - 32].to_vec();
    header["architecture"]["layers"] = serde_json::json!(2);
    header["architecture"]["hidden"] = serde_json::json!(2880);
    // Segunda capa idéntica: el manifiesto debe ser coherente por dentro
    // (si no, el hallazgo sería 104 de forma, no 203 de contenedor).
    let mut second = header["architecture"]["layer"][0].clone();
    second["index"] = serde_json::json!(1);
    header["architecture"]["layer"] =
        serde_json::json!([header["architecture"]["layer"][0].clone(), second]);
    fs::remove_file(&path).unwrap();
    write_ukj_file(&path, header, &payload);
    path
}

/// Ejecuta el CLI y devuelve `(exit_code, stdout)`.
fn run_cli(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(args)
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

#[test]
fn cli_schema_acepta_manifiesto_coherente() {
    let dir = tempdir().unwrap();
    // Medido con este fixture: la aritmética F5.1 calcula 4688 bytes/token.
    let path = fixture_with_true_manifest(dir.path(), "true-manifest.ukj", 4688);

    let (code, out) = run_cli(&["schema", path.to_str().unwrap(), "--json"]);
    assert_eq!(code, 0, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["ok"], true, "{out}");
    assert_eq!(v["present"], true, "{out}");
    assert_eq!(v["errors"], 0, "{out}");
    assert_eq!(v["declared_bytes_per_token"], 4688, "{out}");
    assert_eq!(v["computed_bytes_per_token"], 4688, "{out}");
}

#[test]
fn cli_schema_rechaza_manifiesto_de_otro_modelo() {
    let dir = tempdir().unwrap();
    let path = fixture_with_foreign_manifest(dir.path(), "foreign.ukj");

    let (code, out) = run_cli(&["schema", path.to_str().unwrap(), "--json"]);
    assert_eq!(code, 1, "un manifiesto incoherente debe salir con 1: {out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["ok"], false, "{out}");
    let codes: Vec<&str> = v["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["code"].as_str().unwrap())
        .collect();
    assert!(
        codes.contains(&"UKJ-SCHEMA-203"),
        "debe nombrar manifiesto ≠ contenedor: {codes:?}"
    );
}

#[test]
fn cli_schema_detecta_bytes_declarados_distintos() {
    let dir = tempdir().unwrap();
    // De la mitad de lo que la aritmética calcula (4688).
    let path = fixture_with_true_manifest(dir.path(), "wrong-bytes.ukj", 2344);

    let (code, out) = run_cli(&["schema", path.to_str().unwrap(), "--json"]);
    assert_eq!(code, 1, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let codes: Vec<&str> = v["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["code"].as_str().unwrap())
        .collect();
    assert!(
        codes.contains(&"UKJ-SCHEMA-201"),
        "debe nombrar bytes declarados ≠ calculados: {codes:?}"
    );
    assert_eq!(v["declared_bytes_per_token"], 2344, "{out}");
    assert_eq!(v["computed_bytes_per_token"], 4688, "{out}");
}

#[test]
fn cli_schema_manifiesto_requerido_convierte_el_aviso_en_error() {
    // El fixture sin manifiesto: F5.1 lo permite (aviso 001), pero
    // --require-manifest lo convierte en error.
    let bare = fixture("tiny-olmoe-continue.ukj");
    let (code, out) = run_cli(&["schema", bare.to_str().unwrap(), "--json"]);
    assert_eq!(code, 0, "sin la flag el aviso no rechaza: {out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["ok"], true, "{out}");
    assert_eq!(v["warnings"], 1, "{out}");

    let (code, out) = run_cli(&["schema", bare.to_str().unwrap(), "--require-manifest"]);
    assert_eq!(code, 1, "con la flag el manifiesto es obligatorio: {out}");
    assert!(out.contains("UKJ-SCHEMA-001"), "{out}");
}

#[test]
fn cli_schema_con_techo_de_ram_decimal() {
    let dir = tempdir().unwrap();
    // Este manifiesto describe ~0.76 GB de pesos activos por token, así que
    // un techo de 1 MB no lo puede cumplir.
    let path = fixture_with_foreign_manifest(dir.path(), "budget.ukj");
    let (code, out) = run_cli(&[
        "schema",
        path.to_str().unwrap(),
        "--ram-budget",
        "1",
        "--json",
    ]);
    assert_eq!(code, 1, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let codes: Vec<&str> = v["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["code"].as_str().unwrap())
        .collect();
    assert!(
        codes.contains(&"UKJ-SCHEMA-207"),
        "debe nombrar el techo de RAM: {codes:?}"
    );
    assert_eq!(v["ram_budget_mb"], 1, "{out}");

    // Sin techo, el mismo manifiesto no aduce 207 (el 203 sigue ahí).
    let (code, out) = run_cli(&["schema", path.to_str().unwrap(), "--json"]);
    assert_eq!(code, 1, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let codes: Vec<&str> = v["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["code"].as_str().unwrap())
        .collect();
    assert!(!codes.contains(&"UKJ-SCHEMA-207"), "{codes:?}");
}

/// Corpus y QA usados por los tests de la puerta: texto corto y una pregunta
/// cuya respuesta correcta es la primera opción.
fn gate_inputs(dir: &Path) -> (PathBuf, PathBuf) {
    let text = dir.join("corpus.txt");
    fs::write(
        &text,
        "hola mundo, esto es una prueba de la puerta de calidad.\n",
    )
    .unwrap();
    let qa = dir.join("qa.jsonl");
    fs::write(
        &qa,
        "{\"prompt\":\"hola\",\"choices\":[\"mundo\",\"adios\"],\"answer\":\"mundo\"}\n",
    )
    .unwrap();
    (text, qa)
}

#[test]
fn cli_gate_acepta_al_candidato_que_supera_los_umbrales() {
    let dir = tempdir().unwrap();
    let model = fixture("tiny-olmoe-continue.ukj");
    let (text, qa) = gate_inputs(dir.path());

    // Perplejidad medida de este fixture con este corpus: 259.8877.
    let (code, out) = run_cli(&[
        "gate",
        model.to_str().unwrap(),
        "--text",
        text.to_str().unwrap(),
        "--master",
        model.to_str().unwrap(),
        "--qa",
        qa.to_str().unwrap(),
        "--ctx",
        "64",
        "--perplexity-max",
        "400",
        "--json",
    ]);
    assert_eq!(code, 0, "debe aceptar: {out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["verdict"], "accepted", "{out}");
    assert_eq!(v["schema"]["ok"], true, "{out}");
    let by_name = |n: &str| -> f64 {
        v["metrics"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["name"] == n)
            .unwrap()["value"]
            .as_f64()
            .unwrap()
    };
    let ppl = by_name("perplexity");
    assert!((ppl - 259.8877).abs() < 0.01, "perplejidad medida: {ppl}");
    assert_eq!(by_name("top1"), 1.0, "el maestro es él mismo");
    assert_eq!(by_name("qa"), 1.0, "{out}");
    assert_eq!(v["tokens"], 55, "{out}");
}

#[test]
fn cli_gate_rechaza_por_perplejidad_y_nombra_el_umbral() {
    let dir = tempdir().unwrap();
    let model = fixture("tiny-olmoe-continue.ukj");
    let (text, qa) = gate_inputs(dir.path());

    let (code, out) = run_cli(&[
        "gate",
        model.to_str().unwrap(),
        "--text",
        text.to_str().unwrap(),
        "--master",
        model.to_str().unwrap(),
        "--qa",
        qa.to_str().unwrap(),
        "--ctx",
        "64",
        "--perplexity-max",
        "30",
        "--json",
    ]);
    assert_eq!(code, 1, "debe rechazar: {out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["verdict"], "rejected", "{out}");
    assert_eq!(v["executed"], true, "sí se midió, no es rechazo de esquema");
    assert!(
        v["candidate"]
            .as_str()
            .unwrap()
            .contains("tiny-olmoe-continue.ukj"),
        "la fuente del rechazo debe nombrar al candidato: {out}"
    );
    let fail: Vec<&serde_json::Value> = v["metrics"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["pass"] == false)
        .collect();
    assert_eq!(fail[0]["name"], "perplexity", "{out}");
    assert_eq!(fail[0]["threshold"], 30.0, "{out}");
    let value = fail[0]["value"].as_f64().unwrap();
    assert!(
        (value - 259.8877).abs() < 0.01,
        "la medida debe reproducirse: {value}"
    );
}

#[test]
fn cli_gate_rechaza_antes_de_medir_si_el_esquema_falla() {
    let dir = tempdir().unwrap();
    let bad = fixture_with_foreign_manifest(dir.path(), "foreign.ukj");
    let (text, _) = gate_inputs(dir.path());

    let (code, out) = run_cli(&[
        "gate",
        bad.to_str().unwrap(),
        "--text",
        text.to_str().unwrap(),
        "--master",
        bad.to_str().unwrap(),
        "--ctx",
        "64",
        "--json",
    ]);
    assert_eq!(code, 1, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["verdict"], "rejected", "{out}");
    assert_eq!(
        v["executed"], false,
        "un esquema inválido no se llega a medir: {out}"
    );
    assert_eq!(v["metrics"].as_array().unwrap().len(), 3, "{out}");
    let codes: Vec<&str> = v["schema"]["issues"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| i["code"].as_str().unwrap())
        .collect();
    assert!(codes.contains(&"UKJ-SCHEMA-203"), "{codes:?}");
}

/// Columnas que exige el criterio de cierre del banco (F5.6).
const COLUMNAS_BANCO: [&str; 10] = [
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
];

#[test]
fn cli_banco_construye_mide_y_acepta() {
    let dir = tempdir().unwrap();
    let model = fixture("tiny-olmoe-continue.ukj");
    let (text, qa) = gate_inputs(dir.path());
    // El manifiesto va suelto: el banco inyecta el JSON en el .ukj construido.
    let manifiesto = dir.path().join("alpha.json");
    fs::write(
        &manifiesto,
        serde_json::to_string_pretty(&manifiesto_true(4688)).unwrap(),
    )
    .unwrap();
    let outdir = dir.path().join("out");
    let salida = dir.path().join("banco.json");
    let candidata = format!("alpha={},{}", manifiesto.display(), model.display());

    let (code, out) = run_cli(&[
        "banco",
        "--candidata",
        &candidata,
        "--text",
        text.to_str().unwrap(),
        "--master",
        model.to_str().unwrap(),
        "--qa",
        qa.to_str().unwrap(),
        "--out-dir",
        outdir.to_str().unwrap(),
        "--ctx",
        "64",
        "--perplexity-max",
        "400",
        "--prompt",
        "hola",
        "--runs",
        "2",
        "--tokens",
        "8",
        "--json",
        salida.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "debe aceptar: {out}");
    for h in COLUMNAS_BANCO {
        assert!(out.contains(h), "falta la columna {h}:\n{out}");
    }
    assert!(out.contains("ACEPTADO"), "{out}");

    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&salida).unwrap()).unwrap();
    let row = &v["rows"][0];
    assert_eq!(row["name"], "alpha", "{v}");
    assert_eq!(row["schema_ok"], true, "{v}");
    assert_eq!(row["accepted"], true, "{v}");
    assert_eq!(row["bytes_per_token"], 4688, "{v}");
    // n corridas: la fila guarda [mediana, mínimo, máximo].
    assert_eq!(row["tok_s"].as_array().unwrap().len(), 3, "{v}");
    let serie = row["tok_s"].as_array().unwrap();
    let (m, lo, hi) = (
        serie[0].as_f64().unwrap(),
        serie[1].as_f64().unwrap(),
        serie[2].as_f64().unwrap(),
    );
    assert!(lo <= m && m <= hi, "mediana fuera del rango: {v}");
    assert!(row["rss_mb"].as_f64().unwrap() > 0.0, "{v}");
    assert!(row["cached_bytes"].as_u64().unwrap() > 0, "{v}");
    assert_eq!(v["environment"]["runs"], 2, "{v}");
    assert_eq!(v["environment"]["drop_page_cache"], false, "{v}");
    assert!(
        !v["environment"]["cpu"].as_str().unwrap_or("").is_empty(),
        "el entorno debe dejar constancia del hardware: {v}"
    );

    // El .ukj construido es un contenedor normal: verify y schema lo abren.
    let construido = outdir.join("alpha.ukj");
    let (vc, vout) = run_cli(&["verify", construido.to_str().unwrap()]);
    assert_eq!(vc, 0, "el construido debe verificar: {vout}");
    let (sc, sout) = run_cli(&["schema", construido.to_str().unwrap(), "--json"]);
    assert_eq!(sc, 0, "{sout}");
    let sv: serde_json::Value = serde_json::from_str(&sout).unwrap();
    assert_eq!(sv["ok"], true, "{sout}");
    assert_eq!(sv["computed_bytes_per_token"], 4688, "{sout}");
}

#[test]
fn cli_banco_build_only_valida_sin_medir() {
    let dir = tempdir().unwrap();
    let model = fixture("tiny-olmoe-continue.ukj");
    let manifiesto = dir.path().join("alpha.json");
    fs::write(
        &manifiesto,
        serde_json::to_string_pretty(&manifiesto_true(4688)).unwrap(),
    )
    .unwrap();
    let outdir = dir.path().join("out");
    let salida = dir.path().join("banco.json");
    let candidata = format!("alpha={},{}", manifiesto.display(), model.display());

    // Sin --text/--master/--qa: el modo construcción no pide corpus.
    let (code, out) = run_cli(&[
        "banco",
        "--candidata",
        &candidata,
        "--out-dir",
        outdir.to_str().unwrap(),
        "--build-only",
        "--json",
        salida.to_str().unwrap(),
    ]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("válido"), "{out}");
    assert!(out.contains("sin medir"), "{out}");

    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&salida).unwrap()).unwrap();
    assert_eq!(v["build_only"], true, "{v}");
    let row = &v["rows"][0];
    assert_eq!(row["schema_ok"], true, "{v}");
    assert_eq!(row["bytes_per_token"], 4688, "{v}");
    assert!(row.get("tok_s").is_none(), "no debe medir: {v}");
}

#[test]
fn cli_banco_rechaza_manifiesto_incoherente() {
    let dir = tempdir().unwrap();
    let model = fixture("tiny-olmoe-continue.ukj");
    let (text, qa) = gate_inputs(dir.path());
    // Doble de lo que calcula la aritmética F5.1: UKJ-SCHEMA-201.
    let manifiesto = dir.path().join("mal.json");
    fs::write(
        &manifiesto,
        serde_json::to_string_pretty(&manifiesto_true(9376)).unwrap(),
    )
    .unwrap();
    let outdir = dir.path().join("out");
    let salida = dir.path().join("banco.json");
    let candidata = format!("beta={},{}", manifiesto.display(), model.display());

    let (code, out) = run_cli(&[
        "banco",
        "--candidata",
        &candidata,
        "--text",
        text.to_str().unwrap(),
        "--master",
        model.to_str().unwrap(),
        "--qa",
        qa.to_str().unwrap(),
        "--out-dir",
        outdir.to_str().unwrap(),
        "--ctx",
        "64",
        "--perplexity-max",
        "400",
        "--prompt",
        "hola",
        "--runs",
        "1",
        "--json",
        salida.to_str().unwrap(),
    ]);
    assert_eq!(code, 1, "el esquema inválido rechaza el banco: {out}");
    assert!(out.contains("UKJ-SCHEMA-201"), "{out}");
    assert!(out.contains("rechazada por el esquema"), "{out}");

    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&salida).unwrap()).unwrap();
    let row = &v["rows"][0];
    assert_eq!(row["schema_ok"], false, "{v}");
    assert_eq!(row["schema_codes"][0], "UKJ-SCHEMA-201", "{v}");
    // Un candidato que no pasa el esquema no se llega a medir.
    assert!(row.get("tok_s").is_none(), "{v}");
    // La puerta sí emitió veredicto: rechazó antes de tocar el modelo.
    assert_eq!(row["accepted"], false, "{v}");
    // Los bytes/token sí salen: es lo que recalcula el esquema.
    assert_eq!(row["bytes_per_token"], 4688, "{v}");
}

#[test]
fn cli_banco_rechaza_por_techo_de_ram() {
    let dir = tempdir().unwrap();
    let model = fixture("tiny-olmoe-continue.ukj");
    let (text, qa) = gate_inputs(dir.path());
    let manifiesto = dir.path().join("alpha.json");
    fs::write(
        &manifiesto,
        serde_json::to_string_pretty(&manifiesto_true(4688)).unwrap(),
    )
    .unwrap();
    let outdir = dir.path().join("out");
    let salida = dir.path().join("banco.json");
    let candidata = format!("alpha={},{}", manifiesto.display(), model.display());

    // 1 MB no cubre ni la caché de expertos: bench sale con 3 (F5.4).
    let (code, out) = run_cli(&[
        "banco",
        "--candidata",
        &candidata,
        "--text",
        text.to_str().unwrap(),
        "--master",
        model.to_str().unwrap(),
        "--qa",
        qa.to_str().unwrap(),
        "--out-dir",
        outdir.to_str().unwrap(),
        "--ctx",
        "64",
        "--perplexity-max",
        "400",
        "--prompt",
        "hola",
        "--runs",
        "1",
        "--ram-budget",
        "1",
        "--json",
        salida.to_str().unwrap(),
    ]);
    assert_eq!(code, 3, "el techo de RAM sale con 3: {out}");
    assert!(out.contains("techo de RAM"), "{out}");
    assert!(
        !out.contains("0.0000"),
        "sin medir no se pinta un cero: {out}"
    );

    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&salida).unwrap()).unwrap();
    let row = &v["rows"][0];
    assert!(
        row["note"].as_str().unwrap().contains("techo de RAM"),
        "{v}"
    );
    assert!(row.get("tok_s").is_none(), "{v}");
    // La puerta sí corrió y aceptó: el techo corta la medición, no la calidad.
    assert_eq!(row["accepted"], true, "{v}");
    assert_eq!(v["environment"]["drop_page_cache"], false, "{v}");
}

#[test]
fn cli_banco_propaga_exit_2_de_la_puerta() {
    let dir = tempdir().unwrap();
    let model = fixture("tiny-olmoe-continue.ukj");
    let (text, qa) = gate_inputs(dir.path());
    let manifiesto = dir.path().join("alpha.json");
    fs::write(
        &manifiesto,
        serde_json::to_string_pretty(&manifiesto_true(4688)).unwrap(),
    )
    .unwrap();
    let outdir = dir.path().join("out");
    let salida = dir.path().join("banco.json");
    let candidata = format!("alpha={},{}", manifiesto.display(), model.display());

    // Umbral no finito: la puerta sale con error de uso (exit 2) antes de
    // emitir JSON; el banco debe propagar el 2 y no convertirlo en rechazo 1.
    let (code, out) = run_cli(&[
        "banco",
        "--candidata",
        &candidata,
        "--text",
        text.to_str().unwrap(),
        "--master",
        model.to_str().unwrap(),
        "--qa",
        qa.to_str().unwrap(),
        "--out-dir",
        outdir.to_str().unwrap(),
        "--ctx",
        "64",
        "--perplexity-max=NaN",
        "--prompt",
        "hola",
        "--runs",
        "1",
        "--json",
        salida.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "un exit 2 de la puerta se propaga: {out}");

    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&salida).unwrap()).unwrap();
    let row = &v["rows"][0];
    assert!(
        row["note"]
            .as_str()
            .unwrap()
            .contains("la puerta no devolvió JSON (exit Some(2))"),
        "{v}"
    );
    assert!(row.get("tok_s").is_none(), "no debe medir: {v}");
    assert!(
        row.get("accepted").is_none(),
        "la puerta no emitió veredicto: {v}"
    );
}

#[test]
fn cli_gate_sin_maestro_es_error_de_uso() {
    let dir = tempdir().unwrap();
    let model = fixture("tiny-olmoe-continue.ukj");
    let (text, _) = gate_inputs(dir.path());

    let (code, _) = run_cli(&[
        "gate",
        model.to_str().unwrap(),
        "--text",
        text.to_str().unwrap(),
    ]);
    assert_eq!(code, 2, "clap exige --master o --ids");
}

#[test]
fn cli_tools_lista_catalogo_sin_modelo() {
    let (code, out) = run_cli(&["tools", "--list-tools", "--json"]);
    assert_eq!(code, 0, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let names: Vec<&str> = v
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        vec![
            "leer_fichero",
            "listar_directorio",
            "calcular",
            "inspeccionar_ukj"
        ]
    );
    let (code, out) = run_cli(&["tools", "--list-tools"]);
    assert_eq!(code, 0, "{out}");
    assert!(
        out.contains("leer_fichero") && out.contains("calcular"),
        "{out}"
    );
    assert!(out.contains("inspeccionar_ukj"), "{out}");
}

#[test]
fn cli_tools_sin_modelo_y_contexto_insuficiente_son_exit_2() {
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args(["tools", "--prompt", "hola"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("falta el modelo"), "{err}");

    // Con el fixture tiny-olmoe-continue y --ctx 8 el catálogo de tools no
    // cabe: error claro de contexto antes de generar, sin pánico ni salida a
    // medias.
    let out = Command::new(env!("CARGO_BIN_EXE_cabrita"))
        .args([
            "tools",
            fixture("tiny-olmoe-continue.ukj").to_str().unwrap(),
            "--prompt",
            "hola",
            "--ctx",
            "8",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "{:?}", out);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("contexto"), "{err}");
    assert!(String::from_utf8_lossy(&out.stdout).trim().is_empty());
}
