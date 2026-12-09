use std::fs;

use serde_json::{json, Value};

use crate::reader::UkjFile;
use crate::subs::SubsStatus;

/// Bytes en unidades decimales (1 GB = 1000 MB), igual que `budget::fmt_bytes`
/// y que la documentación. Antes dividía por 1024 y etiquetaba el resultado
/// como "GB": el mismo manifiesto mostraba 2,14 GB aquí y 2,30 GB en `budget`.
fn fmt_bytes(n: u64) -> String {
    let units = ["B", "KB", "MB", "GB", "TB"];
    let mut value = n as f64;
    for u in units {
        if value < 1000.0 || u == "TB" {
            return if u == "B" {
                format!("{n} B")
            } else {
                format!("{value:.2} {u}")
            };
        }
        value /= 1000.0;
    }
    format!("{n} B")
}

fn human(n: u64) -> String {
    fmt_bytes(n)
}

/// Valida las taxonomías embebidas: huella canónica, arquitectura y forma
/// mínima de cada mundo. Devuelve el resumen y si todo cuadra.
fn check_worlds(h: &crate::format::Header) -> (Vec<Value>, bool) {
    let mut out = Vec::with_capacity(h.worlds.len());
    let mut ok = true;
    for e in &h.worlds {
        let checksum_ok = crate::format::canonical_checksum(&e.worlds)
            .map(|c| c == e.checksum)
            .unwrap_or(false);
        let list = e.worlds.as_array().cloned().unwrap_or_default();
        let mut ids = std::collections::HashSet::new();
        let ids_unique = list.iter().all(|w| {
            w.get("id")
                .and_then(Value::as_str)
                .map(|id| ids.insert(id.to_string()))
                .unwrap_or(false)
        });
        let shape_ok = e.feature_dim >= 32
            && e.feature_dim <= 65536
            && !e.architecture.is_empty()
            && list.len() >= 2
            && ids_unique;
        ok &= checksum_ok && shape_ok;
        out.push(serde_json::json!({
            "id": e.id,
            "architecture": e.architecture,
            "feature_dim": e.feature_dim,
            "worlds_count": list.len(),
            "worlds_ids": ids.into_iter().collect::<Vec<_>>(),
            "checksum": e.checksum,
            "checksum_ok": checksum_ok,
            "shape_ok": shape_ok,
        }));
    }
    (out, ok)
}

pub fn inspect_report(ukj: &UkjFile, deep: bool, subs: Option<&SubsStatus>) -> Value {
    let h = &ukj.header;
    let total_parts = h.partes.unwrap_or(1);

    // Para modelos sharded, agrega conteos globales desde todas las partes.
    let (tensor_count, route_count, subs_count) = if total_parts > 1 {
        match crate::reader::discover_part_paths(ukj.path(), total_parts) {
            Ok(paths) => {
                let mut tensor_names: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                let mut route_ids: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                let mut nsubs: usize = 0;
                let mut ok_all = true;
                for p in paths {
                    match UkjFile::open(&p, false, false) {
                        Ok(part) => {
                            for t in &part.header.tensors {
                                tensor_names.insert(t.name.clone());
                                nsubs += t.subs.len();
                            }
                            for r in &part.header.routes {
                                route_ids.insert(r.id.clone());
                            }
                        }
                        Err(_) => {
                            ok_all = false;
                        }
                    }
                }
                if ok_all {
                    (tensor_names.len(), route_ids.len(), nsubs)
                } else {
                    let nsubs_primary: usize = h.tensors.iter().map(|t| t.subs.len()).sum();
                    (h.tensors.len(), h.routes.len(), nsubs_primary)
                }
            }
            Err(_) => {
                let nsubs_primary: usize = h.tensors.iter().map(|t| t.subs.len()).sum();
                (h.tensors.len(), h.routes.len(), nsubs_primary)
            }
        }
    } else {
        let nsubs_primary: usize = h.tensors.iter().map(|t| t.subs.len()).sum();
        (h.tensors.len(), h.routes.len(), nsubs_primary)
    };

    let size = fs::metadata(ukj.path()).map(|m| m.len()).unwrap_or(0);
    let ok = match subs {
        Some(s) => s.ok,
        None => true,
    };

    let mut report = serde_json::json!({
        "file": ukj.path().display().to_string(),
        "size": human(size),
        "size_bytes": size,
        "format": h.format,
        "version": h.version,
        "model_id": h.model.id,
        "partes": h.partes,
        "parte": h.parte,
        "tensor_count": tensor_count,
        "tensors_count": tensor_count,
        "route_count": route_count,
        "routes_count": route_count,
        "subs_count": subs_count,
        "subparameter_count": subs_count,
        "densities_count": h.densities.allowed.len(),
        "operators_count": h.operators.len(),
        "worlds_count": h.worlds.len(),
        "tensor_count": tensor_count,
        "payload_bytes": ukj.container.payload_len,
        "checks": {
            "magic": true,
            "version": true,
            "header_json": true,
            "header_sha256": true,
            "operators": true,
            "densities": true,
            "trailer": true,
            "payload_sha256": deep,
        },
        "message": if ok { "contenedor UKJ válido" } else { "el .subs no es válido" },
    });
    let (worlds, worlds_ok) = check_worlds(h);
    report["worlds"] = Value::Array(worlds);
    report["checks"]["worlds"] = Value::Bool(worlds_ok);
    report["tensors"] = serde_json::to_value(&h.tensors).unwrap_or(Value::Null);
    let arch = match &h.architecture {
        Some(m) => crate::arch::report(m),
        None => serde_json::json!({
            "present": false,
            "budget": "desconocido",
            "consistent": true,
        }),
    };
    let arch_ok = arch
        .get("consistent")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    report["architecture"] = arch;
    report["checks"]["architecture"] = Value::Bool(arch_ok);
    if !worlds_ok {
        report["message"] = Value::String("las taxonomías embebidas no son válidas".into());
    } else if !arch_ok {
        report["message"] =
            Value::String("el manifiesto de arquitectura no cuadra con el modelo".into());
    }
    if let Some(s) = subs {
        report["subs"] = serde_json::to_value(s).unwrap_or(Value::Null);
    }
    report
}
pub fn verify_report(ukj: &UkjFile, deep: bool, subs: Option<&SubsStatus>) -> Value {
    let h = &ukj.header;
    let total_parts = h.partes.unwrap_or(1);
    let (tensor_count, route_count) = if total_parts > 1 {
        match crate::reader::discover_part_paths(ukj.path(), total_parts) {
            Ok(paths) => {
                let mut tensor_names: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                let mut route_ids: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                let mut ok_all = true;
                for p in paths {
                    match UkjFile::open(&p, false, false) {
                        Ok(part) => {
                            for t in &part.header.tensors {
                                tensor_names.insert(t.name.clone());
                            }
                            for r in &part.header.routes {
                                route_ids.insert(r.id.clone());
                            }
                        }
                        Err(_) => {
                            ok_all = false;
                        }
                    }
                }
                if ok_all {
                    (tensor_names.len(), route_ids.len())
                } else {
                    (h.tensors.len(), h.routes.len())
                }
            }
            Err(_) => (h.tensors.len(), h.routes.len()),
        }
    } else {
        (h.tensors.len(), h.routes.len())
    };

    let ok_subs = subs.map(|s| s.ok).unwrap_or(true);
    let (_, ok_worlds) = check_worlds(h);
    let ok_arch = h
        .architecture
        .as_ref()
        .map(|m| crate::arch::validate(m).is_ok())
        .unwrap_or(true);
    let ok = ok_subs && ok_worlds && ok_arch;
    json!({
        "ok": ok,
        "file": ukj.path().display().to_string(),
        "model_id": h.model.id,
        "tensor_count": tensor_count,
        "route_count": route_count,
        "payload_bytes": ukj.container.payload_len,
        "checks": {
            "magic": true,
            "version": true,
            "header_json": true,
            "header_sha256": true,
            "trailer": true,
            "payload_sha256": deep,
            "subs": ok_subs,
            "worlds": ok_worlds,
            "architecture": ok_arch,
        },
        "message": if ok {
            "UKJ válido"
        } else if !ok_worlds {
            "las taxonomías embebidas no son válidas"
        } else if !ok_arch {
            "el manifiesto de arquitectura no cuadra con el modelo"
        } else {
            "el .subs no es válido"
        },
    })
}

pub fn format_summary(report: &Value, show_tensors: bool) -> String {
    let mut out = String::new();
    let version = report.get("version").and_then(|v| v.as_u64()).unwrap_or(0);
    let model = report
        .get("model_id")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    let quant = report
        .get("quantization")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    let tensors = report
        .get("tensor_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let params = report
        .get("parameter_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    out.push_str(&format!(
        "UKJ v{version} · {model} · {quant} · {tensors} tensores · {params} parámetros\n"
    ));
    if let Some(n) = report.get("worlds_count").and_then(|v| v.as_u64()) {
        if n > 0 {
            let ids: Vec<String> = report
                .get("worlds")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .map(|w| {
                            format!(
                                "{} ({})",
                                w.get("id").and_then(|v| v.as_str()).unwrap_or("?"),
                                w.get("architecture")
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("?")
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            out.push_str(&format!("mundos embebidos: {n} · {}\n", ids.join(", ")));
        }
    }
    match report.get("architecture") {
        Some(a) if a.get("present").and_then(|v| v.as_bool()).unwrap_or(false) => {
            let kind = a.get("kind").and_then(|v| v.as_str()).unwrap_or("?");
            let hidden = a.get("hidden").and_then(|v| v.as_u64()).unwrap_or(0);
            let layers = a.get("layers").and_then(|v| v.as_u64()).unwrap_or(0);
            let heads = a.get("heads").and_then(|v| v.as_u64()).unwrap_or(0);
            let kv = a.get("kv_heads").and_then(|v| v.as_u64()).unwrap_or(0);
            let dim = a.get("head_dim").and_then(|v| v.as_u64()).unwrap_or(0);
            let declared = a
                .get("declared_bytes_per_token")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let computed = a
                .get("computed_bytes_per_token")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let consistent = a
                .get("consistent")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            out.push_str(&format!(
                "arquitectura: {kind} · {hidden} dim · {layers} capas · GQA {heads}/{kv}x{dim} · activos {} por token · declarado {}\n",
                fmt_bytes(computed),
                fmt_bytes(declared),
            ));
            if !consistent {
                let why = a
                    .get("error")
                    .and_then(|v| v.as_str())
                    .unwrap_or("el cálculo no coincide con lo declarado");
                out.push_str(&format!("manifiesto: INVÁLIDO · {why}\n"));
            }
        }
        Some(_) => {
            out.push_str("arquitectura: sin manifiesto (presupuesto desconocido)\n");
        }
        None => {}
    }
    let payload = report
        .get("payload_bytes")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let sha = report
        .get("payload_sha256")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    out.push_str(&format!("payload {} · sha256 {sha}\n", fmt_bytes(payload)));
    if let Some(partes) = report.get("partes").and_then(|v| v.as_u64()) {
        if partes > 1 {
            let parte = report.get("parte").and_then(|v| v.as_u64()).unwrap_or(0);
            out.push_str(&format!("parte {parte}/{partes} (sharding v2)\n"));
        }
    }
    let routes = report
        .get("route_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let density = report
        .get("default_density")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    let nsubs = report
        .get("subparameter_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let ops = report
        .get("operators")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    out.push_str(&format!(
        "rutas: {routes} · operadores: {ops} · densidad: {density} · subparámetros: {nsubs}\n"
    ));
    let deep = report
        .get("checks")
        .and_then(|c| c.get("payload_sha256"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let arch_check = report
        .get("checks")
        .and_then(|c| c.get("architecture"))
        .and_then(|v| v.as_bool());
    let arch_label = match arch_check {
        Some(true) => {
            if report
                .get("architecture")
                .and_then(|a| a.get("present"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                "OK"
            } else {
                "ausente"
            }
        }
        Some(false) => "INVÁLIDA",
        None => "?",
    };
    out.push_str(&format!(
        "checks: cabecera OK · trailer OK · payload {} · arquitectura {}\n",
        if deep { "OK" } else { "omitido" },
        arch_label
    ));

    if show_tensors {
        if let Some(list) = report.get("tensors").and_then(|t| t.as_array()) {
            out.push_str(&format!(
                "\n{:<44} {:<6} {:<22} {:>12} {:>5} {:<12} densidad\n",
                "tensor", "tipo", "dims", "bytes", "subs", "ruta"
            ));
            for t in list {
                let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("?");
                let ty = t.get("type").and_then(|v| v.as_str()).unwrap_or("?");
                let dims = t
                    .get("dims")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_u64())
                            .map(|v| v.to_string())
                            .collect::<Vec<_>>()
                            .join("x")
                    })
                    .unwrap_or_default();
                let nbytes = t.get("nbytes").and_then(|v| v.as_u64()).unwrap_or(0);
                let nsubs = t
                    .get("subs")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
                    .unwrap_or(0);
                let route = t.get("route").and_then(|v| v.as_str()).unwrap_or("");
                let density = t.get("density").and_then(|v| v.as_str()).unwrap_or("");
                out.push_str(&format!(
                    "{:<44} {:<6} {:<22} {:>12} {:>5} {:<12} {}\n",
                    truncate(name, 44),
                    ty,
                    truncate(&dims, 22),
                    nbytes,
                    nsubs,
                    truncate(route, 12),
                    density
                ));
            }
        }
    }

    if let Some(subs) = report.get("subs").filter(|v| v.is_object()) {
        let status = subs.get("status").and_then(|v| v.as_str()).unwrap_or("?");
        let path = subs.get("path").and_then(|v| v.as_str()).unwrap_or("");
        out.push_str(&format!("\n.subs: {status} · {path}\n"));
        if let Some(msg) = subs.get("message").and_then(|v| v.as_str()) {
            out.push_str(&format!("  {msg}\n"));
        }
    }
    out
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n.saturating_sub(1)).collect::<String>() + "…"
    }
}
