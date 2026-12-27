//! **Multi-Node Google Drive Sync via `.env` (`cloud_drive.rs`)**
//!
//! Enables up to 4+ PCs to study independent topics (`Art`, `Code`, `Hardware`, etc.)
//! simultaneously against one shared Google Drive folder without write collisions:
//! - Each PC writes EXCLUSIVELY to `shards/<DOTO_NODE_ID>.jsonl`.
//! - On startup and periodically, each PC pulls all peer `shards/*.jsonl` from Drive
//!   and deterministically merges them into its local `CausalGraph`.
//! - Uses OAuth 2.0 Desktop (`127.0.0.1` loopback once, then automatic `refresh_token`
//!   persisted in `runtime/drive_token.json`).
//! - Operates seamlessly 100% locally whenever `.env` is unconfigured or offline.

use crate::core::logger;
use crate::core::mind::{CausalGraph, ShardMergeReport};
use crate::knowledge::write_json_atomic;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use url::Url;

pub const DEFAULT_TOKEN_PATH: &str = "runtime/drive_token.json";
pub const DEFAULT_LOCAL_SHARDS_DIR: &str = "knowledge/shards";
const GOOGLE_AUTH_URL: &str = "https://accounts.google.com/o/oauth2/v2/auth";
const GOOGLE_TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
const GOOGLE_DRIVE_FILES_URL: &str = "https://www.googleapis.com/drive/v3/files";
const GOOGLE_DRIVE_UPLOAD_URL: &str = "https://www.googleapis.com/upload/drive/v3/files";
const DRIVE_SCOPE: &str = "https://www.googleapis.com/auth/drive";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriveConfig {
    pub client_id: String,
    pub client_secret: String,
    pub folder_id: String,
    pub node_id: String,
    pub token_path: PathBuf,
    pub local_shards_dir: PathBuf,
}

impl DriveConfig {
    pub fn is_configured(&self) -> bool {
        !is_placeholder(&self.client_id)
            && !is_placeholder(&self.client_secret)
            && !is_placeholder(&self.folder_id)
    }

    pub fn own_shard_filename(&self) -> String {
        format!("{}.jsonl", sanitize_node_id(&self.node_id))
    }

    pub fn own_local_shard_path(&self) -> PathBuf {
        self.local_shards_dir.join(self.own_shard_filename())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriveToken {
    pub access_token: String,
    pub refresh_token: String,
    pub expires_at_epoch: u64,
}

impl DriveToken {
    pub fn is_expired(&self) -> bool {
        now_epoch().saturating_add(60) >= self.expires_at_epoch
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SyncMode {
    LocalOnly,
    DriveNeedsLogin,
    DriveSynced,
    DriveOfflineFallback,
}

#[derive(Debug, Clone)]
pub struct DriveSyncSummary {
    pub mode: SyncMode,
    pub node_id: String,
    pub local_shard_path: PathBuf,
    pub merged_shards: usize,
    pub merge_report: ShardMergeReport,
    pub pushed_remote: bool,
    pub note: String,
}

/// Loads Drive configuration from `.env` (if present) overlaid with process environment variables.
/// Supports both `DOTO_DRIVE_URI=...` and standard `DOTO_DRIVE_CLIENT_ID` / `CLIENT_SECRET` / `FOLDER_ID` / `NODE_ID`.
pub fn load_drive_config(env_file: &Path) -> DriveConfig {
    let mut vars = parse_dotenv_file(env_file);
    for key in [
        "DOTO_DRIVE_URI",
        "DOTO_DRIVE_CLIENT_ID",
        "DOTO_DRIVE_CLIENT_SECRET",
        "DOTO_DRIVE_FOLDER_ID",
        "DOTO_NODE_ID",
        "DOTO_DRIVE_TOKEN_PATH",
    ] {
        if let Ok(val) = env::var(key) {
            if !val.trim().is_empty() {
                vars.insert(key.to_string(), val);
            }
        }
    }
    config_from_map(&vars, PathBuf::from(DEFAULT_TOKEN_PATH), PathBuf::from(DEFAULT_LOCAL_SHARDS_DIR))
}

/// Pure config builder from a key-value map (ideal for unit tests without touching real `.env`).
pub fn config_from_map(
    vars: &BTreeMap<String, String>,
    default_token_path: PathBuf,
    local_shards_dir: PathBuf,
) -> DriveConfig {
    let mut client_id = String::new();
    let mut client_secret = String::new();
    let mut folder_id = String::new();
    let mut node_id = default_node_id();

    if let Some(uri) = vars.get("DOTO_DRIVE_URI").filter(|s| !s.trim().is_empty()) {
        if let Ok(parsed) = parse_drive_uri(uri) {
            client_id = parsed.0;
            client_secret = parsed.1;
            folder_id = parsed.2;
            if let Some(n) = parsed.3 {
                node_id = n;
            }
        }
    }

    if let Some(v) = vars.get("DOTO_DRIVE_CLIENT_ID").filter(|s| !s.trim().is_empty()) {
        client_id = v.trim().to_string();
    }
    if let Some(v) = vars.get("DOTO_DRIVE_CLIENT_SECRET").filter(|s| !s.trim().is_empty()) {
        client_secret = v.trim().to_string();
    }
    if let Some(v) = vars.get("DOTO_DRIVE_FOLDER_ID").filter(|s| !s.trim().is_empty()) {
        folder_id = v.trim().to_string();
    }
    if let Some(v) = vars.get("DOTO_NODE_ID").filter(|s| !s.trim().is_empty()) {
        node_id = v.trim().to_string();
    }

    let token_path = vars
        .get("DOTO_DRIVE_TOKEN_PATH")
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or(default_token_path);

    DriveConfig {
        client_id,
        client_secret,
        folder_id,
        node_id: sanitize_node_id(&node_id),
        token_path,
        local_shards_dir,
    }
}

/// Parses `.env` content supporting `#` comments, `export KEY=VALUE`, and single/double quotes.
pub fn parse_dotenv_str(raw: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let body = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        let Some((k, v)) = body.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let mut val = v.trim().to_string();
        if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
        {
            val = val[1..val.len() - 1].to_string();
        }
        map.insert(key.to_string(), val);
    }
    map
}

pub fn parse_dotenv_file(path: &Path) -> BTreeMap<String, String> {
    match fs::read_to_string(path) {
        Ok(raw) => parse_dotenv_str(&raw),
        Err(_) => BTreeMap::new(),
    }
}

/// Parses a compact `DOTO_DRIVE_URI`:
/// - `doto-drive://<client_id>:<client_secret>@<folder_id>?node=<node_id>`
/// - `doto-drive://sync?client_id=...&client_secret=...&folder_id=...&node=<node_id>`
pub fn parse_drive_uri(uri: &str) -> Result<(String, String, String, Option<String>), String> {
    let parsed = Url::parse(uri.trim()).map_err(|e| format!("DOTO_DRIVE_URI invalida: {e}"))?;
    let mut client_id = percent_decode_basic(parsed.username());
    let mut client_secret = parsed
        .password()
        .map(percent_decode_basic)
        .unwrap_or_default();
    let mut folder_id = parsed
        .host_str()
        .filter(|h| !h.eq_ignore_ascii_case("sync"))
        .unwrap_or_default()
        .to_string();
    let mut node_id: Option<String> = None;

    for (k, v) in parsed.query_pairs() {
        match k.as_ref() {
            "client_id" if !v.is_empty() => client_id = v.into_owned(),
            "client_secret" if !v.is_empty() => client_secret = v.into_owned(),
            "folder_id" | "folder" if !v.is_empty() => folder_id = v.into_owned(),
            "node" | "node_id" if !v.is_empty() => node_id = Some(v.into_owned()),
            _ => {}
        }
    }

    if client_id.is_empty() || client_secret.is_empty() || folder_id.is_empty() {
        return Err(
            "DOTO_DRIVE_URI debe contener client_id, client_secret y folder_id".to_string(),
        );
    }
    Ok((client_id, client_secret, folder_id, node_id))
}

/// Merges ALL `*.jsonl` shards from a directory deterministically (sorted by filename)
/// into `graph` without conflicts or duplicate concept records.
pub fn merge_shard_directory(
    shards_dir: &Path,
    graph: &mut CausalGraph,
) -> Result<(usize, ShardMergeReport), String> {
    if !shards_dir.is_dir() {
        return Ok((0, ShardMergeReport::default()));
    }
    let mut shard_files: Vec<PathBuf> = fs::read_dir(shards_dir)
        .map_err(|e| format!("No se pudo leer '{}': {e}", shards_dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("jsonl"))
                    .unwrap_or(false)
        })
        .collect();
    shard_files.sort();

    let mut total = ShardMergeReport::default();
    for path in &shard_files {
        let rep = graph.load_and_merge_file(path)?;
        total.inserted += rep.inserted;
        total.updated += rep.updated;
        total.skipped_duplicates += rep.skipped_duplicates;
        total.malformed_lines += rep.malformed_lines;
    }
    Ok((shard_files.len(), total))
}

pub struct DriveSyncClient {
    pub config: DriveConfig,
    http: reqwest::blocking::Client,
}

impl DriveSyncClient {
    pub fn new(config: DriveConfig) -> Result<Self, String> {
        let http = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(30))
            .connect_timeout(Duration::from_secs(10))
            .user_agent("Doto-Core-v3.5-DriveSync/1.0")
            .build()
            .map_err(|e| format!("Error iniciando cliente Drive HTTP: {e}"))?;
        Ok(Self { config, http })
    }

    pub fn from_default_env() -> Result<Self, String> {
        Self::new(load_drive_config(Path::new(".env")))
    }

    /// Runs interactive Desktop OAuth 2.0 loopback flow ONCE in the user's browser and saves
    /// `runtime/drive_token.json` with the reusable `refresh_token`.
    pub fn interactive_oauth_login(&self) -> Result<DriveToken, String> {
        if !self.config.is_configured() {
            return Err(
                "Google Drive no esta configurado en .env (define DOTO_DRIVE_URI o DOTO_DRIVE_CLIENT_ID / CLIENT_SECRET / FOLDER_ID)."
                    .to_string(),
            );
        }

        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("No se pudo abrir puerto loopback OAuth: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("No se pudo consultar puerto local: {e}"))?
            .port();
        let redirect_uri = format!("http://127.0.0.1:{port}/callback");
        let auth_url = build_oauth_authorize_url(&self.config.client_id, &redirect_uri)?;

        println!("Abriendo navegador para autorizar Google Drive (una sola vez)...");
        println!("URL completa de autorizacion (copia manualmente si hace falta):\n  {auth_url}");
        let _ = std::io::stdout().flush();
        open_url_in_browser(&auth_url);

        let (mut stream, _) = listener
            .accept()
            .map_err(|e| format!("Error esperando callback OAuth en {redirect_uri}: {e}"))?;
        let mut req_buf = [0u8; 4096];
        let n = stream
            .read(&mut req_buf)
            .map_err(|e| format!("Error leyendo callback OAuth: {e}"))?;
        let req_str = String::from_utf8_lossy(&req_buf[..n]);
        let code = extract_oauth_code_from_http(&req_str)?;

        let html = "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nConnection: close\r\n\r\n<html><body style='font-family:sans-serif;padding:24px'><h2>Doto conectado a Google Drive</h2><p>Ya puedes cerrar esta ventana y volver a la consola.</p></body></html>";
        let _ = stream.write_all(html.as_bytes());
        let _ = stream.flush();

        let token = self.exchange_code_for_token(&code, &redirect_uri)?;
        write_json_atomic(&self.config.token_path, &token)?;
        logger::log_info(
            "cloud_drive",
            &format!("OAuth 2.0 completado y guardado en {}", self.config.token_path.display()),
        );
        Ok(token)
    }

    /// Saves this PC's own shard locally, merges all local peer shards, and if Google Drive
    /// is configured and authorized, pulls peer shards from Drive `shards/` and pushes ONLY
    /// this PC's `<node_id>.jsonl` shard.
    pub fn sync_bidirectional(&self, graph: &mut CausalGraph) -> Result<DriveSyncSummary, String> {
        fs::create_dir_all(&self.config.local_shards_dir).map_err(|e| {
            format!(
                "No se pudo crear carpeta local de shards '{}': {e}",
                self.config.local_shards_dir.display()
            )
        })?;

        let own_path = self.config.own_local_shard_path();
        graph.save_jsonl_atomic(&own_path, Some(&self.config.node_id))?;

        let (mut merged_shards, mut merge_report) =
            merge_shard_directory(&self.config.local_shards_dir, graph)?;

        if !self.config.is_configured() {
            return Ok(DriveSyncSummary {
                mode: SyncMode::LocalOnly,
                node_id: self.config.node_id.clone(),
                local_shard_path: own_path,
                merged_shards,
                merge_report,
                pushed_remote: false,
                note: "Modo local activo (.env sin credenciales de Google Drive)".to_string(),
            });
        }

        let Some(token) = self.load_or_refresh_token()? else {
            return Ok(DriveSyncSummary {
                mode: SyncMode::DriveNeedsLogin,
                node_id: self.config.node_id.clone(),
                local_shard_path: own_path,
                merged_shards,
                merge_report,
                pushed_remote: false,
                note: "Credenciales detectadas: ejecuta 'drive login' una vez para autorizar OAuth."
                    .to_string(),
            });
        };

        // Remote pull + push with graceful offline fallback
        match self.sync_remote_with_token(&token.access_token, graph, &own_path) {
            Ok((remote_count, remote_rep)) => {
                merged_shards = merged_shards.max(remote_count);
                merge_report.inserted += remote_rep.inserted;
                merge_report.updated += remote_rep.updated;
                merge_report.skipped_duplicates += remote_rep.skipped_duplicates;
                Ok(DriveSyncSummary {
                    mode: SyncMode::DriveSynced,
                    node_id: self.config.node_id.clone(),
                    local_shard_path: own_path,
                    merged_shards,
                    merge_report,
                    pushed_remote: true,
                    note: format!(
                        "Drive sincronizado (shard '{}', {} shards remotos fusionados)",
                        self.config.own_shard_filename(),
                        remote_count
                    ),
                })
            }
            Err(err) => {
                logger::log_warn(
                    "cloud_drive",
                    &format!("Sin conexion o error Drive ({err}) -> operando en modo local"),
                );
                Ok(DriveSyncSummary {
                    mode: SyncMode::DriveOfflineFallback,
                    node_id: self.config.node_id.clone(),
                    local_shard_path: own_path,
                    merged_shards,
                    merge_report,
                    pushed_remote: false,
                    note: format!("Offline/fallback local ({err})"),
                })
            }
        }
    }

    fn load_or_refresh_token(&self) -> Result<Option<DriveToken>, String> {
        if !self.config.token_path.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&self.config.token_path)
            .map_err(|e| format!("Error leyendo token '{}': {e}", self.config.token_path.display()))?;
        let token: DriveToken = serde_json::from_str(&raw)
            .map_err(|e| format!("Token Drive JSON invalido: {e}"))?;
        if !token.is_expired() {
            return Ok(Some(token));
        }

        // Refresh automatically without prompting the user
        match self.refresh_access_token(&token.refresh_token) {
            Ok(fresh) => {
                let _ = write_json_atomic(&self.config.token_path, &fresh);
                Ok(Some(fresh))
            }
            Err(e) => {
                logger::log_warn("cloud_drive", &format!("No se pudo renovar token Drive: {e}"));
                Ok(Some(token))
            }
        }
    }

    fn exchange_code_for_token(&self, code: &str, redirect_uri: &str) -> Result<DriveToken, String> {
        let resp = self
            .http
            .post(GOOGLE_TOKEN_URL)
            .form(&[
                ("code", code),
                ("client_id", self.config.client_id.as_str()),
                ("client_secret", self.config.client_secret.as_str()),
                ("redirect_uri", redirect_uri),
                ("grant_type", "authorization_code"),
            ])
            .send()
            .map_err(|e| format!("Error solicitando token OAuth: {e}"))?;
        let val: Value = resp
            .json()
            .map_err(|e| format!("Respuesta OAuth invalida: {e}"))?;
        let access_token = val["access_token"]
            .as_str()
            .ok_or_else(|| format!("Falta access_token en respuesta OAuth: {val}"))?
            .to_string();
        let refresh_token = val["refresh_token"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        let expires_in = val["expires_in"].as_u64().unwrap_or(3600);
        Ok(DriveToken {
            access_token,
            refresh_token,
            expires_at_epoch: now_epoch().saturating_add(expires_in),
        })
    }

    fn refresh_access_token(&self, refresh_token: &str) -> Result<DriveToken, String> {
        let resp = self
            .http
            .post(GOOGLE_TOKEN_URL)
            .form(&[
                ("client_id", self.config.client_id.as_str()),
                ("client_secret", self.config.client_secret.as_str()),
                ("refresh_token", refresh_token),
                ("grant_type", "refresh_token"),
            ])
            .send()
            .map_err(|e| format!("Error renovando access_token: {e}"))?;
        let val: Value = resp
            .json()
            .map_err(|e| format!("Respuesta refresh OAuth invalida: {e}"))?;
        let access_token = val["access_token"]
            .as_str()
            .ok_or_else(|| "Refresh OAuth no devolvio access_token".to_string())?
            .to_string();
        let expires_in = val["expires_in"].as_u64().unwrap_or(3600);
        Ok(DriveToken {
            access_token,
            refresh_token: refresh_token.to_string(),
            expires_at_epoch: now_epoch().saturating_add(expires_in),
        })
    }

    fn sync_remote_with_token(
        &self,
        access_token: &str,
        graph: &mut CausalGraph,
        own_local_path: &Path,
    ) -> Result<(usize, ShardMergeReport), String> {
        let shards_folder_id = self.ensure_remote_shards_folder(access_token)?;
        let remote_files = self.list_remote_jsonl_shards(access_token, &shards_folder_id)?;

        // 1. Pull all peer shards and merge into local CausalGraph
        let mut pull_report = ShardMergeReport::default();
        let own_filename = self.config.own_shard_filename();
        let mut own_remote_id: Option<String> = None;

        for (file_id, name) in &remote_files {
            if name.eq_ignore_ascii_case(&own_filename) {
                own_remote_id = Some(file_id.clone());
                continue;
            }
            if let Ok(content) = self.download_remote_file(access_token, file_id) {
                let cache_path = self.config.local_shards_dir.join(name);
                let _ = fs::write(&cache_path, content.as_bytes());
                let rep = graph.merge_jsonl_str(&content);
                pull_report.inserted += rep.inserted;
                pull_report.updated += rep.updated;
                pull_report.skipped_duplicates += rep.skipped_duplicates;
            }
        }

        // 2. Push ONLY this PC's own shard `<DOTO_NODE_ID>.jsonl`
        let own_payload = fs::read_to_string(own_local_path).unwrap_or_default();
        self.upload_own_shard(
            access_token,
            &shards_folder_id,
            own_remote_id.as_deref(),
            &own_filename,
            &own_payload,
        )?;

        Ok((remote_files.len(), pull_report))
    }

    fn ensure_remote_shards_folder(&self, access_token: &str) -> Result<String, String> {
        let q = format!(
            "name='shards' and mimeType='application/vnd.google-apps.folder' and '{}' in parents and trashed=false",
            self.config.folder_id.replace('\'', "")
        );
        let resp = self
            .http
            .get(GOOGLE_DRIVE_FILES_URL)
            .bearer_auth(access_token)
            .query(&[("q", q.as_str()), ("fields", "files(id,name)")])
            .send()
            .map_err(|e| format!("Error listando carpeta shards en Drive: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {} listando shards en Drive", resp.status()));
        }
        let val: Value = resp.json().map_err(|e| e.to_string())?;
        if let Some(id) = val["files"]
            .as_array()
            .and_then(|arr| arr.first())
            .and_then(|f| f["id"].as_str())
        {
            return Ok(id.to_string());
        }

        // Create `shards` subfolder inside DOTO_DRIVE_FOLDER_ID
        let meta = json!({
            "name": "shards",
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [self.config.folder_id]
        });
        let created = self
            .http
            .post(GOOGLE_DRIVE_FILES_URL)
            .bearer_auth(access_token)
            .json(&meta)
            .send()
            .map_err(|e| format!("Error creando carpeta shards en Drive: {e}"))?;
        let cval: Value = created.json().map_err(|e| e.to_string())?;
        cval["id"]
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| "Google Drive no devolvio id al crear carpeta shards".to_string())
    }

    fn list_remote_jsonl_shards(
        &self,
        access_token: &str,
        shards_folder_id: &str,
    ) -> Result<Vec<(String, String)>, String> {
        let q = format!(
            "'{}' in parents and trashed=false",
            shards_folder_id.replace('\'', "")
        );
        let resp = self
            .http
            .get(GOOGLE_DRIVE_FILES_URL)
            .bearer_auth(access_token)
            .query(&[("q", q.as_str()), ("fields", "files(id,name)"), ("pageSize", "100")])
            .send()
            .map_err(|e| format!("Error listando shards remotos: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {} listando archivos de shards", resp.status()));
        }
        let val: Value = resp.json().map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        if let Some(arr) = val["files"].as_array() {
            for item in arr {
                if let (Some(id), Some(name)) = (item["id"].as_str(), item["name"].as_str()) {
                    if name.to_ascii_lowercase().ends_with(".jsonl") {
                        out.push((id.to_string(), name.to_string()));
                    }
                }
            }
        }
        Ok(out)
    }

    fn download_remote_file(&self, access_token: &str, file_id: &str) -> Result<String, String> {
        let url = format!("{GOOGLE_DRIVE_FILES_URL}/{file_id}?alt=media");
        let resp = self
            .http
            .get(&url)
            .bearer_auth(access_token)
            .send()
            .map_err(|e| format!("Error descargando shard {file_id}: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {} descargando shard {file_id}", resp.status()));
        }
        resp.text().map_err(|e| e.to_string())
    }

    fn upload_own_shard(
        &self,
        access_token: &str,
        shards_folder_id: &str,
        existing_file_id: Option<&str>,
        filename: &str,
        payload: &str,
    ) -> Result<(), String> {
        if let Some(fid) = existing_file_id {
            let url = format!("{GOOGLE_DRIVE_UPLOAD_URL}/{fid}?uploadType=media");
            let resp = self
                .http
                .patch(&url)
                .bearer_auth(access_token)
                .header("Content-Type", "application/x-ndjson")
                .body(payload.to_string())
                .send()
                .map_err(|e| format!("Error actualizando shard propio en Drive: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("HTTP {} actualizando shard '{filename}'", resp.status()));
            }
            return Ok(());
        }

        // Multipart create metadata + JSONL body
        let boundary = "doto_v35_shard_boundary";
        let meta = json!({
            "name": filename,
            "parents": [shards_folder_id],
            "mimeType": "application/x-ndjson"
        });
        let body = format!(
            "--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{meta}\r\n--{boundary}\r\nContent-Type: application/x-ndjson\r\n\r\n{payload}\r\n--{boundary}--\r\n"
        );
        let url = format!("{GOOGLE_DRIVE_UPLOAD_URL}?uploadType=multipart");
        let resp = self
            .http
            .post(&url)
            .bearer_auth(access_token)
            .header(
                "Content-Type",
                format!("multipart/related; boundary={boundary}"),
            )
            .body(body)
            .send()
            .map_err(|e| format!("Error subiendo shard '{filename}' a Drive: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {} subiendo shard '{filename}'", resp.status()));
        }
        Ok(())
    }
}

fn extract_oauth_code_from_http(req: &str) -> Result<String, String> {
    let first_line = req.lines().next().unwrap_or_default();
    let path = first_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| "Callback HTTP OAuth mal formado".to_string())?;
    let fake_url = Url::parse(&format!("http://127.0.0.1{path}"))
        .map_err(|e| format!("URL callback OAuth invalida: {e}"))?;
    for (k, v) in fake_url.query_pairs() {
        if k == "code" && !v.is_empty() {
            return Ok(v.into_owned());
        }
    }
    Err("Google OAuth no devolvio parametro 'code'".to_string())
}

/// Builds a properly URL-encoded Google OAuth 2.0 authorization URL with all required parameters.
pub fn build_oauth_authorize_url(client_id: &str, redirect_uri: &str) -> Result<String, String> {
    let cid = client_id.trim();
    let ruri = redirect_uri.trim();
    if cid.is_empty() {
        return Err("client_id vacio al construir URL OAuth".to_string());
    }
    if ruri.is_empty() {
        return Err("redirect_uri vacio al construir URL OAuth".to_string());
    }

    let mut auth_url = Url::parse(GOOGLE_AUTH_URL).map_err(|e| e.to_string())?;
    auth_url
        .query_pairs_mut()
        .append_pair("client_id", cid)
        .append_pair("redirect_uri", ruri)
        .append_pair("response_type", "code")
        .append_pair("scope", DRIVE_SCOPE)
        .append_pair("access_type", "offline")
        .append_pair("prompt", "consent");
    Ok(auth_url.into())
}

fn open_url_in_browser(url: &str) {
    #[cfg(windows)]
    {
        // IMPORTANT: NEVER pass URLs containing `&` to `cmd /C start`, because cmd.exe splits
        // on `&` and truncates OAuth query parameters (causing Google 400 missing response_type).
        // `rundll32 url.dll,FileProtocolHandler <url>` passes the exact argument directly without cmd parsing.
        let launched = Command::new("rundll32")
            .args(["url.dll,FileProtocolHandler", url])
            .spawn()
            .is_ok();
        if !launched {
            let escaped = url.replace('\'', "''");
            let ps_cmd = format!("Start-Process -FilePath '{escaped}'");
            let _ = Command::new("powershell")
                .args(["-NoProfile", "-Command", &ps_cmd])
                .spawn();
        }
    }
}

fn is_placeholder(v: &str) -> bool {
    let t = v.trim().to_ascii_lowercase();
    t.is_empty()
        || t.starts_with("tu_")
        || t.starts_with("id_carpeta")
        || t.contains("placeholder")
        || t.contains("aqui")
}

fn default_node_id() -> String {
    env::var("COMPUTERNAME")
        .or_else(|_| env::var("HOSTNAME"))
        .map(|h| format!("pc_{}", sanitize_node_id(&h)))
        .unwrap_or_else(|_| "pc_local".to_string())
}

pub fn sanitize_node_id(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_whitespace() {
            out.push('_');
        }
    }
    if out.is_empty() {
        "pc_local".to_string()
    } else {
        out
    }
}

fn percent_decode_basic(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex_str, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::mind::ConceptNode;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("doto_drive_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_dotenv_and_doto_drive_uri_cleanly() {
        let dotenv = r#"
# Comentario
DOTO_DRIVE_URI="doto-drive://myclient.apps.googleusercontent.com:GOCSPX-secret99@1FolderXYZ?node=pc_laptop_art"
"#;
        let map = parse_dotenv_str(dotenv);
        let cfg = config_from_map(
            &map,
            PathBuf::from("runtime/drive_token.json"),
            PathBuf::from("knowledge/shards"),
        );
        assert!(cfg.is_configured());
        assert_eq!(cfg.client_id, "myclient.apps.googleusercontent.com");
        assert_eq!(cfg.client_secret, "GOCSPX-secret99");
        assert_eq!(cfg.folder_id, "1FolderXYZ");
        assert_eq!(cfg.node_id, "pc_laptop_art");
        assert_eq!(cfg.own_shard_filename(), "pc_laptop_art.jsonl");

        // Standard variable fallback
        let dotenv_std = r#"
DOTO_DRIVE_CLIENT_ID=std_client_id
DOTO_DRIVE_CLIENT_SECRET=std_secret
DOTO_DRIVE_FOLDER_ID=std_folder
DOTO_NODE_ID=PC Amigo Code
"#;
        let map2 = parse_dotenv_str(dotenv_std);
        let cfg2 = config_from_map(
            &map2,
            PathBuf::from("runtime/drive_token.json"),
            PathBuf::from("knowledge/shards"),
        );
        assert!(cfg2.is_configured());
        assert_eq!(cfg2.node_id, "pc_amigo_code");
    }

    #[test]
    fn merges_four_pc_shards_deterministically_without_conflicts_or_duplicates() {
        let dir = unique_temp_dir("four_pcs");

        // 4 separate PCs studying distinct topics + 1 shared overlapping concept
        let mut g1 = CausalGraph::new();
        g1.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "procesador",
            "ipc_check",
            vec!["medir IPC".into()],
            "comparar rendimiento por ciclo",
            "vid_1",
            "pc_1",
        ));
        let shared_id = g1.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "vram_budget",
            vec!["limitar VRAM < 2GB".into()],
            "evitar OOM en RTX 3050",
            "vid_shared",
            "pc_1",
        ));
        g1.record_practice_outcome(&shared_id, true, "evidencia_pc1", None)
            .unwrap();
        g1.save_jsonl_atomic(&dir.join("pc_1.jsonl"), Some("pc_1"))
            .unwrap();

        let mut g2 = CausalGraph::new();
        g2.upsert_concept(ConceptNode::new_hypothesis(
            "rust",
            "ownership",
            "borrow_checker",
            vec!["pasar referencia inmutable".into()],
            "compila sin clonar",
            "vid_2",
            "pc_2",
        ));
        // Same shared concept verified on pc_2 too (should merge without duplicate!)
        let shared_id_2 = g2.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "vram_budget",
            vec!["limitar VRAM < 2GB".into()],
            "evitar OOM en RTX 3050",
            "vid_shared",
            "pc_2",
        ));
        g2.record_practice_outcome(&shared_id_2, true, "evidencia_pc2", None)
            .unwrap();
        g2.save_jsonl_atomic(&dir.join("pc_2.jsonl"), Some("pc_2"))
            .unwrap();

        let mut g3 = CausalGraph::new();
        g3.upsert_concept(ConceptNode::new_hypothesis(
            "anatomia humana",
            "craneo y rostro",
            "proporciones_ojos",
            vec!["ubicar ojos a 50% altura craneo".into()],
            "proporcion facial natural",
            "vid_3",
            "pc_3",
        ));
        g3.save_jsonl_atomic(&dir.join("pc_3.jsonl"), Some("pc_3"))
            .unwrap();

        let mut g4 = CausalGraph::new();
        g4.upsert_concept(ConceptNode::new_hypothesis(
            "blender",
            "topologia",
            "edge_loops_ojo",
            vec!["anillo continuo quads".into()],
            "deformacion limpia",
            "vid_4",
            "pc_4",
        ));
        g4.save_jsonl_atomic(&dir.join("pc_4.jsonl"), Some("pc_4"))
            .unwrap();

        let mut merged = CausalGraph::new();
        let (count, report) = merge_shard_directory(&dir, &mut merged).unwrap();
        assert_eq!(count, 4);
        assert_eq!(merged.len(), 5, "4 unique concepts + 1 deduplicated shared concept");
        assert_eq!(report.inserted, 5);
        assert_eq!(report.updated, 1);

        // Evidence from both pc_1 and pc_2 must be preserved without duplicates
        let shared = merged.nodes.get(&shared_id).unwrap();
        assert!(shared.measured_evidence.iter().any(|e| e.contains("evidencia_pc1")));
        assert!(shared.measured_evidence.iter().any(|e| e.contains("evidencia_pc2")));

        // Re-merging a second time must be 100% idempotent (0 new inserts)
        let (_, rep2) = merge_shard_directory(&dir, &mut merged).unwrap();
        assert_eq!(rep2.inserted, 0);
        assert_eq!(merged.len(), 5);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn builds_valid_encoded_google_oauth_authorize_url() {
        let url_str = build_oauth_authorize_url(
            "123456-test.apps.googleusercontent.com",
            "http://127.0.0.1:54321/callback",
        )
        .unwrap();

        assert!(url_str.starts_with("https://accounts.google.com/o/oauth2/v2/auth?"));
        assert!(url_str.contains("response_type=code"));
        assert!(url_str.contains("access_type=offline"));
        assert!(url_str.contains("prompt=consent"));
        assert!(url_str.contains("scope=https%3A%2F%2Fwww.googleapis.com%2Fauth%2Fdrive"));
        assert!(url_str.contains("redirect_uri=http%3A%2F%2F127.0.0.1%3A54321%2Fcallback"));

        let parsed = Url::parse(&url_str).unwrap();
        let params: BTreeMap<String, String> = parsed.query_pairs().into_owned().collect();
        assert_eq!(
            params.get("client_id").map(String::as_str),
            Some("123456-test.apps.googleusercontent.com")
        );
        assert_eq!(
            params.get("redirect_uri").map(String::as_str),
            Some("http://127.0.0.1:54321/callback")
        );
        assert_eq!(params.get("response_type").map(String::as_str), Some("code"));
        assert_eq!(
            params.get("scope").map(String::as_str),
            Some("https://www.googleapis.com/auth/drive")
        );
        assert_eq!(
            params.get("access_type").map(String::as_str),
            Some("offline")
        );
        assert_eq!(params.get("prompt").map(String::as_str), Some("consent"));
    }
}
