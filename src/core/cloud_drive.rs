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
use crate::core::mind::causal_graph::{
    count_jsonl_records_on_disk, count_jsonl_records_str, validate_jsonl_strict,
};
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
    /// Local primary graph or local shard contained corrupted JSONL; quarantined immutably and writes locked.
    LocalCorrupted,
    /// Boot hydration loaded local state (`local_loaded=true`), but Drive was unavailable
    /// (e.g. HTTP 503/network error); `remote_synced` remains `false` and destructive writes stay disabled.
    BootSyncIncomplete,
    /// A remote `.jsonl` shard in Drive contained corrupted/invalid JSON lines; push/overwrite aborted.
    RemoteCorrupted,
    /// One or more remote shard downloads/metadata reads failed; remote write/create aborted.
    PartialSync,
    /// Remote Drive query, listing, or upload failed; never declared as `DriveSynced`.
    SyncError,
    DriveOfflineFallback,
}

/// Abstract remote Google Drive v3 transport (real HTTP in production, mockable in unit tests).
pub trait RemoteDriveTransport {
    fn ensure_shards_folder(&self, parent_folder_id: &str) -> Result<String, String>;
    fn list_jsonl_shards(&self, shards_folder_id: &str) -> Result<Vec<(String, String)>, String>;
    fn download_file(&self, file_id: &str) -> Result<String, String>;
    fn update_file(&self, file_id: &str, filename: &str, payload: &str) -> Result<(), String>;
    fn create_file(
        &self,
        shards_folder_id: &str,
        filename: &str,
        payload: &str,
    ) -> Result<String, String>;
}

struct HttpDriveTransport<'a> {
    http: &'a reqwest::blocking::Client,
    access_token: &'a str,
}

impl<'a> RemoteDriveTransport for HttpDriveTransport<'a> {
    fn ensure_shards_folder(&self, parent_folder_id: &str) -> Result<String, String> {
        let q = format!(
            "name='shards' and mimeType='application/vnd.google-apps.folder' and '{}' in parents and trashed=false",
            parent_folder_id.replace('\'', "")
        );
        let resp = self
            .http
            .get(GOOGLE_DRIVE_FILES_URL)
            .bearer_auth(self.access_token)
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

        let meta = json!({
            "name": "shards",
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent_folder_id]
        });
        let created = self
            .http
            .post(GOOGLE_DRIVE_FILES_URL)
            .bearer_auth(self.access_token)
            .json(&meta)
            .send()
            .map_err(|e| format!("Error creando carpeta shards en Drive: {e}"))?;
        if !created.status().is_success() {
            return Err(format!(
                "HTTP {} creando carpeta shards en Drive",
                created.status()
            ));
        }
        let cval: Value = created.json().map_err(|e| e.to_string())?;
        cval["id"]
            .as_str()
            .map(|s| s.to_string())
            .ok_or_else(|| "Google Drive no devolvio id al crear carpeta shards".to_string())
    }

    fn list_jsonl_shards(&self, shards_folder_id: &str) -> Result<Vec<(String, String)>, String> {
        let q = format!(
            "'{}' in parents and trashed=false",
            shards_folder_id.replace('\'', "")
        );
        let resp = self
            .http
            .get(GOOGLE_DRIVE_FILES_URL)
            .bearer_auth(self.access_token)
            .query(&[
                ("q", q.as_str()),
                ("fields", "files(id,name)"),
                ("pageSize", "100"),
            ])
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

    fn download_file(&self, file_id: &str) -> Result<String, String> {
        let url = format!("{GOOGLE_DRIVE_FILES_URL}/{file_id}?alt=media");
        let resp = self
            .http
            .get(&url)
            .bearer_auth(self.access_token)
            .send()
            .map_err(|e| format!("Error descargando shard {file_id}: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {} descargando shard {file_id}", resp.status()));
        }
        resp.text().map_err(|e| e.to_string())
    }

    fn update_file(&self, file_id: &str, filename: &str, payload: &str) -> Result<(), String> {
        let url = format!("{GOOGLE_DRIVE_UPLOAD_URL}/{file_id}?uploadType=media");
        let resp = self
            .http
            .patch(&url)
            .bearer_auth(self.access_token)
            .header("Content-Type", "application/x-ndjson")
            .body(payload.to_string())
            .send()
            .map_err(|e| format!("Error actualizando shard propio en Drive: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "HTTP {} actualizando shard '{filename}'",
                resp.status()
            ));
        }
        Ok(())
    }

    fn create_file(
        &self,
        shards_folder_id: &str,
        filename: &str,
        payload: &str,
    ) -> Result<String, String> {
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
            .bearer_auth(self.access_token)
            .header(
                "Content-Type",
                format!("multipart/related; boundary={boundary}"),
            )
            .body(body)
            .send()
            .map_err(|e| format!("Error subiendo shard '{filename}' a Drive: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!(
                "HTTP {} subiendo shard '{filename}'",
                resp.status()
            ));
        }
        let val: Value = resp.json().unwrap_or_else(|_| json!({}));
        Ok(val["id"].as_str().unwrap_or_default().to_string())
    }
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
    merge_shard_directory_for_node(shards_dir, graph, None)
}

/// Authorship-preserving directory merge: keeps `local_node_id` intact whenever the local PC
/// authored or co-verified a shared concept while uniting `contributors` from every peer shard.
pub fn merge_shard_directory_for_node(
    shards_dir: &Path,
    graph: &mut CausalGraph,
    local_node_id: Option<&str>,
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
        let rep = graph.load_and_merge_file_for_node(path, local_node_id)?;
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

    /// **Strict 3-Step Boot Sequence (v3.5.3 Separated Local/Remote Hydration):**
    /// 1. Load & merge local memory (`primary_graph_path` + all `local_shards_dir/*.jsonl`) -> `local_loaded = true`.
    /// 2. If Google Drive is configured & authenticated, pull, strictly validate JSONL, and merge ALL remote shards.
    ///    - If Drive fails (HTTP 503/network/timeout/partial) or a remote shard is corrupted ->
    ///      `remote_synced` STAYS `false` (`graph.is_hydrated() == false`), NO destructive local/remote save is enabled,
    ///      and degraded state (`BootSyncIncomplete` / `RemoteCorrupted`) is logged to `logs/doto_v35.log`.
    /// 3. Mark `remote_synced = true` ONLY when Drive is unconfigured (local-only) OR remote pull completed with 0 errors
    ///    and 0 corrupted shards.
    pub fn hydrate_on_boot(
        &self,
        graph: &mut CausalGraph,
        primary_graph_path: &Path,
    ) -> Result<DriveSyncSummary, String> {
        if !self.config.is_configured() {
            return self.hydrate_on_boot_via_transport(None, graph, primary_graph_path);
        }
        let Some(token) = self.load_or_refresh_token()? else {
            return self.hydrate_on_boot_via_transport(None, graph, primary_graph_path);
        };
        let transport = HttpDriveTransport {
            http: &self.http,
            access_token: &token.access_token,
        };
        self.hydrate_on_boot_via_transport(Some(&transport), graph, primary_graph_path)
    }

    /// Hot-reconnect hydration executed immediately after `drive login`:
    /// Resets `remote_synced = false` FIRST so that if remote hydration fails (network error,
    /// HTTP 5xx, invalid token, or corrupted remote shard), destructive local writes and automatic
    /// push are immediately disabled (`graph.is_hydrated() == false`) until clean recovery!
    pub fn reconnect_after_login(
        &self,
        graph: &mut CausalGraph,
        primary_graph_path: &Path,
    ) -> Result<DriveSyncSummary, String> {
        graph.set_remote_synced(false);
        let token = match self.load_or_refresh_token() {
            Ok(Some(tok)) => tok,
            Ok(None) => {
                graph.ensure_local_read_only_loaded(
                    primary_graph_path,
                    Some(&self.config.local_shards_dir),
                );
                graph.set_remote_synced(false);
                logger::log_error(
                    "cloud_drive",
                    "Reconexion tras drive login fallo: token ausente -> remote_synced=false (nodos locales preservados, guardado bloqueado)",
                );
                return Ok(DriveSyncSummary {
                    mode: SyncMode::BootSyncIncomplete,
                    node_id: self.config.node_id.clone(),
                    local_shard_path: self.config.own_local_shard_path(),
                    merged_shards: 0,
                    merge_report: ShardMergeReport::default(),
                    pushed_remote: false,
                    note: "Reconexion fallida tras drive login (token no disponible; nodos locales preservados, guardado destructivo bloqueado)".to_string(),
                });
            }
            Err(err) => {
                graph.ensure_local_read_only_loaded(
                    primary_graph_path,
                    Some(&self.config.local_shards_dir),
                );
                graph.set_remote_synced(false);
                logger::log_error(
                    "cloud_drive",
                    &format!("Reconexion tras drive login fallo (token invalido: {err}) -> remote_synced=false (nodos locales preservados)"),
                );
                return Ok(DriveSyncSummary {
                    mode: SyncMode::SyncError,
                    node_id: self.config.node_id.clone(),
                    local_shard_path: self.config.own_local_shard_path(),
                    merged_shards: 0,
                    merge_report: ShardMergeReport::default(),
                    pushed_remote: false,
                    note: format!("Reconexion fallida tras drive login ({err}); nodos locales preservados, guardado destructivo bloqueado"),
                });
            }
        };
        let transport = HttpDriveTransport {
            http: &self.http,
            access_token: &token.access_token,
        };
        self.reconnect_after_login_via_transport(Some(&transport), graph, primary_graph_path)
    }

    /// Testable hot-reconnect gate after `drive login` against any `RemoteDriveTransport`.
    pub fn reconnect_after_login_via_transport(
        &self,
        transport: Option<&dyn RemoteDriveTransport>,
        graph: &mut CausalGraph,
        primary_graph_path: &Path,
    ) -> Result<DriveSyncSummary, String> {
        // Immediately drop remote_synced before re-hydrating so any failure locks destructive writes,
        // while ALWAYS preserving/loading local disk nodes for read-only inspection (`estado`)!
        graph.set_remote_synced(false);
        let Some(tx) = transport else {
            graph.ensure_local_read_only_loaded(
                primary_graph_path,
                Some(&self.config.local_shards_dir),
            );
            graph.set_remote_synced(false);
            logger::log_error(
                "cloud_drive",
                "Reconexion tras drive login sin transporte/token valido -> remote_synced=false (nodos locales preservados, hydrated=false)",
            );
            return Ok(DriveSyncSummary {
                mode: SyncMode::BootSyncIncomplete,
                node_id: self.config.node_id.clone(),
                local_shard_path: self.config.own_local_shard_path(),
                merged_shards: 0,
                merge_report: ShardMergeReport::default(),
                pushed_remote: false,
                note: "Reconexion tras drive login incompleta (sin token valido; nodos locales preservados, guardado local destructivo deshabilitado)".to_string(),
            });
        };
        // Clear read_only ONLY during verified re-hydration attempt (`remote_synced` remains false until Step 2 succeeds!)
        graph.set_read_only(false);
        let summary = self.hydrate_on_boot_via_transport(Some(tx), graph, primary_graph_path)?;
        if summary.mode != SyncMode::DriveSynced {
            graph.ensure_local_read_only_loaded(
                primary_graph_path,
                Some(&self.config.local_shards_dir),
            );
            graph.set_remote_synced(false);
        }
        Ok(summary)
    }

    /// Testable & deterministic 3-step boot hydration against any `RemoteDriveTransport` (or `None` if local/unauthed).
    pub fn hydrate_on_boot_via_transport(
        &self,
        transport: Option<&dyn RemoteDriveTransport>,
        graph: &mut CausalGraph,
        primary_graph_path: &Path,
    ) -> Result<DriveSyncSummary, String> {
        fs::create_dir_all(&self.config.local_shards_dir).map_err(|e| {
            format!(
                "No se pudo crear carpeta local de shards '{}': {e}",
                self.config.local_shards_dir.display()
            )
        })?;

        let own_path = self.config.own_local_shard_path();

        // STEP 1: Load existing local primary graph + ALL local shards (NEVER write before loading!)
        let mut merge_report = graph.load_and_merge_file(primary_graph_path)?;
        let (mut merged_shards, dir_rep) = merge_shard_directory_for_node(
            &self.config.local_shards_dir,
            graph,
            Some(&self.config.node_id),
        )?;
        merge_report.inserted += dir_rep.inserted;
        merge_report.updated += dir_rep.updated;
        merge_report.skipped_duplicates += dir_rep.skipped_duplicates;
        merge_report.malformed_lines += dir_rep.malformed_lines;
        graph.mark_local_loaded();

        // Strict v3.5.4 Local Corruption Lock: NEVER overwrite primary, shard, or `.bak`!
        if graph.is_local_corrupted() {
            graph.set_remote_synced(false);
            let qlist: Vec<String> = graph
                .quarantined_files()
                .iter()
                .map(|p| p.display().to_string())
                .collect();
            logger::log_error(
                "cloud_drive",
                &format!(
                    "Boot detenido en modo cuarentena LocalCorrupted (hydrated=false, .bak intacto, cuarentena={:?})",
                    qlist
                ),
            );
            return Ok(DriveSyncSummary {
                mode: SyncMode::LocalCorrupted,
                node_id: self.config.node_id.clone(),
                local_shard_path: own_path,
                merged_shards,
                merge_report,
                pushed_remote: false,
                note: format!(
                    "LocalCorrupted: archivo puesto en cuarentena ({}) y .bak preservado; guardado bloqueado",
                    qlist.join(", ")
                ),
            });
        }

        logger::log_info(
            "cloud_drive",
            &format!(
                "Boot Paso 1 (local_loaded=true): {} nodos cargados desde '{}' y {} shard(s) locales",
                graph.len(),
                primary_graph_path.display(),
                merged_shards
            ),
        );

        // STEP 2: Pull & strictly validate remote Google Drive shards (if configured & transport active)
        let (mode, note, pulled_remote_own_count, remote_ok) = if !self.config.is_configured() {
            (
                SyncMode::LocalOnly,
                "Modo local activo (.env sin credenciales de Google Drive)".to_string(),
                0usize,
                true, // Local-only has no remote requirement
            )
        } else if let Some(tx) = transport {
            match self.pull_remote_shards_via_transport(tx, graph) {
                Ok((remote_count, remote_rep, remote_own_nodes, dl_errors, corrupt_errors)) => {
                    merged_shards = merged_shards.max(remote_count);
                    merge_report.inserted += remote_rep.inserted;
                    merge_report.updated += remote_rep.updated;
                    merge_report.skipped_duplicates += remote_rep.skipped_duplicates;
                    merge_report.malformed_lines += remote_rep.malformed_lines;

                    if !corrupt_errors.is_empty() {
                        let summary_err = corrupt_errors.join("; ");
                        logger::log_error(
                            "cloud_drive",
                            &format!(
                                "Boot Paso 2 (RemoteCorrupted): shard remoto corrupto ({summary_err}) -> remote_synced=false, escritura bloqueada"
                            ),
                        );
                        (
                            SyncMode::RemoteCorrupted,
                            format!(
                                "RemoteCorrupted en arranque (escritura/sobrescritura bloqueada): {summary_err}"
                            ),
                            remote_own_nodes,
                            false,
                        )
                    } else if !dl_errors.is_empty() {
                        let summary_err = dl_errors.join("; ");
                        logger::log_warn(
                            "cloud_drive",
                            &format!(
                                "Boot Paso 2 (BootSyncIncomplete / DriveUnavailable): fallaron {} descargas ({summary_err}) -> remote_synced=false",
                                dl_errors.len()
                            ),
                        );
                        (
                            SyncMode::BootSyncIncomplete,
                            format!(
                                "BootSyncIncomplete (Drive parcial; guardado destructivo bloqueado): {summary_err}"
                            ),
                            remote_own_nodes,
                            false,
                        )
                    } else {
                        logger::log_info(
                            "cloud_drive",
                            &format!(
                                "Boot Paso 2 (Drive OK): {} shards remotos validados y fusionados (+{} nuevos, {} actualizados)",
                                remote_count, remote_rep.inserted, remote_rep.updated
                            ),
                        );
                        (
                            SyncMode::DriveSynced,
                            format!(
                                "Hidratado desde Drive ({} shards remotos fusionados, {} nodos)",
                                remote_count,
                                graph.len()
                            ),
                            remote_own_nodes,
                            true,
                        )
                    }
                }
                Err(err) => {
                    logger::log_error(
                        "cloud_drive",
                        &format!(
                            "Boot Paso 2 (BootSyncIncomplete / DriveUnavailable): {err} -> remote_synced=false (modo solo-lectura local hasta re-sincronizar)"
                        ),
                    );
                    (
                        SyncMode::BootSyncIncomplete,
                        format!(
                            "BootSyncIncomplete (DriveUnavailable: {err}) -> guardado sobre archivo principal deshabilitado"
                        ),
                        0usize,
                        false,
                    )
                }
            }
        } else {
            (
                SyncMode::DriveNeedsLogin,
                "Credenciales detectadas: ejecuta 'drive login' una vez para autorizar OAuth."
                    .to_string(),
                0usize,
                true, // Local-only until user logs in
            )
        };

        if pulled_remote_own_count > 0 {
            graph.record_known_persisted_count(pulled_remote_own_count);
        }

        // STEP 3: Enable persistence ONLY if remote_ok == true AND !local_corrupted!
        // If Drive failed (HTTP 503 / network / corrupted shard), EXPLICITLY force `remote_synced = false`
        // so even a previously hydrated graph (e.g. hot-reconnect after `drive login`) immediately blocks writes!
        if remote_ok && !graph.is_local_corrupted() {
            graph.mark_remote_synced();
            logger::log_info(
                "cloud_drive",
                &format!(
                    "Boot Paso 3: hidratacion integra completada (local_loaded=true, remote_synced=true, nodos={}, ultimo_persistido={})",
                    graph.len(),
                    graph.last_known_persisted_count()
                ),
            );
            if !graph.is_empty() {
                let _ = graph.save_jsonl_atomic(primary_graph_path, None);
                if graph.count_nodes_for_filter(Some(&self.config.node_id)) > 0 {
                    let _ = graph.save_jsonl_atomic(&own_path, Some(&self.config.node_id));
                }
            }
        } else {
            graph.set_remote_synced(false);
            logger::log_warn(
                "cloud_drive",
                &format!(
                    "Boot Paso 3 (DEGRADADO): local_loaded=true, remote_synced=false -> guardado destructivo/sync automatico BLOQUEADO (nodos locales preservados: {})",
                    graph.len()
                ),
            );
        }

        Ok(DriveSyncSummary {
            mode,
            node_id: self.config.node_id.clone(),
            local_shard_path: own_path,
            merged_shards,
            merge_report,
            pushed_remote: false,
            note,
        })
    }

    /// Safe bidirectional sync (requires hydrated graph or hydrates additively first;
    /// NEVER clobbers a populated local or remote shard with 0 nodes).
    pub fn sync_bidirectional(&self, graph: &mut CausalGraph) -> Result<DriveSyncSummary, String> {
        self.sync_bidirectional_with_primary(graph, None)
    }

    /// Safe bidirectional sync that also persists the optional primary `causal_graph.jsonl` with `.bak`.
    pub fn sync_bidirectional_with_primary(
        &self,
        graph: &mut CausalGraph,
        primary_graph_path: Option<&Path>,
    ) -> Result<DriveSyncSummary, String> {
        if graph.is_read_only() {
            return Err(
                "Read-Only Guard: prohibida sincronizacion o escritura en produccion/Drive desde un CausalGraph en modo solo-lectura (imagina)."
                    .to_string(),
            );
        }
        fs::create_dir_all(&self.config.local_shards_dir).map_err(|e| {
            format!(
                "No se pudo crear carpeta local de shards '{}': {e}",
                self.config.local_shards_dir.display()
            )
        })?;

        let own_path = self.config.own_local_shard_path();

        // Always merge existing local disk state FIRST before any save so we never lose prior nodes or authorship
        if let Some(primary) = primary_graph_path {
            let _ = graph.load_and_merge_file(primary);
        }
        let (mut merged_shards, mut merge_report) = merge_shard_directory_for_node(
            &self.config.local_shards_dir,
            graph,
            Some(&self.config.node_id),
        )?;

        if !graph.is_hydrated() {
            // Hydrate before enabling persistence/push
            if !self.config.is_configured() {
                graph.mark_hydrated();
            } else if let Some(token) = self.load_or_refresh_token()? {
                let transport = HttpDriveTransport {
                    http: &self.http,
                    access_token: &token.access_token,
                };
                if let Ok((remote_count, remote_rep, remote_own, dl_errors, corrupt_errors)) =
                    self.pull_remote_shards_via_transport(&transport, graph)
                {
                    merged_shards = merged_shards.max(remote_count);
                    merge_report.inserted += remote_rep.inserted;
                    merge_report.updated += remote_rep.updated;
                    merge_report.skipped_duplicates += remote_rep.skipped_duplicates;
                    merge_report.malformed_lines += remote_rep.malformed_lines;
                    if remote_own > 0 {
                        graph.record_known_persisted_count(remote_own);
                    }
                    if dl_errors.is_empty() && corrupt_errors.is_empty() {
                        graph.mark_hydrated();
                    }
                }
            } else {
                graph.mark_hydrated();
            }
        }

        // Persist local primary graph + own shard ONLY if non-empty (No-Clobber Guard enforced inside save_jsonl_atomic)
        let own_mem_count = graph.count_nodes_for_filter(Some(&self.config.node_id));
        let own_disk_count = count_jsonl_records_on_disk(&own_path);
        if own_mem_count > 0 && graph.is_hydrated() {
            graph.save_jsonl_atomic(&own_path, Some(&self.config.node_id))?;
        } else if own_disk_count > 0 && own_mem_count == 0 {
            logger::log_warn(
                "cloud_drive",
                &format!(
                    "No-Clobber Guard: omitida escritura vacia de shard propio '{}' ({own_disk_count} nodos en disco preservados)",
                    own_path.display()
                ),
            );
        }

        if let Some(primary) = primary_graph_path {
            if !graph.is_empty() && graph.is_hydrated() {
                graph.save_jsonl_atomic(primary, None)?;
            } else if count_jsonl_records_on_disk(primary) > 0 && graph.is_empty() {
                logger::log_warn(
                    "cloud_drive",
                    &format!(
                        "No-Clobber Guard: omitida escritura vacia sobre '{}'",
                        primary.display()
                    ),
                );
            }
        }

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

        let transport = HttpDriveTransport {
            http: &self.http,
            access_token: &token.access_token,
        };
        Ok(self.sync_remote_via_transport(
            &transport,
            graph,
            &own_path,
            primary_graph_path,
            merged_shards,
            merge_report,
        ))
    }

    /// Strict remote sync using any `RemoteDriveTransport` (real HTTP or deterministic test mock):
    /// - Zero false positives: ANY folder/list/download/upload error aborts remote writes and returns
    ///   `SyncMode::PartialSync` or `SyncMode::SyncError` (NEVER `DriveSynced`).
    /// - Zero duplicates: `create_file` is ONLY allowed after a confirmed `200 OK` listing with 0
    ///   matches for `shards/<DOTO_NODE_ID>.jsonl` AND 0 download errors AND no known cached file_id.
    pub fn sync_remote_via_transport(
        &self,
        transport: &dyn RemoteDriveTransport,
        graph: &mut CausalGraph,
        own_local_path: &Path,
        primary_graph_path: Option<&Path>,
        local_merged_shards: usize,
        mut merge_report: ShardMergeReport,
    ) -> DriveSyncSummary {
        if graph.is_read_only() {
            return DriveSyncSummary {
                mode: SyncMode::SyncError,
                node_id: self.config.node_id.clone(),
                local_shard_path: own_local_path.to_path_buf(),
                merged_shards: local_merged_shards,
                merge_report,
                pushed_remote: false,
                note: "Read-Only Guard: prohibido push/sync remoto desde CausalGraph en modo solo-lectura."
                    .to_string(),
            };
        }
        let shards_folder_id = match transport.ensure_shards_folder(&self.config.folder_id) {
            Ok(id) => id,
            Err(err) => {
                graph.set_remote_synced(false);
                logger::log_error("cloud_drive", &format!("SyncError (carpeta shards): {err}"));
                return DriveSyncSummary {
                    mode: SyncMode::SyncError,
                    node_id: self.config.node_id.clone(),
                    local_shard_path: own_local_path.to_path_buf(),
                    merged_shards: local_merged_shards,
                    merge_report,
                    pushed_remote: false,
                    note: format!("SyncError (carpeta shards; escritura abortada): {err}"),
                };
            }
        };

        let remote_files = match transport.list_jsonl_shards(&shards_folder_id) {
            Ok(files) => files,
            Err(err) => {
                graph.set_remote_synced(false);
                logger::log_error(
                    "cloud_drive",
                    &format!("SyncError (listado shards; creacion/subida abortada): {err}"),
                );
                return DriveSyncSummary {
                    mode: SyncMode::SyncError,
                    node_id: self.config.node_id.clone(),
                    local_shard_path: own_local_path.to_path_buf(),
                    merged_shards: local_merged_shards,
                    merge_report,
                    pushed_remote: false,
                    note: format!("SyncError (listado Drive fallo; cero duplicados): {err}"),
                };
            }
        };

        let own_filename = self.config.own_shard_filename();

        // Locate own remote file_id IMMEDIATELY from the verified 200 OK listing (BEFORE any download!)
        let listed_own_id: Option<String> = remote_files
            .iter()
            .find(|(_, name)| name.eq_ignore_ascii_case(&own_filename))
            .map(|(id, _)| id.clone());
        let known_cached_id = self.load_cached_own_file_id();
        let resolved_own_remote_id = listed_own_id.clone().or(known_cached_id);

        if let Some(ref fid) = listed_own_id {
            self.save_cached_own_file_id(fid);
        }

        // Download, strictly validate JSONL line-by-line, and additively merge ALL remote shards!
        let mut own_remote_count = 0usize;
        let mut download_errors: Vec<String> = Vec::new();
        let mut corrupt_errors: Vec<String> = Vec::new();

        for (file_id, name) in &remote_files {
            match transport.download_file(file_id) {
                Ok(content) => {
                    // STRICT v3.5.3 JSONL VALIDATION: NEVER overwrite or ignore a corrupted remote shard!
                    if let Err(bad_lines) = validate_jsonl_strict(&content) {
                        merge_report.malformed_lines += bad_lines.len();
                        for (line_no, err_msg) in &bad_lines {
                            let detail = format!("{name} ({file_id}) linea {line_no}: {err_msg}");
                            logger::log_error(
                                "cloud_drive",
                                &format!("RemoteCorrupted detectado en shard remoto -> {detail}"),
                            );
                            corrupt_errors.push(detail);
                        }
                        continue;
                    }

                    let rec_count = count_jsonl_records_str(&content);
                    if name.eq_ignore_ascii_case(&own_filename) {
                        own_remote_count = rec_count;
                    } else if rec_count > 0 {
                        let cache_path = self.config.local_shards_dir.join(name);
                        let cache_tmp = self.config.local_shards_dir.join(format!("{name}.tmp"));
                        if fs::write(&cache_tmp, content.as_bytes()).is_ok() {
                            if cache_path.exists() {
                                let _ = fs::remove_file(&cache_path);
                            }
                            let _ = fs::rename(&cache_tmp, &cache_path);
                        }
                    }
                    let rep = graph.merge_jsonl_str_for_node(&content, Some(&self.config.node_id));
                    merge_report.inserted += rep.inserted;
                    merge_report.updated += rep.updated;
                    merge_report.skipped_duplicates += rep.skipped_duplicates;
                    merge_report.malformed_lines += rep.malformed_lines;
                }
                Err(err) => {
                    let msg = format!("{name} ({file_id}): {err}");
                    logger::log_error("cloud_drive", &format!("Error descargando shard remoto: {msg}"));
                    download_errors.push(msg);
                }
            }
        }

        let merged_shards = local_merged_shards.max(remote_files.len());

        // ZERO CORRUPTION OVERWRITE GUARD:
        // If ANY remote shard had invalid JSON lines -> ABORT push/overwrite and report RemoteCorrupted!
        if !corrupt_errors.is_empty() {
            graph.set_remote_synced(false);
            let err_summary = corrupt_errors.join("; ");
            logger::log_error(
                "cloud_drive",
                &format!(
                    "RemoteCorrupted: {} linea(s) danada(s) ({err_summary}) -> push/sobrescritura ABORTADA para inspeccion manual",
                    corrupt_errors.len()
                ),
            );
            return DriveSyncSummary {
                mode: SyncMode::RemoteCorrupted,
                node_id: self.config.node_id.clone(),
                local_shard_path: own_local_path.to_path_buf(),
                merged_shards,
                merge_report,
                pushed_remote: false,
                note: format!(
                    "RemoteCorrupted (sobrescritura abortada por {} linea(s) corrupta(s)): {err_summary}",
                    corrupt_errors.len()
                ),
            };
        }

        // ZERO FALSE POSITIVES & DUPLICATE GUARD:
        // If ANY download failed -> ABORT remote write/create and report PartialSync!
        if !download_errors.is_empty() {
            graph.set_remote_synced(false);
            let err_summary = download_errors.join("; ");
            logger::log_warn(
                "cloud_drive",
                &format!(
                    "PartialSync: {} descarga(s) fallaron ({err_summary}) -> fase de escritura/creacion en Drive ABORTADA",
                    download_errors.len()
                ),
            );
            return DriveSyncSummary {
                mode: SyncMode::PartialSync,
                node_id: self.config.node_id.clone(),
                local_shard_path: own_local_path.to_path_buf(),
                merged_shards,
                merge_report,
                pushed_remote: false,
                note: format!(
                    "PartialSync (escritura abortada por {} fallo(s) de descarga): {err_summary}",
                    download_errors.len()
                ),
            };
        }

        // Clean full remote pull completed -> safe to mark remote_synced=true
        graph.mark_remote_synced();

        if own_remote_count > 0 {
            graph.record_known_persisted_count(own_remote_count);
        }

        // Persist refreshed local own shard + primary graph preserving authorship
        let own_mem_count = graph.count_nodes_for_filter(Some(&self.config.node_id));
        if own_mem_count > 0 && graph.is_hydrated() {
            if let Err(e) = graph.save_jsonl_atomic(own_local_path, Some(&self.config.node_id)) {
                logger::log_warn("cloud_drive", &format!("Aviso guardando shard local: {e}"));
            }
        }
        if let Some(primary) = primary_graph_path {
            if !graph.is_empty() && graph.is_hydrated() {
                if let Err(e) = graph.save_jsonl_atomic(primary, None) {
                    logger::log_warn("cloud_drive", &format!("Aviso guardando grafo primario: {e}"));
                }
            }
        }

        // No-Clobber Guard on Remote Push
        let own_payload = graph.to_jsonl(Some(&self.config.node_id));
        let payload_records = count_jsonl_records_str(&own_payload);
        if let Err(reason) = validate_remote_push_guard(
            graph.is_hydrated(),
            payload_records,
            own_remote_count,
            graph.last_known_persisted_count(),
            false,
        ) {
            logger::log_warn("cloud_drive", &reason);
            return DriveSyncSummary {
                mode: SyncMode::DriveSynced,
                node_id: self.config.node_id.clone(),
                local_shard_path: own_local_path.to_path_buf(),
                merged_shards,
                merge_report,
                pushed_remote: false,
                note: format!("Drive pull OK (push bloqueado por guard: {reason})"),
            };
        }

        if payload_records == 0 {
            return DriveSyncSummary {
                mode: SyncMode::DriveSynced,
                node_id: self.config.node_id.clone(),
                local_shard_path: own_local_path.to_path_buf(),
                merged_shards,
                merge_report,
                pushed_remote: false,
                note: format!(
                    "Drive sincronizado (pull OK, 0 nodos propios pendientes en '{}')",
                    own_filename
                ),
            };
        }

        // Update existing file_id via PATCH, or create ONLY after confirmed 200 OK listing with 0 matches!
        let push_result = if let Some(ref fid) = resolved_own_remote_id {
            transport
                .update_file(fid, &own_filename, &own_payload)
                .map(|()| fid.clone())
        } else {
            transport.create_file(&shards_folder_id, &own_filename, &own_payload)
        };

        match push_result {
            Ok(fid) => {
                if !fid.is_empty() {
                    self.save_cached_own_file_id(&fid);
                }
                DriveSyncSummary {
                    mode: SyncMode::DriveSynced,
                    node_id: self.config.node_id.clone(),
                    local_shard_path: own_local_path.to_path_buf(),
                    merged_shards,
                    merge_report,
                    pushed_remote: true,
                    note: format!(
                        "Drive sincronizado (shard '{}', {} shards remotos fusionados, push=true)",
                        own_filename,
                        remote_files.len()
                    ),
                }
            }
            Err(err) => {
                logger::log_error("cloud_drive", &format!("SyncError subiendo shard propio: {err}"));
                DriveSyncSummary {
                    mode: SyncMode::SyncError,
                    node_id: self.config.node_id.clone(),
                    local_shard_path: own_local_path.to_path_buf(),
                    merged_shards,
                    merge_report,
                    pushed_remote: false,
                    note: format!("SyncError al subir '{own_filename}': {err}"),
                }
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

    /// Pulls ALL remote shards via transport, validates JSONL strictly, and merges additively.
    /// Reports download errors and corrupted lines separately so boot hydration never masks either.
    #[allow(clippy::type_complexity)]
    fn pull_remote_shards_via_transport(
        &self,
        transport: &dyn RemoteDriveTransport,
        graph: &mut CausalGraph,
    ) -> Result<(usize, ShardMergeReport, usize, Vec<String>, Vec<String>), String> {
        let shards_folder_id = transport.ensure_shards_folder(&self.config.folder_id)?;
        let remote_files = transport.list_jsonl_shards(&shards_folder_id)?;
        let own_filename = self.config.own_shard_filename();

        let mut pull_report = ShardMergeReport::default();
        let mut remote_own_count = 0usize;
        let mut download_errors = Vec::new();
        let mut corrupt_errors = Vec::new();

        for (file_id, name) in &remote_files {
            if name.eq_ignore_ascii_case(&own_filename) {
                self.save_cached_own_file_id(file_id);
            }
            match transport.download_file(file_id) {
                Ok(content) => {
                    if let Err(bad_lines) = validate_jsonl_strict(&content) {
                        pull_report.malformed_lines += bad_lines.len();
                        for (line_no, err_msg) in &bad_lines {
                            let detail = format!("{name} ({file_id}) linea {line_no}: {err_msg}");
                            logger::log_error(
                                "cloud_drive",
                                &format!("RemoteCorrupted en pull arranque -> {detail}"),
                            );
                            corrupt_errors.push(detail);
                        }
                        continue;
                    }
                    let rec_count = count_jsonl_records_str(&content);
                    if name.eq_ignore_ascii_case(&own_filename) {
                        remote_own_count = rec_count;
                    } else if rec_count > 0 {
                        let cache_path = self.config.local_shards_dir.join(name);
                        let cache_tmp = self.config.local_shards_dir.join(format!("{name}.tmp"));
                        if fs::write(&cache_tmp, content.as_bytes()).is_ok() {
                            if cache_path.exists() {
                                let _ = fs::remove_file(&cache_path);
                            }
                            let _ = fs::rename(&cache_tmp, &cache_path);
                        }
                    }
                    let rep = graph.merge_jsonl_str_for_node(&content, Some(&self.config.node_id));
                    pull_report.inserted += rep.inserted;
                    pull_report.updated += rep.updated;
                    pull_report.skipped_duplicates += rep.skipped_duplicates;
                    pull_report.malformed_lines += rep.malformed_lines;
                }
                Err(err) => {
                    download_errors.push(format!("{name} ({file_id}): {err}"));
                }
            }
        }

        if !graph.is_empty() {
            graph.record_known_persisted_count(graph.len());
        }
        Ok((
            remote_files.len(),
            pull_report,
            remote_own_count,
            download_errors,
            corrupt_errors,
        ))
    }

    fn shard_cache_path(&self) -> PathBuf {
        self.config
            .token_path
            .parent()
            .unwrap_or_else(|| Path::new("runtime"))
            .join("drive_shard_ids.json")
    }

    fn shard_cache_key(&self) -> String {
        format!("{}:{}", self.config.folder_id, self.config.own_shard_filename())
    }

    fn load_cached_own_file_id(&self) -> Option<String> {
        let raw = fs::read_to_string(self.shard_cache_path()).ok()?;
        let map: BTreeMap<String, String> = serde_json::from_str(&raw).ok()?;
        map.get(&self.shard_cache_key())
            .filter(|id| !id.trim().is_empty())
            .cloned()
    }

    fn save_cached_own_file_id(&self, file_id: &str) {
        if file_id.trim().is_empty() {
            return;
        }
        let path = self.shard_cache_path();
        let mut map: BTreeMap<String, String> = fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        map.insert(self.shard_cache_key(), file_id.trim().to_string());
        let _ = write_json_atomic(&path, &map);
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

/// No-Clobber Guard for remote Google Drive shard uploads:
/// blocks uploading an empty (`0` records) shard if the engine is not hydrated or if the remote
/// shard / last known persisted state previously held `> 0` nodes (unless explicitly cleared).
pub fn validate_remote_push_guard(
    hydrated: bool,
    payload_records: usize,
    remote_existing_records: usize,
    last_known_persisted: usize,
    allow_explicit_clear: bool,
) -> Result<(), String> {
    if allow_explicit_clear {
        return Ok(());
    }
    if !hydrated {
        return Err(
            "No-Clobber Guard (Drive): subida bloqueada porque el motor aun no esta hidratado (hydrated=false)."
                .to_string(),
        );
    }
    if payload_records == 0 && (remote_existing_records > 0 || last_known_persisted > 0) {
        return Err(format!(
            "No-Clobber Guard (Drive): bloqueada subida vacia (0 nodos) sobre shard remoto ({remote_existing_records} remotos, {last_known_persisted} conocidos)."
        ));
    }
    Ok(())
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

    #[test]
    fn restart_hydration_preserves_existing_disk_and_shard_nodes_and_guards_remote_push() {
        let dir = unique_temp_dir("reboot_hydrate");
        let shards_dir = dir.join("shards");
        let primary_path = dir.join("causal_graph.jsonl");
        fs::create_dir_all(&shards_dir).unwrap();

        // Populate pre-existing knowledge from PC 1 (own shard) and PC 2 (peer shard)
        let mut prior = CausalGraph::new();
        prior.mark_hydrated();
        let id1 = prior.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "vram_rtx3050",
            vec!["medir vram".into()],
            "tope 1800MB",
            "vid_gpu",
            "pc_1",
        ));
        prior
            .record_practice_outcome(&id1, true, "medicion real OK", None)
            .unwrap();
        prior
            .save_jsonl_atomic(&shards_dir.join("pc_1.jsonl"), Some("pc_1"))
            .unwrap();
        prior.save_jsonl_atomic(&primary_path, None).unwrap();

        let mut peer = CausalGraph::new();
        peer.mark_hydrated();
        peer.upsert_concept(ConceptNode::new_hypothesis(
            "rust",
            "ownership",
            "borrow",
            vec!["referencia inmutable".into()],
            "compila sin clonar",
            "vid_rust",
            "pc_2",
        ));
        peer.save_jsonl_atomic(&shards_dir.join("pc_2.jsonl"), Some("pc_2"))
            .unwrap();

        let cfg = DriveConfig {
            client_id: String::new(),
            client_secret: String::new(),
            folder_id: String::new(),
            node_id: "pc_1".to_string(),
            token_path: dir.join("drive_token.json"),
            local_shards_dir: shards_dir.clone(),
        };
        let drive = DriveSyncClient::new(cfg).unwrap();

        // Simulate fresh restart: brand-new empty unhydrated CausalGraph
        let mut rebooted = CausalGraph::new();
        assert!(!rebooted.is_hydrated());
        assert_eq!(rebooted.len(), 0);

        let boot_summary = drive.hydrate_on_boot(&mut rebooted, &primary_path).unwrap();
        assert!(rebooted.is_hydrated());
        assert_eq!(boot_summary.merged_shards, 2);
        assert_eq!(rebooted.len(), 2, "Debe preservar tanto pc_1 como pc_2 al reiniciar");
        assert_eq!(count_jsonl_records_on_disk(&shards_dir.join("pc_1.jsonl")), 1);
        assert_eq!(count_jsonl_records_on_disk(&primary_path), 2);
        assert!(rebooted.nodes.get(&id1).unwrap().mastery_score > 0.20);

        // Even calling sync_bidirectional directly with a fresh empty graph MUST NEVER clobber disk!
        let mut second_reboot = CausalGraph::new();
        let _ = drive
            .sync_bidirectional_with_primary(&mut second_reboot, Some(&primary_path))
            .unwrap();
        assert!(second_reboot.is_hydrated());
        assert_eq!(second_reboot.len(), 2);
        assert_eq!(count_jsonl_records_on_disk(&shards_dir.join("pc_1.jsonl")), 1);

        // Remote push guard checks
        assert!(validate_remote_push_guard(false, 2, 0, 0, false).is_err());
        assert!(validate_remote_push_guard(true, 0, 3, 3, false).is_err());
        assert!(validate_remote_push_guard(true, 0, 0, 2, false).is_err());
        assert!(validate_remote_push_guard(true, 2, 2, 2, false).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    struct MockDriveTransport {
        list_result: Result<Vec<(String, String)>, String>,
        downloads: BTreeMap<String, Result<String, String>>,
        create_calls: std::sync::atomic::AtomicUsize,
        update_calls: std::sync::atomic::AtomicUsize,
        last_updated_id: std::sync::Mutex<Option<String>>,
    }

    impl RemoteDriveTransport for MockDriveTransport {
        fn ensure_shards_folder(&self, _parent_folder_id: &str) -> Result<String, String> {
            Ok("shards_folder_1".to_string())
        }
        fn list_jsonl_shards(&self, _shards_folder_id: &str) -> Result<Vec<(String, String)>, String> {
            self.list_result.clone()
        }
        fn download_file(&self, file_id: &str) -> Result<String, String> {
            self.downloads
                .get(file_id)
                .cloned()
                .unwrap_or_else(|| Err(format!("404 mock {file_id}")))
        }
        fn update_file(&self, file_id: &str, _filename: &str, _payload: &str) -> Result<(), String> {
            self.update_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if let Ok(mut g) = self.last_updated_id.lock() {
                *g = Some(file_id.to_string());
            }
            Ok(())
        }
        fn create_file(
            &self,
            _shards_folder_id: &str,
            _filename: &str,
            _payload: &str,
        ) -> Result<String, String> {
            self.create_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok("created_new_id".to_string())
        }
    }

    #[test]
    fn drive_download_or_list_failure_never_reports_success_and_never_creates_duplicate() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        let dir = unique_temp_dir("drive_fail_no_dup");
        let shards_dir = dir.join("shards");
        let primary_path = dir.join("causal_graph.jsonl");
        fs::create_dir_all(&shards_dir).unwrap();

        let cfg = DriveConfig {
            client_id: "client_ok".to_string(),
            client_secret: "secret_ok".to_string(),
            folder_id: "folder_ok".to_string(),
            node_id: "pc_a".to_string(),
            token_path: dir.join("drive_token.json"),
            local_shards_dir: shards_dir.clone(),
        };
        let drive = DriveSyncClient::new(cfg).unwrap();
        let own_local = drive.config.own_local_shard_path();

        let mut graph = CausalGraph::new();
        graph.mark_hydrated();
        graph.upsert_concept(ConceptNode::new_hypothesis(
            "rust",
            "traits",
            "trait_obj",
            vec!["usar dyn Trait".into()],
            "despacho dinamico limpio",
            "vid_rust",
            "pc_a",
        ));

        // CASE A: Download of remote shard fails (HTTP 500/timeout) -> MUST report PartialSync,
        // NEVER DriveSynced, and MUST NOT call create_file or update_file (0 duplicates)!
        let mut downloads_fail = BTreeMap::new();
        downloads_fail.insert(
            "fid_pc_a_existing".to_string(),
            Err("HTTP 500 timeout descargando pc_a.jsonl".to_string()),
        );
        let mock_dl_fail = MockDriveTransport {
            list_result: Ok(vec![("fid_pc_a_existing".to_string(), "pc_a.jsonl".to_string())]),
            downloads: downloads_fail,
            create_calls: AtomicUsize::new(0),
            update_calls: AtomicUsize::new(0),
            last_updated_id: Mutex::new(None),
        };

        let res_dl_fail = drive.sync_remote_via_transport(
            &mock_dl_fail,
            &mut graph,
            &own_local,
            Some(&primary_path),
            1,
            ShardMergeReport::default(),
        );
        assert_eq!(res_dl_fail.mode, SyncMode::PartialSync);
        assert_ne!(res_dl_fail.mode, SyncMode::DriveSynced);
        assert!(!res_dl_fail.pushed_remote);
        assert_eq!(mock_dl_fail.create_calls.load(Ordering::SeqCst), 0);
        assert_eq!(mock_dl_fail.update_calls.load(Ordering::SeqCst), 0);

        // CASE B: Listing fails (HTTP 503) -> MUST report SyncError and NEVER assume file missing / create duplicate!
        let mock_list_fail = MockDriveTransport {
            list_result: Err("HTTP 503 listando shards".to_string()),
            downloads: BTreeMap::new(),
            create_calls: AtomicUsize::new(0),
            update_calls: AtomicUsize::new(0),
            last_updated_id: Mutex::new(None),
        };
        let res_list_fail = drive.sync_remote_via_transport(
            &mock_list_fail,
            &mut graph,
            &own_local,
            Some(&primary_path),
            1,
            ShardMergeReport::default(),
        );
        assert_eq!(res_list_fail.mode, SyncMode::SyncError);
        assert_ne!(res_list_fail.mode, SyncMode::DriveSynced);
        assert!(!res_list_fail.pushed_remote);
        assert_eq!(mock_list_fail.create_calls.load(Ordering::SeqCst), 0);

        // CASE C: Listing returns 200 OK with existing file_id and download succeeds ->
        // MUST use PATCH update_file on exact existing file_id and create_calls == 0!
        let mut downloads_ok = BTreeMap::new();
        downloads_ok.insert("fid_pc_a_existing".to_string(), Ok(graph.to_jsonl(Some("pc_a"))));
        let mock_ok = MockDriveTransport {
            list_result: Ok(vec![("fid_pc_a_existing".to_string(), "pc_a.jsonl".to_string())]),
            downloads: downloads_ok,
            create_calls: AtomicUsize::new(0),
            update_calls: AtomicUsize::new(0),
            last_updated_id: Mutex::new(None),
        };
        let res_ok = drive.sync_remote_via_transport(
            &mock_ok,
            &mut graph,
            &own_local,
            Some(&primary_path),
            1,
            ShardMergeReport::default(),
        );
        assert_eq!(res_ok.mode, SyncMode::DriveSynced);
        assert!(res_ok.pushed_remote);
        assert_eq!(mock_ok.update_calls.load(Ordering::SeqCst), 1);
        assert_eq!(mock_ok.create_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            mock_ok.last_updated_id.lock().unwrap().as_deref(),
            Some("fid_pc_a_existing")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn boot_with_drive_http_503_blocks_destructive_writes_and_keeps_unhydrated() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Mutex;

        let dir = unique_temp_dir("boot_http_503");
        let shards_dir = dir.join("shards");
        let primary_path = dir.join("causal_graph.jsonl");
        fs::create_dir_all(&shards_dir).unwrap();

        // Pre-existing local knowledge on disk
        let mut prior = CausalGraph::new();
        prior.mark_hydrated();
        prior.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "vram_check",
            vec!["medir vram".into()],
            "tope 1800MB",
            "vid_gpu",
            "pc_a",
        ));
        prior.save_jsonl_atomic(&primary_path, None).unwrap();
        prior
            .save_jsonl_atomic(&shards_dir.join("pc_a.jsonl"), Some("pc_a"))
            .unwrap();

        let cfg = DriveConfig {
            client_id: "client_ok".to_string(),
            client_secret: "secret_ok".to_string(),
            folder_id: "folder_ok".to_string(),
            node_id: "pc_a".to_string(),
            token_path: dir.join("drive_token.json"),
            local_shards_dir: shards_dir.clone(),
        };
        let drive = DriveSyncClient::new(cfg).unwrap();

        // Simulate Drive returning HTTP 503 during boot hydration
        let mock_503 = MockDriveTransport {
            list_result: Err("HTTP 503 Service Unavailable".to_string()),
            downloads: BTreeMap::new(),
            create_calls: AtomicUsize::new(0),
            update_calls: AtomicUsize::new(0),
            last_updated_id: Mutex::new(None),
        };

        let mut booted = CausalGraph::new();
        let summary = drive
            .hydrate_on_boot_via_transport(Some(&mock_503), &mut booted, &primary_path)
            .unwrap();

        // Local state loaded cleanly, BUT remote sync failed -> NOT fully hydrated!
        assert_eq!(summary.mode, SyncMode::BootSyncIncomplete);
        assert!(booted.is_local_loaded());
        assert!(!booted.is_remote_synced());
        assert!(
            !booted.is_hydrated(),
            "HTTP 503 en arranque NO debe marcar el grafo como hidratado"
        );
        assert_eq!(booted.len(), 1);

        // Destructive local overwrite over primary_path MUST remain blocked by No-Clobber Guard!
        let write_attempt = booted.save_jsonl_atomic(&primary_path, None);
        assert!(
            write_attempt.is_err(),
            "Guardado destructivo sobre archivo principal debe quedar bloqueado tras HTTP 503"
        );
        assert_eq!(count_jsonl_records_on_disk(&primary_path), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupted_remote_jsonl_shard_aborts_overwrite_and_reports_remote_corrupted() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        let dir = unique_temp_dir("remote_corrupt");
        let shards_dir = dir.join("shards");
        let primary_path = dir.join("causal_graph.jsonl");
        fs::create_dir_all(&shards_dir).unwrap();

        let cfg = DriveConfig {
            client_id: "client_ok".to_string(),
            client_secret: "secret_ok".to_string(),
            folder_id: "folder_ok".to_string(),
            node_id: "pc_a".to_string(),
            token_path: dir.join("drive_token.json"),
            local_shards_dir: shards_dir.clone(),
        };
        let drive = DriveSyncClient::new(cfg).unwrap();
        let own_local = drive.config.own_local_shard_path();

        let mut graph = CausalGraph::new();
        graph.mark_hydrated();
        graph.upsert_concept(ConceptNode::new_hypothesis(
            "rust",
            "ownership",
            "borrow",
            vec!["pasar referencia".into()],
            "compila sin clonar",
            "vid_rust",
            "pc_a",
        ));

        let valid_line = graph.to_jsonl(Some("pc_a"));
        let corrupted_jsonl = format!("{valid_line}{{\"id\":\"broken_line\", \"topic\": MISSING_QUOTE\n");

        let mut downloads = BTreeMap::new();
        downloads.insert("fid_corrupt_shard".to_string(), Ok(corrupted_jsonl));

        let mock_corrupt = MockDriveTransport {
            list_result: Ok(vec![(
                "fid_corrupt_shard".to_string(),
                "pc_a.jsonl".to_string(),
            )]),
            downloads,
            create_calls: AtomicUsize::new(0),
            update_calls: AtomicUsize::new(0),
            last_updated_id: Mutex::new(None),
        };

        let summary = drive.sync_remote_via_transport(
            &mock_corrupt,
            &mut graph,
            &own_local,
            Some(&primary_path),
            1,
            ShardMergeReport::default(),
        );

        assert_eq!(summary.mode, SyncMode::RemoteCorrupted);
        assert_ne!(summary.mode, SyncMode::DriveSynced);
        assert!(!summary.pushed_remote);
        assert_eq!(
            mock_corrupt.update_calls.load(Ordering::SeqCst),
            0,
            "Nunca debe sobrescribir un shard remoto corrupto"
        );
        assert_eq!(
            mock_corrupt.create_calls.load(Ordering::SeqCst),
            0,
            "Nunca debe crear un duplicado ante corrupcion remota"
        );
        assert!(summary.merge_report.malformed_lines >= 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn drive_login_followed_by_remote_sync_failure_disables_local_destructive_writes() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Mutex;

        let dir = unique_temp_dir("login_fail_lock");
        let shards_dir = dir.join("shards");
        let primary_path = dir.join("causal_graph.jsonl");
        fs::create_dir_all(&shards_dir).unwrap();

        let cfg = DriveConfig {
            client_id: "client_ok".to_string(),
            client_secret: "secret_ok".to_string(),
            folder_id: "folder_ok".to_string(),
            node_id: "pc_a".to_string(),
            token_path: dir.join("drive_token.json"),
            local_shards_dir: shards_dir.clone(),
        };
        let drive = DriveSyncClient::new(cfg).unwrap();

        // Start in previously-hydrated pre-login local state (e.g. DriveNeedsLogin allowed local mode)
        let mut graph = CausalGraph::new();
        let boot_pre_login = drive
            .hydrate_on_boot_via_transport(None, &mut graph, &primary_path)
            .unwrap();
        assert_eq!(boot_pre_login.mode, SyncMode::DriveNeedsLogin);
        assert!(graph.is_hydrated(), "Antes de drive login estaba en modo local hidratado");

        graph.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "vram_limit",
            vec!["medir vram".into()],
            "tope 1800MB",
            "vid_gpu",
            "pc_a",
        ));
        graph.save_jsonl_atomic(&primary_path, None).unwrap();
        assert_eq!(count_jsonl_records_on_disk(&primary_path), 1);

        // User executes `drive login`, but the immediate remote reconnect fails with HTTP 503!
        let mock_503 = MockDriveTransport {
            list_result: Err("HTTP 503 Service Unavailable tras drive login".to_string()),
            downloads: BTreeMap::new(),
            create_calls: AtomicUsize::new(0),
            update_calls: AtomicUsize::new(0),
            last_updated_id: Mutex::new(None),
        };
        let reconnect = drive
            .reconnect_after_login_via_transport(Some(&mock_503), &mut graph, &primary_path)
            .unwrap();

        assert_eq!(reconnect.mode, SyncMode::BootSyncIncomplete);
        assert!(
            !graph.is_hydrated(),
            "Fallo de sincronizacion tras drive login DEBE deshabilitar hydrated (hydrated=false)"
        );
        assert!(!graph.is_remote_synced());

        // Subsequent destructive local write over primary_path MUST be rejected!
        let write_err = graph.save_jsonl_atomic(&primary_path, None).unwrap_err();
        assert!(write_err.contains("No-Clobber Guard"), "err was: {write_err}");
        assert_eq!(count_jsonl_records_on_disk(&primary_path), 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
