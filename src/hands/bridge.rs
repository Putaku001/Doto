use crate::brain::guardrail::check_json_no_python;
use crate::hands::KillSwitch;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static NEXT_RPC_ID: AtomicU64 = AtomicU64::new(1);

/// Declarative, character-agnostic 3D artist tool call executed over the Live IPC bridge.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BridgeToolCall {
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeHealth {
    pub online: bool,
    pub endpoint: String,
    pub blender_version: Option<String>,
    pub object_count: usize,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SceneObject {
    pub name: String,
    #[serde(rename = "type", default)]
    pub obj_type: String,
    #[serde(default)]
    pub location: Vec<f32>,
    #[serde(default)]
    pub rotation_deg: Vec<f32>,
    #[serde(default)]
    pub dimensions: Vec<f32>,
    #[serde(default)]
    pub bbox_min: Vec<f32>,
    #[serde(default)]
    pub bbox_max: Vec<f32>,
    #[serde(default)]
    pub verts: usize,
    #[serde(default)]
    pub faces: usize,
    #[serde(default)]
    pub modifiers: Vec<String>,
    #[serde(default)]
    pub materials: Vec<String>,
    #[serde(default)]
    pub group: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TechnicalMeshMetrics {
    #[serde(default)]
    pub total_triangles: usize,
    #[serde(default)]
    pub total_vertices: usize,
    #[serde(default)]
    pub non_manifold_edges_count: usize,
    #[serde(default)]
    pub flipped_normals_count: usize,
    #[serde(default)]
    pub actual_height_m: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProductionReadiness {
    pub actual_height_m: f32,
    pub target_height_m: f32,
    pub height_error_cm: f32,
    pub total_triangles: usize,
    pub total_vertices: usize,
    pub floating_objects_count: usize,
    pub non_manifold_edges_count: usize,
    pub flipped_normals_count: usize,
    pub ready_for_render_video: bool,
    pub render_video_issues: Vec<String>,
    pub ready_for_game_engine: bool,
    pub game_engine_issues: Vec<String>,
    pub ready_for_3d_print: bool,
    pub print_3d_issues: Vec<String>,
}

/// Evaluates objective production readiness for Video/Render, Game Engine, and 3D Printing
/// strictly from real Blender `bmesh` technical metrics (0% subjective).
pub fn evaluate_production_readiness(
    metrics: &TechnicalMeshMetrics,
    floating_objects: &[String],
    target_height_m: f32,
) -> ProductionReadiness {
    let height_error_cm = ((metrics.actual_height_m - target_height_m).abs() * 100.0 * 10.0).round() / 10.0;

    let mut render_issues = Vec::new();
    if metrics.total_triangles == 0 {
        render_issues.push("Escena vacia (0 triangulos).".to_string());
    }
    if !floating_objects.is_empty() {
        render_issues.push(format!("Piezas flotantes desconectadas: {:?}", floating_objects));
    }
    if metrics.flipped_normals_count > 0 {
        render_issues.push(format!(
            "{} caras con normales invertidas.",
            metrics.flipped_normals_count
        ));
    }
    if target_height_m > 0.1 && height_error_cm > 12.0 {
        render_issues.push(format!(
            "Altura real ({:.2}m) difiere en {:.1}cm de la altura objetivo ({:.2}m).",
            metrics.actual_height_m, height_error_cm, target_height_m
        ));
    }

    let mut game_issues = render_issues.clone();
    if metrics.total_triangles > 150_000 {
        game_issues.push(format!(
            "Conteo de triangulos alto para tiempo real ({} > 150,000); aplicar Decimate/Retopology.",
            metrics.total_triangles
        ));
    }

    let mut print_issues = render_issues.clone();
    if metrics.non_manifold_edges_count > 0 {
        print_issues.push(format!(
            "{} aristas non-manifold abiertas (requiere cerrar malla/Solidify aplicado y Boolean Union para impresion 3D).",
            metrics.non_manifold_edges_count
        ));
    }

    ProductionReadiness {
        actual_height_m: metrics.actual_height_m,
        target_height_m,
        height_error_cm,
        total_triangles: metrics.total_triangles,
        total_vertices: metrics.total_vertices,
        floating_objects_count: floating_objects.len(),
        non_manifold_edges_count: metrics.non_manifold_edges_count,
        flipped_normals_count: metrics.flipped_normals_count,
        ready_for_render_video: render_issues.is_empty(),
        render_video_issues: render_issues,
        ready_for_game_engine: game_issues.is_empty(),
        game_engine_issues: game_issues,
        ready_for_3d_print: print_issues.is_empty(),
        print_3d_issues: print_issues,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SceneState {
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub active_object: Option<String>,
    #[serde(default)]
    pub object_count: usize,
    #[serde(default)]
    pub objects: Vec<SceneObject>,
    #[serde(default)]
    pub anchors: Value,
    #[serde(default)]
    pub technical_metrics: TechnicalMeshMetrics,
}

impl SceneState {
    pub fn object_names(&self) -> Vec<String> {
        self.objects.iter().map(|o| o.name.clone()).collect()
    }

    /// Formats a compact summary of every object and its world bounding box for LLM spatial grounding.
    pub fn spatial_summary_for_llm(&self) -> String {
        if self.objects.is_empty() {
            return "Escena vacia (0 objetos). El piso esta en Z=0.0.".to_string();
        }
        let mut lines = Vec::with_capacity(self.objects.len());
        for o in &self.objects {
            let min_s = format_vec3(&o.bbox_min);
            let max_s = format_vec3(&o.bbox_max);
            let mods = if o.modifiers.is_empty() {
                String::new()
            } else {
                format!(" mods=[{}]", o.modifiers.join(","))
            };
            let mats = if o.materials.is_empty() {
                String::new()
            } else {
                format!(" mats=[{}]", o.materials.join(","))
            };
            lines.push(format!(
                "- {} ({}, {}v): bbox_min={} bbox_max={}{}{}",
                o.name, o.obj_type, o.verts, min_s, max_s, mods, mats
            ));
        }
        lines.join("\n")
    }
}

fn format_vec3(v: &[f32]) -> String {
    if v.len() >= 3 {
        format!("[{:.2},{:.2},{:.2}]", v[0], v[1], v[2])
    } else {
        "[0,0,0]".to_string()
    }
}

/// Allowed IPC methods exposed by `bridge/doto_bridge.py`.
pub const ALLOWED_BRIDGE_METHODS: &[&str] = &[
    "ping",
    "get_scene_state",
    "reset_scene",
    "enter_practice_sandbox",
    "exit_practice_sandbox",
    "delete_object",
    "checkpoint_undo",
    "restore_checkpoint",
    "load_reference_image",
    // v3.2 Studio anatomical base, body-extracted garments, 3-layer hair & dual shading
    "load_or_build_anatomical_base",
    "create_fitted_garment",
    "create_layered_hair",
    "setup_studio_presentation",
    "apply_style_materials",
    // v3.1 Parametric connected anatomy & surface-anchored tools
    "build_parametric_body",
    "add_anime_face_features",
    "attach_part_to_anchor",
    "create_anchored_hair_group",
    "apply_character_palette",
    // Atomic modeling/material tools
    "create_mesh_part",
    "edit_mesh_region",
    "extrude_region",
    "sculpt_deform",
    "add_modifier",
    "apply_modifier",
    "shade_smooth",
    "create_hair_strand",
    "create_toon_material",
    "assign_material",
    "add_inverted_hull_outline",
    "create_armature_and_parent",
    "set_viewport_camera",
    "capture_viewport",
    "save_blend",
];

/// Compact IPC tool documentation injected into the Brain prompt so the 4B model calls
/// real Blender artist tools instead of raw shortcuts or Python code.
pub const BRIDGE_TOOLS_PROMPT: &str = "\
HERRAMIENTAS DE ARTISTA 3D EN BLENDER 5.3 (JSON-RPC IPC - CERO CODIGO PYTHON):\n\
1. build_parametric_body: {\"total_height\":1.65,\"head_to_body_ratio\":6.0,\"chin_sharpness\":0.65,\"jaw_width\":0.85,\"shoulder_width\":1.35,\"waist_ratio\":0.66,\"hip_ratio\":0.96,\"limb_slenderness\":0.85,\"outfit_base\":{\"upper_style\":\"fitted|cape|jacket|robe|armor\",\"lower_style\":\"skirt|tunic|pants|shorts\",\"has_boots\":true,\"cape_length\":0.45,\"skirt_flare\":0.55}}\n\
2. add_anime_face_features: {\"eye_color\":\"#HEX\",\"eye_size\":1.0,\"eye_tilt_deg\":3.0,\"expression\":\"calm|neutral|smile|determined\"}\n\
3. attach_part_to_anchor: {\"name\":\"...\",\"anchor\":\"ear_left|ear_right|scalp_top|forehead|temple_left|back_crown|neck_base|shoulders|chest|waist|hips|back_upper\",\"offset_rel\":[dx,dy,dz],\"scale_rel\":[sx,sy,sz],\"rotation_deg\":[rx,ry,rz],\"mirror_x\":true,\"shape\":\"tapered_ear|cone|sphere|cylinder|torus|ribbon|custom_deform\",\"material_group\":\"skin|accent|outfit_secondary|hair\"}\n\
4. create_anchored_hair_group: {\"skull_cap\":true,\"bangs\":{\"count\":7,\"length\":0.8,\"parting\":\"center|side|full\",\"sweep\":0.2},\"side_locks\":{\"enabled\":true,\"length\":1.6,\"volume\":1.0},\"main_style\":\"twintails|ponytail|long_straight|short_bob|spiky\",\"mount_height\":0.35,\"mount_spread\":0.92,\"length\":3.4,\"volume\":1.1,\"taper\":0.85,\"curl\":0.25,\"strand_count\":5}\n\
5. apply_character_palette: {\"palette\":{\"skin\":\"#HEX\",\"hair\":\"#HEX\",\"eyes\":\"#HEX\",\"outfit_primary\":\"#HEX\",\"outfit_secondary\":\"#HEX\",\"accent\":\"#HEX\",\"leggings\":\"#HEX\",\"boots\":\"#HEX\"},\"outline_thickness\":0.0065,\"add_outline\":true}\n\
6. create_mesh_part / edit_mesh_region / add_modifier / create_hair_strand / create_toon_material / assign_material / add_inverted_hull_outline / create_armature_and_parent";

/// Maximum allowed relative anchor offset (in multiples of `head_radius`) per axis.
pub const MAX_ANCHOR_OFFSET_REL: f32 = 2.5;
/// Maximum Euclidean relative distance before automatic re-anchoring to target surface.
pub const MAX_ANCHOR_EUCLIDEAN_REL: f32 = 1.65;

/// Rust-side anti-floating guardrail mirroring `bridge/doto_bridge.py`:
/// clamps `offset_rel` to `[-2.5, 2.5]` per axis and pulls oversized offsets back to the
/// anchor surface (`<= 0.35 * head_radius`), reporting whether clamping occurred.
pub fn clamp_anchor_offset_rel(raw: [f32; 3]) -> ([f32; 3], bool) {
    let mut clamped = false;
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let v = if raw[i].is_finite() { raw[i] } else { 0.0 };
        let cv = v.clamp(-MAX_ANCHOR_OFFSET_REL, MAX_ANCHOR_OFFSET_REL);
        if (cv - v).abs() > 1e-5 {
            clamped = true;
        }
        out[i] = cv;
    }
    let len = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2]).sqrt();
    if len > MAX_ANCHOR_EUCLIDEAN_REL {
        let scale = 0.35 / len;
        out = [out[0] * scale, out[1] * scale, out[2] * scale];
        clamped = true;
    }
    (out, clamped)
}

/// Computes axis-aligned minimum Euclidean distance between two 3D bounding boxes (`0.0` if overlapping).
pub fn bbox_gap(a_min: &[f32], a_max: &[f32], b_min: &[f32], b_max: &[f32]) -> f32 {
    if a_min.len() < 3 || a_max.len() < 3 || b_min.len() < 3 || b_max.len() < 3 {
        return 0.0;
    }
    let mut sq = 0.0f32;
    for i in 0..3 {
        let d = if a_max[i] < b_min[i] {
            b_min[i] - a_max[i]
        } else if b_max[i] < a_min[i] {
            a_min[i] - b_max[i]
        } else {
            0.0
        };
        sq += d * d;
    }
    sq.sqrt()
}

/// Verifies spatial connectivity of all visible scene objects from the main body core
/// (`body_torso` / `body_head` / largest component). Returns names of any floating objects
/// separated by more than `max_gap` meters from the connected character graph.
pub fn find_floating_objects(state: &SceneState, max_gap: f32) -> Vec<String> {
    let valid: Vec<&SceneObject> = state
        .objects
        .iter()
        .filter(|o| o.bbox_min.len() >= 3 && o.bbox_max.len() >= 3)
        .collect();
    if valid.len() <= 1 {
        return Vec::new();
    }

    let root_idx = valid
        .iter()
        .position(|o| o.name == "body_mesh" || o.name == "body_torso" || o.name == "body_head")
        .unwrap_or(0);

    let mut visited = vec![false; valid.len()];
    let mut stack = vec![root_idx];
    visited[root_idx] = true;

    while let Some(cur) = stack.pop() {
        for (nxt, obj) in valid.iter().enumerate() {
            if visited[nxt] {
                continue;
            }
            let gap = bbox_gap(
                &valid[cur].bbox_min,
                &valid[cur].bbox_max,
                &obj.bbox_min,
                &obj.bbox_max,
            );
            if gap <= max_gap {
                visited[nxt] = true;
                stack.push(nxt);
            }
        }
    }

    valid
        .iter()
        .enumerate()
        .filter(|(i, _)| !visited[*i])
        .map(|(_, o)| o.name.clone())
        .collect()
}

#[derive(Debug, Clone)]
pub struct BlenderBridge {
    addr: String,
    timeout: Duration,
    kill_switch: KillSwitch,
}

impl BlenderBridge {
    pub fn from_env(kill_switch: KillSwitch) -> Self {
        let addr = env::var("DOTO_BRIDGE_ADDR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "127.0.0.1:8765".to_string());
        Self::new(addr, kill_switch)
    }

    pub fn new(addr: impl Into<String>, kill_switch: KillSwitch) -> Self {
        Self {
            addr: addr.into(),
            timeout: Duration::from_secs(20),
            kill_switch,
        }
    }

    pub fn endpoint(&self) -> &str {
        &self.addr
    }

    pub fn ping(&self) -> BridgeHealth {
        match self.call_with_timeout("ping", json!({}), Duration::from_secs(2)) {
            Ok(v) => BridgeHealth {
                online: true,
                endpoint: self.addr.clone(),
                blender_version: v
                    .get("blender_version")
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
                object_count: v.get("objects").and_then(Value::as_u64).unwrap_or(0) as usize,
                detail: "OK (Live IPC)".to_string(),
            },
            Err(e) => BridgeHealth {
                online: false,
                endpoint: self.addr.clone(),
                blender_version: None,
                object_count: 0,
                detail: format!("Offline ({e})"),
            },
        }
    }

    pub fn is_online(&self) -> bool {
        self.ping().online
    }

    pub fn call(&self, method: &str, params: Value) -> Result<Value, String> {
        self.kill_switch.check()?;
        if !ALLOWED_BRIDGE_METHODS.contains(&method) {
            return Err(format!("Metodo IPC no permitido: '{method}'"));
        }
        check_json_no_python(&params)
            .map_err(|v| format!("Guardrail anti-Python bloqueo llamada IPC '{method}': {v}"))?;
        self.call_with_timeout(method, params, self.timeout)
    }

    fn call_with_timeout(
        &self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let sock_addr: SocketAddr = self
            .addr
            .parse()
            .map_err(|e| format!("Direccion IPC invalida '{}': {e}", self.addr))?;

        let mut stream = TcpStream::connect_timeout(&sock_addr, timeout.min(Duration::from_secs(3)))
            .map_err(|e| format!("No se pudo conectar al puente IPC de Blender ({}): {e}", self.addr))?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));

        let id = NEXT_RPC_ID.fetch_add(1, Ordering::Relaxed);
        let req = json!({
            "id": id,
            "method": method,
            "params": params
        });
        let mut line = serde_json::to_string(&req)
            .map_err(|e| format!("Error serializando RPC '{method}': {e}"))?;
        line.push('\n');
        stream
            .write_all(line.as_bytes())
            .map_err(|e| format!("Error enviando RPC '{method}': {e}"))?;
        stream
            .flush()
            .map_err(|e| format!("Error flush RPC '{method}': {e}"))?;

        let mut reader = BufReader::new(stream);
        let mut resp_line = String::new();
        reader
            .read_line(&mut resp_line)
            .map_err(|e| format!("Error leyendo respuesta IPC '{method}': {e}"))?;
        if resp_line.trim().is_empty() {
            return Err(format!("El puente IPC cerro la conexion en '{method}'."));
        }

        let resp: Value = serde_json::from_str(&resp_line)
            .map_err(|e| format!("JSON invalido desde puente IPC en '{method}': {e}"))?;

        if resp.get("ok").and_then(Value::as_bool).unwrap_or(false) {
            Ok(resp.get("result").cloned().unwrap_or(Value::Null))
        } else {
            let err = resp
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("Error desconocido en puente IPC");
            Err(format!("Blender IPC '{method}' fallo: {err}"))
        }
    }

    pub fn execute_tool_call(&self, call: &BridgeToolCall) -> Result<Value, String> {
        self.call(call.method.trim(), call.params.clone())
    }

    pub fn execute_tool_batch(&self, calls: &[BridgeToolCall]) -> Result<Vec<Value>, String> {
        let mut results = Vec::with_capacity(calls.len());
        for c in calls {
            self.kill_switch.check()?;
            results.push(self.execute_tool_call(c)?);
        }
        Ok(results)
    }

    pub fn get_scene_state(&self) -> Result<SceneState, String> {
        let val = self.call("get_scene_state", json!({}))?;
        serde_json::from_value(val)
            .map_err(|e| format!("Error parseando SceneState desde puente IPC: {e}"))
    }

    pub fn reset_scene(&self) -> Result<Value, String> {
        self.call(
            "reset_scene",
            json!({ "keep_lights_cam": true, "add_sun_light": true }),
        )
    }

    pub fn delete_objects(&self, names: &[String]) -> Result<Value, String> {
        if names.is_empty() {
            return Ok(json!({ "deleted": [] }));
        }
        self.call("delete_object", json!({ "names": names }))
    }

    pub fn checkpoint(&self, label: &str) -> Result<Value, String> {
        self.call("checkpoint_undo", json!({ "label": label }))
    }

    pub fn restore_checkpoint(&self, label: &str) -> Result<Value, String> {
        self.call("restore_checkpoint", json!({ "label": label }))
    }

    pub fn set_viewport_camera(
        &self,
        view: &str,
        target_object: Option<&str>,
        shading: &str,
        hide_overlays: bool,
    ) -> Result<Value, String> {
        self.call(
            "set_viewport_camera",
            json!({
                "view": view,
                "target_object": target_object,
                "shading": shading,
                "hide_overlays": hide_overlays
            }),
        )
    }

    pub fn save_blend(&self, filepath: &str) -> Result<Value, String> {
        self.call("save_blend", json!({ "filepath": filepath }))
    }

    /// Saves the `.blend` file even after `Ctrl+C` triggered the kill-switch,
    /// guaranteeing partial autosave of completed modeling phases.
    pub fn save_blend_allow_after_stop(&self, filepath: &str) -> Result<Value, String> {
        let params = json!({ "filepath": filepath });
        check_json_no_python(&params)
            .map_err(|v| format!("Guardrail anti-Python bloqueo save_blend: {v}"))?;
        self.call_with_timeout("save_blend", params, Duration::from_secs(15))
    }

    pub fn build_parametric_body(&self, params: Value) -> Result<Value, String> {
        self.call("build_parametric_body", params)
    }

    pub fn add_anime_face_features(&self, params: Value) -> Result<Value, String> {
        self.call("add_anime_face_features", params)
    }

    pub fn attach_part_to_anchor(&self, mut params: Value) -> Result<Value, String> {
        if let Some(obj) = params.as_object_mut() {
            if let Some(arr) = obj.get("offset_rel").and_then(Value::as_array) {
                if arr.len() >= 3 {
                    let raw = [
                        arr[0].as_f64().unwrap_or(0.0) as f32,
                        arr[1].as_f64().unwrap_or(0.0) as f32,
                        arr[2].as_f64().unwrap_or(0.0) as f32,
                    ];
                    let (clamped_off, _) = clamp_anchor_offset_rel(raw);
                    obj.insert("offset_rel".to_string(), json!(clamped_off));
                }
            }
        }
        self.call("attach_part_to_anchor", params)
    }

    pub fn create_anchored_hair_group(&self, params: Value) -> Result<Value, String> {
        self.call("create_anchored_hair_group", params)
    }

    pub fn apply_character_palette(&self, params: Value) -> Result<Value, String> {
        self.call("apply_character_palette", params)
    }

    pub fn load_or_build_anatomical_base(&self, params: Value) -> Result<Value, String> {
        self.call("load_or_build_anatomical_base", params)
    }

    pub fn create_fitted_garment(&self, params: Value) -> Result<Value, String> {
        self.call("create_fitted_garment", params)
    }

    pub fn create_layered_hair(&self, params: Value) -> Result<Value, String> {
        self.call("create_layered_hair", params)
    }

    pub fn setup_studio_presentation(&self, style: &str) -> Result<Value, String> {
        self.call("setup_studio_presentation", json!({ "style": style }))
    }

    pub fn apply_style_materials(&self, params: Value) -> Result<Value, String> {
        self.call("apply_style_materials", params)
    }

    /// Captures a clean, occlusion-free OpenGL viewport JPEG directly from Blender's `VIEW_3D`
    /// even when another window (like Chrome) is in front of Blender.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_viewport_to_file(
        &self,
        filepath: &std::path::Path,
        view: &str,
        target_object: Option<&str>,
        shading: &str,
        hide_overlays: bool,
        width: u32,
        height: u32,
    ) -> Result<crate::eyes::capture::CapturedFrame, String> {
        if let Some(parent) = filepath.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let abs_path = if filepath.is_absolute() {
            filepath.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(filepath))
                .unwrap_or_else(|_| filepath.to_path_buf())
        };
        self.call(
            "capture_viewport",
            json!({
                "filepath": abs_path.to_string_lossy(),
                "view": view,
                "target_object": target_object,
                "shading": shading,
                "hide_overlays": hide_overlays,
                "width": width,
                "height": height
            }),
        )?;
        let img = image::open(&abs_path).map_err(|e| {
            format!(
                "No se pudo leer captura OpenGL de Blender '{}': {e}",
                abs_path.display()
            )
        })?;
        crate::eyes::capture::encode_image_to_frame(
            img,
            width,
            format!("viewport_{view}"),
            Some(abs_path),
        )
    }
}

impl crate::core::ToolAdapter for BlenderBridge {
    fn adapter_name(&self) -> &'static str {
        "blender_live_ipc"
    }

    fn endpoint(&self) -> &str {
        self.endpoint()
    }

    fn is_online(&self) -> bool {
        self.is_online()
    }

    fn invoke(&self, method: &str, params: Value) -> Result<Value, String> {
        self.call(method, params)
    }
}

/// Filters a list of LLM-proposed `BridgeToolCall`s to only allowed methods with zero Python.
pub fn filter_safe_bridge_calls(calls: Vec<BridgeToolCall>) -> Vec<BridgeToolCall> {
    calls
        .into_iter()
        .filter(|c| {
            let m = c.method.trim();
            ALLOWED_BRIDGE_METHODS.contains(&m)
                && m != "reset_scene"
                && check_json_no_python(&c.params).is_ok()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn json_rpc_client_roundtrips_with_mock_tcp_bridge() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let req: Value = serde_json::from_str(&line).unwrap();
                let id = req["id"].clone();
                let method = req["method"].as_str().unwrap_or("");
                let resp = match method {
                    "ping" => json!({
                        "id": id,
                        "ok": true,
                        "result": {"status": "ok", "blender_version": "5.3.0", "objects": 2}
                    }),
                    "get_scene_state" => json!({
                        "id": id,
                        "ok": true,
                        "result": {
                            "mode": "OBJECT",
                            "active_object": "head_base",
                            "object_count": 1,
                            "objects": [{
                                "name": "head_base",
                                "type": "MESH",
                                "location": [0.0, 0.0, 1.5],
                                "rotation_deg": [0.0, 0.0, 0.0],
                                "dimensions": [0.4, 0.4, 0.45],
                                "bbox_min": [-0.2, -0.2, 1.28],
                                "bbox_max": [0.2, 0.2, 1.72],
                                "verts": 382,
                                "faces": 384,
                                "modifiers": ["SUBSURF"],
                                "materials": ["SkinToon"]
                            }]
                        }
                    }),
                    _ => json!({"id": id, "ok": false, "error": "unexpected"}),
                };
                let mut out = serde_json::to_string(&resp).unwrap();
                out.push('\n');
                stream.write_all(out.as_bytes()).unwrap();
            }
        });

        let ks = KillSwitch::new_without_cursor(Arc::new(AtomicBool::new(false)));
        let bridge = BlenderBridge::new(addr.to_string(), ks);

        let health = bridge.ping();
        assert!(health.online);
        assert_eq!(health.blender_version.as_deref(), Some("5.3.0"));
        assert_eq!(health.object_count, 2);

        let state = bridge.get_scene_state().unwrap();
        assert_eq!(state.objects.len(), 1);
        assert_eq!(state.objects[0].name, "head_base");
        assert!(state.spatial_summary_for_llm().contains("head_base"));
        assert!(state.spatial_summary_for_llm().contains("SUBSURF"));

        // Verify disallowed method and Python injection are strictly rejected client-side
        assert!(bridge.call("exec_python", json!({})).is_err());
        assert!(bridge
            .call("create_mesh_part", json!({"name": "import bpy"}))
            .is_err());

        server.join().unwrap();
    }

    #[test]
    fn anchor_offset_guardrail_clamps_floating_offsets_and_detects_disconnected_parts() {
        // Extreme floating coordinate (like Z = +18 head radii) must be clamped & pulled back
        let (safe, was_clamped) = clamp_anchor_offset_rel([0.0, 0.0, 18.0]);
        assert!(was_clamped);
        let dist = (safe[0] * safe[0] + safe[1] * safe[1] + safe[2] * safe[2]).sqrt();
        assert!(
            dist <= 0.40,
            "Clamped floating offset should be re-anchored near surface, got dist={dist}"
        );

        // Reasonable surface offset passes unchanged
        let (ok, ok_clamped) = clamp_anchor_offset_rel([0.2, -0.1, 0.15]);
        assert!(!ok_clamped);
        assert!((ok[0] - 0.2).abs() < 1e-5);

        // Connected scene vs floating piece detection
        let connected = SceneState {
            objects: vec![
                SceneObject {
                    name: "body_torso".into(),
                    bbox_min: vec![-0.2, -0.1, 0.7],
                    bbox_max: vec![0.2, 0.1, 1.32],
                    ..Default::default()
                },
                SceneObject {
                    name: "body_head".into(),
                    bbox_min: vec![-0.12, -0.12, 1.30],
                    bbox_max: vec![0.12, 0.12, 1.65],
                    ..Default::default()
                },
                SceneObject {
                    name: "floating_orb".into(),
                    bbox_min: vec![0.0, 0.0, 3.6],
                    bbox_max: vec![0.2, 0.2, 3.8],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let floating = find_floating_objects(&connected, 0.06);
        assert_eq!(floating, vec!["floating_orb"]);
    }

    #[test]
    fn production_readiness_evaluates_technical_metrics_objectively() {
        let clean_metrics = TechnicalMeshMetrics {
            total_triangles: 42_500,
            total_vertices: 22_100,
            non_manifold_edges_count: 0,
            flipped_normals_count: 0,
            actual_height_m: 1.67,
        };
        let r_ok = evaluate_production_readiness(&clean_metrics, &[], 1.67);
        assert!(r_ok.ready_for_render_video);
        assert!(r_ok.ready_for_game_engine);
        assert!(r_ok.ready_for_3d_print);
        assert!(r_ok.height_error_cm < 0.2);

        let open_metrics = TechnicalMeshMetrics {
            total_triangles: 180_000,
            total_vertices: 95_000,
            non_manifold_edges_count: 24,
            flipped_normals_count: 0,
            actual_height_m: 1.52,
        };
        let r_warn = evaluate_production_readiness(&open_metrics, &[], 1.52);
        assert!(r_warn.ready_for_render_video);
        assert!(!r_warn.ready_for_game_engine);
        assert!(!r_warn.ready_for_3d_print);
        assert!(!r_warn.print_3d_issues.is_empty());
    }
}
