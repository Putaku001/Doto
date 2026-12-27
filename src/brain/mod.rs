pub mod guardrail;
pub mod json_tolerant;
pub mod planner;

use guardrail::{check_json_no_python, check_no_python};
use json_tolerant::sanitize_llm_json_value;
use reqwest::blocking::Client;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::env;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct ImageInput {
    pub mime_type: String,
    pub base64_data: String,
    pub label: String,
}

impl ImageInput {
    pub fn jpeg(base64_data: String, label: impl Into<String>) -> Self {
        Self {
            mime_type: "image/jpeg".to_string(),
            base64_data,
            label: label.into(),
        }
    }

    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.mime_type, self.base64_data)
    }
}

#[derive(Debug, Clone)]
pub struct BrainConfig {
    pub base_url: String,
    pub model: String,
    pub timeout_secs: u64,
    pub max_retries: usize,
}

impl Default for BrainConfig {
    fn default() -> Self {
        let base_url = env::var("DOTO_LLM_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:8080".to_string())
            .trim_end_matches('/')
            .to_string();
        let model = env::var("DOTO_LLM_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "local".to_string());
        Self {
            base_url,
            model,
            timeout_secs: 240,
            max_retries: 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainHealth {
    pub online: bool,
    pub endpoint: String,
    pub loaded_model: Option<String>,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct Brain {
    config: BrainConfig,
    client: Client,
}

impl Brain {
    pub fn new(config: BrainConfig) -> Result<Self, String> {
        let client = Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs))
            .connect_timeout(Duration::from_secs(10))
            .build()
            .map_err(|e| format!("No se pudo inicializar cliente HTTP del Cerebro: {e}"))?;
        Ok(Self { config, client })
    }

    pub fn from_env() -> Result<Self, String> {
        Self::new(BrainConfig::default())
    }

    pub fn endpoint(&self) -> &str {
        &self.config.base_url
    }

    pub fn health(&self) -> BrainHealth {
        let health_url = format!("{}/health", self.config.base_url);
        let resp = self
            .client
            .get(&health_url)
            .timeout(Duration::from_secs(5))
            .send();

        match resp {
            Ok(r) if r.status().is_success() => {
                let loaded_model = self.query_loaded_model();
                BrainHealth {
                    online: true,
                    endpoint: self.config.base_url.clone(),
                    loaded_model,
                    detail: "OK [0 MB VRAM]".to_string(),
                }
            }
            Ok(r) => BrainHealth {
                online: false,
                endpoint: self.config.base_url.clone(),
                loaded_model: None,
                detail: format!("HTTP {}", r.status()),
            },
            Err(e) => BrainHealth {
                online: false,
                endpoint: self.config.base_url.clone(),
                loaded_model: None,
                detail: format!("Sin conexion ({e})"),
            },
        }
    }

    fn query_loaded_model(&self) -> Option<String> {
        let models_url = format!("{}/v1/models", self.config.base_url);
        let resp = self
            .client
            .get(&models_url)
            .timeout(Duration::from_secs(5))
            .send()
            .ok()?;
        let val: Value = resp.json().ok()?;
        val.get("data")?
            .as_array()?
            .first()?
            .get("id")?
            .as_str()
            .map(ToString::to_string)
    }

    /// Sends a multimodal request (text + 0..N base64 images) to llama-server,
    /// enforces `enable_thinking: false`, strips residual `<think>` tags, enforces the
    /// anti-Python guardrail, and retries automatically on JSON or guardrail violations.
    pub fn chat_json<T: DeserializeOwned>(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        images: &[ImageInput],
        max_tokens: u32,
    ) -> Result<T, String> {
        let mut messages = vec![
            json!({
                "role": "system",
                "content": format!(
                    "{system_prompt}\nREGLA INQUEBRANTABLE: Responde en JSON compacto en una sola linea (sin sangria innecesaria). NUNCA escribas codigo de programacion ni comandos de scripting; describe exclusivamente acciones manuales de artista humano en la interfaz grafica de Blender (modos, atajos, menus y mouse)."
                )
            }),
            build_user_message(user_prompt, images),
        ];

        let mut last_error = String::new();
        for attempt in 0..=self.config.max_retries {
            let raw_text = match self.send_chat_request(&messages, max_tokens) {
                Ok(text) => text,
                Err(e) => {
                    last_error = e;
                    eprintln!(
                        "[cerebro] reintento {}/{}: {last_error}",
                        attempt + 1,
                        self.config.max_retries
                    );
                    if attempt < self.config.max_retries {
                        std::thread::sleep(Duration::from_millis(800));
                        continue;
                    }
                    return Err(last_error);
                }
            };
            let cleaned = strip_thinking_tags(&raw_text);

            // Guardrail check on raw model text before parsing
            if let Err(violation) = check_no_python(&cleaned) {
                last_error = format!("Guardrail anti-Python activado: {violation}");
                eprintln!("[cerebro] reintento {}/{}: {last_error}", attempt + 1, self.config.max_retries);
                if attempt < self.config.max_retries {
                    messages.push(json!({"role": "assistant", "content": cleaned}));
                    messages.push(json!({
                        "role": "user",
                        "content": "RECHAZADO POR GUARDARRAIL: detectamos codigo o terminos de scripting prohibidos. Elimina toda mencion de scripting/codigo y reescribe tu respuesta COMPLETA en JSON compacto describiendo UNICAMENTE pasos manuales de interfaz grafica de Blender (modos, atajos de teclado, menus y mouse)."
                    }));
                    continue;
                }
                return Err(last_error);
            }

            let Some(json_slice) = extract_json_block(&cleaned) else {
                last_error = format!(
                    "El Cerebro no devolvio un bloque JSON valido (respuesta: {})",
                    truncate_preview(&cleaned, 180)
                );
                eprintln!("[cerebro] reintento {}/{}: {last_error}", attempt + 1, self.config.max_retries);
                if attempt < self.config.max_retries {
                    messages.push(json!({"role": "assistant", "content": cleaned}));
                    messages.push(json!({
                        "role": "user",
                        "content": "Tu respuesta no contiene un objeto JSON valido. Devuelve UNICAMENTE el objeto JSON solicitado sin explicaciones ni texto adicional y sin codigo Python."
                    }));
                    continue;
                }
                return Err(last_error);
            };

            let parsed_value: Value = match serde_json::from_str(json_slice) {
                Ok(v) => sanitize_llm_json_value(v),
                Err(e) => {
                    last_error = format!("Error parseando JSON del Cerebro: {e}");
                    eprintln!("[cerebro] reintento {}/{}: {last_error}", attempt + 1, self.config.max_retries);
                    if attempt < self.config.max_retries {
                        messages.push(json!({"role": "assistant", "content": cleaned}));
                        messages.push(json!({
                            "role": "user",
                            "content": format!(
                                "El JSON tiene un error de sintaxis ({e}). Corrige la sintaxis y devuelve SOLO JSON valido estricto sin codigo Python."
                            )
                        }));
                        continue;
                    }
                    return Err(last_error);
                }
            };

            if let Err(violation) = check_json_no_python(&parsed_value) {
                last_error = format!("Guardrail anti-Python en JSON: {violation}");
                if attempt < self.config.max_retries {
                    messages.push(json!({"role": "assistant", "content": cleaned}));
                    messages.push(json!({
                        "role": "user",
                        "content": format!(
                            "RECHAZADO POR GUARDARRAIL: {violation}. Elimina toda referencia a Python/bpy/bmesh y reescribe usando SOLO atajos y acciones manuales de Blender GUI en JSON valido."
                        )
                    }));
                    continue;
                }
                return Err(last_error);
            }

            match serde_json::from_value::<T>(parsed_value) {
                Ok(typed) => return Ok(typed),
                Err(e) => {
                    last_error = format!("El JSON no coincide con el esquema esperado: {e}");
                    if attempt < self.config.max_retries {
                        messages.push(json!({"role": "assistant", "content": cleaned}));
                        messages.push(json!({
                            "role": "user",
                            "content": format!(
                                "El JSON no coincide con el esquema requerido ({e}). Ajusta exactamente los nombres y tipos de campo solicitados y responde SOLO con el JSON."
                            )
                        }));
                        continue;
                    }
                    return Err(last_error);
                }
            }
        }

        Err(last_error)
    }

    fn send_chat_request(&self, messages: &[Value], max_tokens: u32) -> Result<String, String> {
        let url = format!("{}/v1/chat/completions", self.config.base_url);
        let body = json!({
            "model": self.config.model,
            "messages": messages,
            "temperature": 0.2,
            "repeat_penalty": 1.08,
            "max_tokens": max_tokens,
            "reasoning_budget": 0,
            "response_format": {
                "type": "json_object"
            },
            "chat_template_kwargs": {
                "enable_thinking": false
            }
        });

        let response = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .map_err(|e| format!("Fallo HTTP hacia llama-server ({url}): {e}"))?;

        let status = response.status();
        let text = response
            .text()
            .map_err(|e| format!("Error leyendo respuesta de llama-server: {e}"))?;

        if !status.is_success() {
            return Err(format!(
                "llama-server devolvio HTTP {status}: {}",
                truncate_preview(&text, 240)
            ));
        }

        let payload: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Respuesta no-JSON de llama-server: {e}"))?;

        let content = payload
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .ok_or_else(|| "Respuesta de llama-server sin choices[0].message.content".to_string())?;

        Ok(content.to_string())
    }
}

fn build_user_message(user_prompt: &str, images: &[ImageInput]) -> Value {
    if images.is_empty() {
        json!({
            "role": "user",
            "content": user_prompt
        })
    } else {
        let mut content = vec![json!({
            "type": "text",
            "text": user_prompt
        })];
        for img in images {
            if !img.label.is_empty() {
                content.push(json!({
                    "type": "text",
                    "text": format!("[Imagen: {}]", img.label)
                }));
            }
            content.push(json!({
                "type": "image_url",
                "image_url": {
                    "url": img.data_url()
                }
            }));
        }
        json!({
            "role": "user",
            "content": content
        })
    }
}

/// Removes any `<think>...</think>` blocks (including unclosed trailing `<think>` blocks)
/// and trims outer markdown code fences so JSON parsing stays reliable.
pub fn strip_thinking_tags(raw: &str) -> String {
    let mut result = raw.to_string();
    loop {
        let lower = result.to_ascii_lowercase();
        let Some(start) = lower.find("<think>") else {
            break;
        };
        if let Some(end_rel) = lower[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            result.replace_range(start..end, "");
        } else {
            result.truncate(start);
            break;
        }
    }
    let trimmed = result.trim();
    if let Some(stripped) = trimmed.strip_prefix("```json") {
        if let Some(inner) = stripped.trim().strip_suffix("```") {
            return inner.trim().to_string();
        }
    }
    if let Some(stripped) = trimmed.strip_prefix("```") {
        if let Some(inner) = stripped.trim().strip_suffix("```") {
            return inner.trim().to_string();
        }
    }
    trimmed.to_string()
}

/// Extracts the outermost balanced JSON object `{...}` or array `[...]` from free text.
pub fn extract_json_block(text: &str) -> Option<&str> {
    let start_obj = text.find('{');
    let start_arr = text.find('[');
    let (start, open, close) = match (start_obj, start_arr) {
        (Some(o), Some(a)) if o <= a => (o, b'{', b'}'),
        (Some(_), Some(a)) => (a, b'[', b']'),
        (Some(o), None) => (o, b'{', b'}'),
        (None, Some(a)) => (a, b'[', b']'),
        (None, None) => return None,
    };

    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;

    for (offset, &b) in bytes[start..].iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }

        match b {
            b'"' => in_string = true,
            c if c == open => depth += 1,
            c if c == close => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&text[start..=start + offset]);
                }
            }
            _ => {}
        }
    }
    None
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let clean = text.replace('\n', " ");
    if clean.chars().count() <= max_chars {
        clean
    } else {
        let prefix: String = clean.chars().take(max_chars).collect();
        format!("{prefix}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_think_blocks_and_extracts_nested_json() {
        let raw = "<think>razonamiento interno con {llaves}</think>\n```json\n{\"ok\": true, \"nested\": {\"a\": \"hola {mundo}\"}}\n```";
        let cleaned = strip_thinking_tags(raw);
        assert!(!cleaned.contains("<think>"));
        let json_str = extract_json_block(&cleaned).unwrap();
        let val: Value = serde_json::from_str(json_str).unwrap();
        assert_eq!(val["ok"], true);
        assert_eq!(val["nested"]["a"], "hola {mundo}");
    }

    #[test]
    fn builds_multimodal_payload_with_multiple_images() {
        let imgs = vec![
            ImageInput::jpeg("AAAA".into(), "antes"),
            ImageInput::jpeg("BBBB".into(), "despues"),
        ];
        let msg = build_user_message("Compara ambas vistas", &imgs);
        let arr = msg["content"].as_array().unwrap();
        assert_eq!(arr.len(), 5);
        assert_eq!(arr[2]["image_url"]["url"], "data:image/jpeg;base64,AAAA");
        assert_eq!(arr[4]["image_url"]["url"], "data:image/jpeg;base64,BBBB");
    }
}
