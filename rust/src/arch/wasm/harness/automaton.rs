//! Pure automaton-planner WASM bindings: no rendering, no sim -- just text
//! DSL -> compiled kinematics (JSON) -> per-angle poses (JSON) / SVG export.
//! See `crate::sim::automaton` for the file format and kinematics.

use wasm_bindgen::prelude::*;

use crate::sim::automaton;
use crate::sim::CompiledAutomaton;

/// Parse + compile an automaton `.auto` text file. Returns the compiled
/// automaton as JSON (`{ parts, layers, warnings, ... }`) on success, or
/// throws a JS error with a line-numbered message on invalid input.
#[wasm_bindgen]
pub fn compile_automaton(text: &str) -> Result<String, JsValue> {
    let spec = automaton::parse(text).map_err(|e| JsValue::from_str(&e))?;
    let compiled = automaton::compile(&spec).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string(&compiled).map_err(|e| JsValue::from_str(&format!("failed to serialize result: {e}")))
}

/// Pose a previously-compiled automaton (JSON from [`compile_automaton`]) at
/// a given input-gear angle in radians. Returns JSON
/// `{ parts: [{ id, x, y, rot }], warnings: [...] }`.
#[wasm_bindgen]
pub fn pose_automaton(compiled_json: &str, input_angle: f64) -> Result<String, JsValue> {
    let compiled: CompiledAutomaton = serde_json::from_str(compiled_json)
        .map_err(|e| JsValue::from_str(&format!("invalid compiled automaton JSON: {e}")))?;
    let result = automaton::pose(&compiled, input_angle);
    serde_json::to_string(&result).map_err(|e| JsValue::from_str(&format!("failed to serialize result: {e}")))
}

/// Export a previously-compiled automaton (JSON from [`compile_automaton`])
/// as a laser-cut-ready SVG string, one `<g>` per layer.
#[wasm_bindgen]
pub fn export_automaton_svg(compiled_json: &str) -> Result<String, JsValue> {
    let compiled: CompiledAutomaton = serde_json::from_str(compiled_json)
        .map_err(|e| JsValue::from_str(&format!("invalid compiled automaton JSON: {e}")))?;
    Ok(automaton::export_svg(&compiled))
}
