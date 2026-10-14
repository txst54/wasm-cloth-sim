//! Pure garment-geometry WASM bindings: no rendering, no sim -- just
//! `GarmentSpec` (2D panels + seams) -> `MeshedGarment` (JSON in, JSON out).
//! Used by both the 2D garment designer (live preview while authoring) and
//! the body-fit page (building the initial mesh before placement/pinning).

use wasm_bindgen::prelude::*;

use crate::sim::garment::{build_garment, GarmentSpec};

/// Build a garment from its JSON spec (see `crate::sim::garment` docs for the
/// shape) and return the meshed result as JSON (`MeshedGarment`: positions,
/// faces, seam_edges, panel_ranges). Throws a JS error with a readable
/// message on invalid input (bad JSON, non-contiguous seam chain, degenerate
/// panel, ...).
#[wasm_bindgen]
pub fn mesh_garment(spec_json: &str) -> Result<String, JsValue> {
    let spec: GarmentSpec = serde_json::from_str(spec_json)
        .map_err(|e| JsValue::from_str(&format!("invalid garment JSON: {e}")))?;
    let meshed = build_garment(&spec).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string(&meshed)
        .map_err(|e| JsValue::from_str(&format!("failed to serialize result: {e}")))
}
