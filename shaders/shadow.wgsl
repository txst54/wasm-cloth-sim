struct Lights {
    key_dir:    vec4<f32>,
    key_color:  vec4<f32>,
    fill_dir:   vec4<f32>,
    fill_color: vec4<f32>,
    rim_dir:    vec4<f32>,
    rim_color:  vec4<f32>,
    ambient:    vec4<f32>,
    light_view_proj: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> lights: Lights;

struct VertexInput {
    @location(0) position: vec3<f32>,
}

@vertex
fn vs_main(in: VertexInput) -> @builtin(position) vec4<f32> {
    return lights.light_view_proj * vec4<f32>(in.position, 1.0);
}
