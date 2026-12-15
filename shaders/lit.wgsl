struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal:   vec3<f32>,
    @location(2) color:    vec3<f32>,
}

struct VertexOutput {
    @builtin(position)              clip_position:  vec4<f32>,
    @location(0)                    world_position: vec3<f32>,
    @location(1)                    normal:         vec3<f32>,
    @location(2) @interpolate(flat) color:          vec3<f32>,
}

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
@group(0) @binding(1) var shadow_map: texture_depth_2d;
@group(0) @binding(2) var shadow_samp: sampler_comparison;

struct CameraUniform {
    view_proj: mat4x4<f32>,
    eye:       vec3<f32>,
}
@group(1) @binding(0) var<uniform> camera: CameraUniform;

struct Material { kind: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(2) @binding(0) var<uniform> material: Material;

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position  = camera.view_proj * vec4<f32>(in.position, 1.0);
    out.world_position = in.position;
    out.normal         = in.normal;
    out.color          = in.color;
    return out;
}

fn shadow_factor(world_pos: vec3<f32>, n_dot_l: f32) -> f32 {
    let lp = lights.light_view_proj * vec4<f32>(world_pos, 1.0);
    let p  = lp.xyz / lp.w;
    let uv_raw = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    let uv = clamp(uv_raw, vec2<f32>(0.0), vec2<f32>(1.0));
    let bias = max(0.0025 * (1.0 - n_dot_l), 0.0006);
    let ref_z = clamp(p.z - bias, 0.0, 1.0);

    var acc = 0.0;
    let ts = 1.0 / 4096.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let o = vec2<f32>(f32(dx), f32(dy)) * ts;
            acc = acc + textureSampleCompareLevel(shadow_map, shadow_samp, uv + o, ref_z);
        }
    }
    let pcf = acc / 9.0;

    // Outside the shadow frustum (or behind the far plane): no shadowing.
    let in_bounds = f32(uv_raw.x >= 0.0 && uv_raw.x <= 1.0 &&
                        uv_raw.y >= 0.0 && uv_raw.y <= 1.0 &&
                        p.z >= 0.0 && p.z <= 1.0);
    return mix(1.0, pcf, in_bounds);
}

fn brdf(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, lc: vec3<f32>, base: vec3<f32>, kind: u32) -> vec3<f32> {
    let nl = max(dot(n, l), 0.0);
    var diff = base * lc * nl;
    var spec = vec3<f32>(0.0);
    // if (kind == 1u) {
    //     // Paper: medium specular (matches prior behaviour).
    //     let h = normalize(l + v);
    //     let s = pow(max(dot(n, h), 0.0), 32.0) * 0.5;
    //     spec = lc * s;
    // } else
    if (kind == 2u) {
        // Rigid / marble: tight, strong specular.
        let h = normalize(l + v);
        let s = pow(max(dot(n, h), 0.0), 128.0) * 1.4;
        spec = lc * s;
    }
    return diff + spec;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let v = normalize(camera.eye - in.world_position);
    let n_geo = normalize(in.normal);
    var n = n_geo;
    if (dot(n, v) < 0.0) { n = -n; }
    let base = in.color;
    let kind = material.kind;

    // Shadow bias must be camera-independent: use |n_geo · l|, not the
    // view-flipped normal, otherwise the bias (and thus the shadow edge)
    // shifts as the camera orbits.
    let nl_key_geo = abs(dot(n_geo, lights.key_dir.xyz));
    let sh = shadow_factor(in.world_position, nl_key_geo);

    var color = lights.ambient.rgb * base;
    color = color + brdf(n, v, lights.key_dir.xyz,  lights.key_color.rgb,  base, kind) * sh;
    color = color + brdf(n, v, lights.fill_dir.xyz, lights.fill_color.rgb, base, kind);

    // Rim: silhouette-only soft highlight from behind.
    let rim_n    = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    let rim_face = max(dot(n, lights.rim_dir.xyz), 0.0);
    color = color + lights.rim_color.rgb * rim_n * rim_face * base;

    return vec4<f32>(color, 1.0);
}
