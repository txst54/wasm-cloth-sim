//! Native CLI for headless simulation debugging.

use my_webgpu_app::arch::native::{run_cloth_headless, run_garment_headless, run_paper_headless};
use my_webgpu_app::params::SimParams;

fn load_params(path: Option<&str>) -> SimParams {
    match path {
        Some(p) => {
            let contents = std::fs::read_to_string(p)
                .unwrap_or_else(|e| panic!("Failed to read settings file '{}': {}", p, e));
            serde_json::from_str(&contents)
                .unwrap_or_else(|e| panic!("Failed to parse settings file '{}': {}", p, e))
        }
        None => SimParams::default(),
    }
}

fn print_usage() {
    eprintln!("Usage: native <command> [options]");
    eprintln!();
    eprintln!("Commands:");
    eprintln!("  cloth [options]              Run cloth simulation");
    eprintln!("  paper <cp_file> [options]    Run paper simulation with crease pattern");
    eprintln!("  garment <garment.json> [options]   Run a garment (panels+seams) headless,");
    eprintln!("                               optionally draped over a body OBJ");
    eprintln!("  dump-settings [file]         Dump default settings to JSON file (or stdout)");
    eprintln!();
    eprintln!("Options:");
    eprintln!("  --steps <n>          Number of simulation steps (default: 1000)");
    eprintln!("  --resolution <n>     Grid resolution for mesh (default: 32, or from settings)");
    eprintln!("  --settings <file>    Load simulation parameters from JSON file");
    eprintln!("  --target_angle <n>   Target fold angle in degrees 0-90 (default: 0, paper only)");
    eprintln!("  --body <obj_file>    Body OBJ to drape the garment over (garment only)");
    eprintln!("  --pin <i,j,k>        Comma-separated garment vertex indices to hold fixed (garment only)");
    eprintln!("  --panel-offset <id>:dx,dy,dz   Rigidly translate one panel before simulating (repeatable, garment only)");
    eprintln!();
    eprintln!("Examples:");
    eprintln!("  native cloth --steps 500 --resolution 16");
    eprintln!("  native cloth --settings params.json");
    eprintln!("  native paper crane.cp --steps 2000 --resolution 64");
    eprintln!("  native paper crane.cp --steps 2000 --target_angle 45");
    eprintln!("  native garment shirt.json --body human_body.obj --steps 2000");
    eprintln!("  native dump-settings params.json");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }

    match args[1].as_str() {
        "cloth" => {
            let mut steps = 1000usize;
            let mut resolution = 32usize;
            let mut settings_file: Option<&str> = None;

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--steps" => {
                        i += 1;
                        steps = args.get(i).and_then(|s| s.parse().ok())
                            .expect("--steps requires a number");
                    }
                    "--resolution" => {
                        i += 1;
                        resolution = args.get(i).and_then(|s| s.parse().ok())
                            .expect("--resolution requires a number");
                    }
                    "--settings" => {
                        i += 1;
                        settings_file = args.get(i).map(|s| s.as_str());
                        if settings_file.is_none() {
                            eprintln!("--settings requires a file path");
                            std::process::exit(1);
                        }
                    }
                    other => {
                        eprintln!("Unknown option: {}", other);
                        print_usage();
                        std::process::exit(1);
                    }
                }
                i += 1;
            }

            let params = load_params(settings_file);
            run_cloth_headless(steps, resolution, &params);
        }

        "paper" => {
            let cp_file = args.get(2).expect("Missing crease pattern file");
            let mut steps = 1000usize;
            let mut resolution: Option<usize> = None;
            let mut settings_file: Option<&str> = None;
            let mut target_angle: f32 = 0.0;

            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--steps" => {
                        i += 1;
                        steps = args.get(i).and_then(|s| s.parse().ok())
                            .expect("--steps requires a number");
                    }
                    "--resolution" => {
                        i += 1;
                        resolution = Some(args.get(i).and_then(|s| s.parse().ok())
                            .expect("--resolution requires a number"));
                    }
                    "--settings" => {
                        i += 1;
                        settings_file = args.get(i).map(|s| s.as_str());
                        if settings_file.is_none() {
                            eprintln!("--settings requires a file path");
                            std::process::exit(1);
                        }
                    }
                    "--target_angle" => {
                        i += 1;
                        target_angle = args.get(i).and_then(|s| s.parse().ok())
                            .expect("--target_angle requires a number (0-90)");
                        if target_angle < 0.0 || target_angle > 90.0 {
                            eprintln!("--target_angle must be between 0 and 90 degrees");
                            std::process::exit(1);
                        }
                    }
                    other => {
                        eprintln!("Unknown option: {}", other);
                        print_usage();
                        std::process::exit(1);
                    }
                }
                i += 1;
            }

            let cp_data = std::fs::read_to_string(cp_file)
                .expect("Failed to read crease pattern file");
            let mut params = load_params(settings_file);
            if let Some(res) = resolution {
                params.resolution = res as u32;
            }
            run_paper_headless(&cp_data, steps, target_angle, &params);
        }

        "garment" => {
            let garment_file = args.get(2).expect("Missing garment JSON file");
            let mut steps = 1000usize;
            let mut settings_file: Option<&str> = None;
            let mut body_file: Option<&str> = None;
            let mut pinned: Vec<usize> = Vec::new();
            let mut panel_offsets: Vec<(String, [f32; 3])> = Vec::new();

            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--steps" => {
                        i += 1;
                        steps = args.get(i).and_then(|s| s.parse().ok())
                            .expect("--steps requires a number");
                    }
                    "--settings" => {
                        i += 1;
                        settings_file = args.get(i).map(|s| s.as_str());
                        if settings_file.is_none() {
                            eprintln!("--settings requires a file path");
                            std::process::exit(1);
                        }
                    }
                    "--body" => {
                        i += 1;
                        body_file = args.get(i).map(|s| s.as_str());
                        if body_file.is_none() {
                            eprintln!("--body requires a file path");
                            std::process::exit(1);
                        }
                    }
                    "--pin" => {
                        i += 1;
                        let list = args.get(i).unwrap_or_else(|| {
                            eprintln!("--pin requires a comma-separated list of indices");
                            std::process::exit(1);
                        });
                        pinned = list.split(',')
                            .filter(|s| !s.is_empty())
                            .map(|s| s.parse().unwrap_or_else(|_| panic!("invalid --pin index: {s}")))
                            .collect();
                    }
                    "--panel-offset" => {
                        i += 1;
                        let spec = args.get(i).unwrap_or_else(|| {
                            eprintln!("--panel-offset requires <panel_id>:dx,dy,dz");
                            std::process::exit(1);
                        });
                        let (id, coords) = spec.split_once(':').unwrap_or_else(|| {
                            eprintln!("--panel-offset must be <panel_id>:dx,dy,dz, got '{spec}'");
                            std::process::exit(1);
                        });
                        let parts: Vec<f32> = coords.split(',')
                            .map(|s| s.parse().unwrap_or_else(|_| panic!("invalid --panel-offset coordinate in '{spec}'")))
                            .collect();
                        if parts.len() != 3 {
                            eprintln!("--panel-offset needs exactly 3 comma-separated numbers, got '{spec}'");
                            std::process::exit(1);
                        }
                        panel_offsets.push((id.to_string(), [parts[0], parts[1], parts[2]]));
                    }
                    other => {
                        eprintln!("Unknown option: {}", other);
                        print_usage();
                        std::process::exit(1);
                    }
                }
                i += 1;
            }

            let garment_json = std::fs::read_to_string(garment_file)
                .unwrap_or_else(|e| panic!("Failed to read garment file '{}': {}", garment_file, e));
            let body_obj = body_file.map(|p| {
                std::fs::read_to_string(p).unwrap_or_else(|e| panic!("Failed to read body OBJ '{}': {}", p, e))
            });
            let params = load_params(settings_file);
            run_garment_headless(&garment_json, body_obj.as_deref(), steps, &pinned, &panel_offsets, &params);
        }

        "dump-settings" => {
            let params = SimParams::default();
            let json = serde_json::to_string_pretty(&params)
                .expect("Failed to serialize settings");

            match args.get(2) {
                Some(path) => {
                    std::fs::write(path, &json)
                        .unwrap_or_else(|e| panic!("Failed to write '{}': {}", path, e));
                    eprintln!("Default settings written to: {}", path);
                }
                None => {
                    println!("{}", json);
                }
            }
        }

        "--help" | "-h" | "help" => {
            print_usage();
        }

        other => {
            eprintln!("Unknown command: {}", other);
            print_usage();
            std::process::exit(1);
        }
    }
}
