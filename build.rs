use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/kernels.cu");
    println!("cargo:rerun-if-changed=src/vk/shaders");
    if std::env::var_os("CARGO_FEATURE_VK").is_some() {
        vk_shaders();
    }
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let out = std::env::var("OUT_DIR").unwrap();
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    // Target the installed GPU unless CUDA_COMPUTE_CAP is set (e.g. "86" for an RTX 3090).
    let cc = std::env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| {
        let o = Command::new("nvidia-smi").args(["--query-gpu=compute_cap", "--format=csv,noheader"]).output().expect("run nvidia-smi");
        String::from_utf8(o.stdout).unwrap().lines().next().expect("no GPU found").trim().replace('.', "")
    });
    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into());
    let st = Command::new(nvcc)
        .args(["--ptx", "-O3", "--use_fast_math", &format!("-arch=sm_{cc}"), "src/kernels.cu", "-o"])
        .arg(format!("{out}/kernels.ptx"))
        .status()
        .expect("run nvcc");
    assert!(st.success(), "nvcc failed");
}

/// GLSL compute shaders -> SPIR-V with glslc, plus $OUT_DIR/shaders.rs listing them.
/// gemm_q8 is built once per tile height (rows per invocation RI = 1..8), attention for up to 512
/// keys and for up to 5120 (attention_long).
fn vk_shaders() {
    let out = std::env::var("OUT_DIR").unwrap();
    let mut list = String::from("pub const SHADERS: &[(&str, &[u8])] = &[\n");
    let mut names: Vec<_> = std::fs::read_dir("src/vk/shaders").unwrap().map(|e| e.unwrap().path()).collect();
    names.sort();
    for p in names {
        println!("cargo:rerun-if-changed={}", p.display());
        if p.extension().is_none_or(|x| x != "comp") {
            continue;
        }
        let stem = p.file_stem().unwrap().to_str().unwrap().to_string();
        let variants: Vec<(String, Vec<String>)> = if stem == "gemm_q8" || stem == "gemm_q4k" {
            // gemm_q4k.comp also builds the Q5_K kernels (-DQ5)
            let kinds: Vec<(String, Vec<String>)> =
                if stem == "gemm_q4k" { vec![(stem.clone(), vec![]), ("gemm_q5k".into(), vec!["-DQ5".into()])] } else { vec![(stem.clone(), vec![])] };
            kinds
                .into_iter()
                .flat_map(|(s, d)| {
                    (1..=8).flat_map(move |r| {
                        let mut a = d.clone();
                        a.push(format!("-DRI={r}"));
                        let mut b = a.clone();
                        b.push("-DCN=8".into());
                        [(format!("{s}_r{r}"), a), (format!("{s}w_r{r}"), b)]
                    })
                })
                .collect()
        } else if stem == "gemv_q4k" {
            vec![("gemv_q4k".into(), vec![]), ("gemv_q5k".into(), vec!["-DQ5".into()])]
        } else if stem == "attn_tile" {
            vec![("attn_tile".into(), vec!["-DQPW=16".into()])]
        } else if stem == "gemv_q8" {
            vec![(stem.clone(), vec!["-DR=1".into()])]
        } else if stem == "attn_multi" {
            vec![("attn_multi".into(), vec!["-DQPW=8".into(), "-DMAXK=512".into()]), ("attn_multi_long".into(), vec!["-DQPW=1".into(), "-DMAXK=5120".into()])]
        } else if stem == "attention" {
            vec![("attention".into(), vec!["-DMAXK=512".into()]), ("attention_long".into(), vec!["-DMAXK=5120".into()])]
        } else {
            vec![(stem.clone(), vec![])]
        };
        for (name, defs) in variants {
            let st = Command::new("glslc")
                .args(["--target-env=vulkan1.3", "-O", "-fshader-stage=compute", "-Isrc/vk/shaders"])
                .args(&defs)
                .arg(&p)
                .arg("-o")
                .arg(format!("{out}/{name}.spv"))
                .status()
                .expect("run glslc");
            assert!(st.success(), "glslc failed on {}", p.display());
            list += &format!("    (\"{name}\", include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{name}.spv\"))),\n");
        }
    }
    list += "];\n";
    std::fs::write(format!("{out}/shaders.rs"), list).unwrap();
}
