use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/kernels.cu");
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
