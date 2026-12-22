use std::env;
use std::path::PathBuf;
use std::process::Command;

fn compile_c(src: &str, obj: &PathBuf, extra_flags: &[&str]) {
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let mut cmd = Command::new(&cc);
    cmd.arg("-O3")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-fPIC")
        .arg("-c")
        .arg(src)
        .arg("-o")
        .arg(obj);
    for f in extra_flags {
        cmd.arg(f);
    }
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke C compiler `{cc}`: {e}"));
    assert!(status.success(), "C compilation failed for {src}");
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    println!("cargo:rerun-if-changed=csrc/net_helpers.c");
    println!("cargo:rerun-if-changed=csrc/rdma_shim.h");
    println!("cargo:rerun-if-changed=csrc/rdma_shim.c");

    let mut objs = Vec::new();

    let net_obj = out_dir.join("net_helpers.o");
    compile_c("csrc/net_helpers.c", &net_obj, &[]);
    objs.push(net_obj);

    let rdma_enabled = env::var("CARGO_FEATURE_RDMA").is_ok();
    if rdma_enabled {
        let rdma_obj = out_dir.join("rdma_shim.o");
        compile_c("csrc/rdma_shim.c", &rdma_obj, &["-Icsrc"]);
        objs.push(rdma_obj);
    }

    let lib_path = out_dir.join("libcluster_shims.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&lib_path);
    for o in &objs {
        ar.arg(o);
    }
    let status = ar.status().expect("failed to invoke `ar`");
    assert!(status.success(), "`ar` failed to archive libcluster_shims.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=cluster_shims");
    if rdma_enabled {
        println!("cargo:rustc-link-lib=ibverbs");
    }
}
