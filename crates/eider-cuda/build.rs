fn main() {
    use std::path::PathBuf;

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("manifest dir"));
    let workspace_root = manifest_dir
        .parent()
        .and_then(|path| path.parent())
        .expect("eider-cuda is under crates/");
    let default_deps_dir = workspace_root.join(".deps");
    let default_cutlass_dir = default_deps_dir.join("cutlass");
    let default_cutlass_build_dir = default_deps_dir.join("cutlass-build-sm121");

    let cuda_root = std::env::var("CUDA_HOME")
        .or_else(|_| std::env::var("CUDA_PATH"))
        .unwrap_or_else(|_| "/usr/local/cuda-13.0".to_string());
    let cuda_include = format!("{cuda_root}/targets/sbsa-linux/include");
    let cutlass_dir = std::env::var_os("CUTLASS_DIR")
        .map(PathBuf::from)
        .unwrap_or(default_cutlass_dir);
    let cutlass_build_dir = std::env::var_os("CUTLASS_BUILD_DIR")
        .or_else(|| std::env::var_os("BUILD_DIR"))
        .map(PathBuf::from)
        .unwrap_or(default_cutlass_build_dir);
    let auto_setup_cutlass = std::env::var("EIDER_AUTO_SETUP_CUTLASS")
        .is_ok_and(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"));
    let require_cutlass = std::env::var("EIDER_REQUIRE_CUTLASS")
        .is_ok_and(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"));

    let cutlass_include = cutlass_dir.join("include");
    let cutlass_util_include = cutlass_dir.join("tools/util/include");
    let cutlass_common_include = cutlass_dir.join("examples/common");
    let cutlass_generated_include = cutlass_build_dir.join("include");
    let mut cutlass_available = cutlass_include.is_dir()
        && cutlass_util_include.is_dir()
        && cutlass_generated_include.is_dir();

    if !cutlass_available && auto_setup_cutlass {
        let setup_script = workspace_root.join("scripts/setup-cutlass-sm12x.sh");
        let setup_status = std::process::Command::new(&setup_script)
            .env("CUDA_HOME", &cuda_root)
            .env("CUTLASS_DIR", &cutlass_dir)
            .env("CUTLASS_BUILD_DIR", &cutlass_build_dir)
            .status()
            .expect("failed to run scripts/setup-cutlass-sm12x.sh");
        assert!(
            setup_status.success(),
            "scripts/setup-cutlass-sm12x.sh failed"
        );
        cutlass_available = cutlass_include.is_dir()
            && cutlass_util_include.is_dir()
            && cutlass_generated_include.is_dir();
    }

    if !cutlass_available && require_cutlass {
        panic!(
            "CUTLASS is not configured. Run scripts/setup-cutlass-sm12x.sh, source .deps/cutlass-sm12x.env, or set EIDER_AUTO_SETUP_CUTLASS=1"
        );
    }

    if !cutlass_available {
        println!(
            "cargo:warning=CUTLASS sm_121 setup not found; compiling cuBLASLt fallback stub. Run scripts/setup-cutlass-sm12x.sh to enable CUTLASS FP4 decode GEMV."
        );
    }
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR is set by cargo");
    let cuda_oxide = std::env::var_os("CARGO_FEATURE_CUDA_OXIDE").is_some();
    let oracle_object = format!("{out_dir}/fp4_oracle.o");
    let gpu_counters_object = format!("{out_dir}/gpu_counters.o");
    let non_gemm_object = format!("{out_dir}/non_gemm.o");
    let bitnet_object = format!("{out_dir}/bitnet.o");
    let ternary_g64_object = format!("{out_dir}/ternary_g64.o");
    let deepseek4_object = format!("{out_dir}/deepseek4.o");
    let ngram_object = format!("{out_dir}/ngram.o");
    let dory_flash_object = format!("{out_dir}/dory_flash_attention.o");
    let dory_object = format!("{out_dir}/dory.o");
    let dory2_flash_object = format!("{out_dir}/dory2_flash_attention.o");
    let dory2_object = format!("{out_dir}/dory2.o");
    let nemotron_decision_flash_object = format!("{out_dir}/nemotron_decision_flash.o");
    let nemotron_decision_object = format!("{out_dir}/nemotron_decision.o");
    let lfm3_object = format!("{out_dir}/lfm3.o");
    let inkling2_object = format!("{out_dir}/inkling2.o");
    let lfm2_object = format!("{out_dir}/lfm2.o");
    let lilicorr_object = format!("{out_dir}/lilicorr.o");
    let qwen36_gdn_object = format!("{out_dir}/qwen36_gdn.o");
    let qwen38_object = format!("{out_dir}/qwen38.o");
    let gemma4_attention_object = format!("{out_dir}/gemma4_attention.o");
    let sm12x_mma_object = format!("{out_dir}/sm12x_mma.o");
    let sm121_w4a16_object = format!("{out_dir}/sm121_w4a16.o");
    let cutlass_gemv_object = format!("{out_dir}/cutlass_gemv.o");
    let cutlass_grouped_gemm_object = format!("{out_dir}/cutlass_grouped_gemm.o");
    let archive = format!("{out_dir}/libfp4_oracle.a");

    let compile_status = std::process::Command::new("g++")
        .args([
            "-std=c++17",
            "-O2",
            "-I",
            &cuda_include,
            "-c",
            "native/fp4_oracle.cpp",
            "-o",
            &oracle_object,
        ])
        .status()
        .expect("failed to run g++ for fp4 oracle");
    assert!(compile_status.success(), "g++ failed to build fp4 oracle");

    let counters_status = std::process::Command::new("g++")
        .args([
            "-std=c++17",
            "-O2",
            "-I",
            &cuda_include,
            "-c",
            "native/gpu_counters.cpp",
            "-o",
            &gpu_counters_object,
        ])
        .status()
        .expect("failed to run g++ for GPU counters");
    assert!(
        counters_status.success(),
        "g++ failed to build GPU counters"
    );

    // Keep the general-purpose kernels in their own object: this makes CUDA
    // rebuilds predictable while preserving one archive and one FFI surface.
    let mut nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
    nvcc.args([
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        "-arch=sm_121",
        "-I",
        &cuda_include,
        "-c",
        "native/non_gemm.cu",
        "-o",
        &non_gemm_object,
    ]);
    let nvcc_status = nvcc.status().expect("failed to run nvcc for CUDA kernels");
    assert!(nvcc_status.success(), "nvcc failed to build CUDA kernels");

    let mut bitnet_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
    bitnet_nvcc.args([
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        "--generate-code=arch=compute_121a,code=sm_121a",
        "-I",
        &cuda_include,
        "-c",
        "native/bitnet.cu",
        "-o",
        &bitnet_object,
    ]);
    let bitnet_status = bitnet_nvcc
        .status()
        .expect("failed to run nvcc for BitNet kernels");
    assert!(
        bitnet_status.success(),
        "nvcc failed to build BitNet kernels"
    );

    let mut ternary_g64_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
    ternary_g64_nvcc.args([
        "-std=c++17",
        "-O3",
        "--generate-code=arch=compute_121a,code=sm_121a",
        "-I",
        &cuda_include,
        "-c",
        "native/ternary_g64.cu",
        "-o",
        &ternary_g64_object,
    ]);
    let ternary_g64_status = ternary_g64_nvcc
        .status()
        .expect("failed to run nvcc for group-scaled ternary kernels");
    assert!(
        ternary_g64_status.success(),
        "nvcc failed to build group-scaled ternary kernels"
    );

    let mut deepseek4_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
    deepseek4_nvcc.args([
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        "-arch=sm_121",
        "-I",
        &cuda_include,
        "-c",
        "native/deepseek4.cu",
        "-o",
        &deepseek4_object,
    ]);
    let deepseek4_status = deepseek4_nvcc
        .status()
        .expect("failed to run nvcc for DeepSeek V4 kernels");
    assert!(
        deepseek4_status.success(),
        "nvcc failed to build DeepSeek V4 kernels"
    );

    let mut ngram_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
    ngram_nvcc.args([
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        "-arch=sm_121",
        "-I",
        &cuda_include,
        "-c",
        "native/ngram.cu",
        "-o",
        &ngram_object,
    ]);
    let ngram_status = ngram_nvcc
        .status()
        .expect("failed to run nvcc for n-gram embedding kernels");
    assert!(
        ngram_status.success(),
        "nvcc failed to build n-gram embedding kernels"
    );

    if !cuda_oxide {
        let mut qwen36_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
        qwen36_nvcc.args([
            "-std=c++17",
            "-O3",
            "--use_fast_math",
            "-arch=sm_121",
            "-I",
            &cuda_include,
            "-c",
            "native/qwen36_gdn.cu",
            "-o",
            &qwen36_gdn_object,
        ]);
        let qwen36_status = qwen36_nvcc
            .status()
            .expect("failed to run nvcc for Qwen3.6 GDN kernels");
        assert!(
            qwen36_status.success(),
            "nvcc failed to build Qwen3.6 GDN kernels"
        );
    }

    if !cuda_oxide {
        let mut qwen38_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
        qwen38_nvcc.args([
            "-std=c++17",
            "-O3",
            "--use_fast_math",
            "-arch=sm_121",
            "-I",
            &cuda_include,
            "-c",
            "native/qwen38.cu",
            "-o",
            &qwen38_object,
        ]);
        let qwen38_status = qwen38_nvcc
            .status()
            .expect("failed to run nvcc for Qwen3.8 kernels");
        assert!(
            qwen38_status.success(),
            "nvcc failed to build Qwen3.8 kernels"
        );
    }

    let mut gemma4_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
    gemma4_nvcc.args([
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        "--generate-code=arch=compute_121a,code=sm_121a",
        "-I",
        &cuda_include,
        "-c",
        "native/gemma4_attention.cu",
        "-o",
        &gemma4_attention_object,
    ]);
    let gemma4_status = gemma4_nvcc
        .status()
        .expect("failed to run nvcc for Gemma 4 attention kernel");
    assert!(
        gemma4_status.success(),
        "nvcc failed to build Gemma 4 attention kernel"
    );

    // SM12x MMA code uses a separate architecture target and must not inherit
    // the more conservative target used by the general kernels.
    let mut sm12x_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
    sm12x_nvcc.args([
        "-std=c++17",
        "-O3",
        "--use_fast_math",
        "--generate-code=arch=compute_121a,code=sm_121a",
        "-I",
        &cuda_include,
        "-c",
        "native/sm12x_mma.cu",
        "-o",
        &sm12x_mma_object,
    ]);
    let sm12x_status = sm12x_nvcc
        .status()
        .expect("failed to run nvcc for SM12x MMA kernels");
    assert!(
        sm12x_status.success(),
        "nvcc failed to build SM12x MMA kernels"
    );

    let cuda_oxide_target = PathBuf::from(&out_dir).join("cuda-oxide-target");
    let cuda_oxide_artifacts = PathBuf::from(&out_dir).join("cuda-oxide-artifacts");
    if cuda_oxide {
        let repository_cargo_oxide = default_deps_dir.join("cuda-oxide/bin/cargo-oxide");
        let cargo_oxide = std::env::var_os("CARGO_OXIDE")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                if repository_cargo_oxide.is_file() {
                    repository_cargo_oxide
                } else {
                    PathBuf::from("cargo-oxide")
                }
            });
        let backend_dir = workspace_root.join("backends/cuda-oxide");
        let oxide_status = std::process::Command::new(&cargo_oxide)
            .current_dir(&backend_dir)
            .env("RUSTUP_TOOLCHAIN", "nightly-2026-08-28")
            .env_remove("RUSTC")
            .env_remove("RUSTC_WRAPPER")
            .env_remove("RUSTC_WORKSPACE_WRAPPER")
            .env_remove("RUSTDOC")
            .env("CUDA_OXIDE_PTX_DIR", &cuda_oxide_artifacts)
            .args([
                "oxide",
                "build",
                "--arch",
                "sm_121a",
                "--",
                "--release",
                "--target-dir",
            ])
            .arg(&cuda_oxide_target)
            .status()
            .unwrap_or_else(|error| {
                panic!(
                    "failed to run {} for the cuda-oxide backend: {error}. Run scripts/setup-cuda-oxide.sh or set CARGO_OXIDE to an executable path",
                    cargo_oxide.display()
                )
            });
        assert!(oxide_status.success(), "cuda-oxide backend build failed");

        let oxide_ptx = cuda_oxide_artifacts.join("eider_cuda_oxide.ptx");
        let oxide_cubin = PathBuf::from(&out_dir).join("eider_cuda_oxide.cubin");
        let ptxas_status = std::process::Command::new(format!("{cuda_root}/bin/ptxas"))
            .args(["-O3", "--gpu-name", "sm_121a"])
            .arg(&oxide_ptx)
            .arg("--output-file")
            .arg(&oxide_cubin)
            .status()
            .expect("failed to run ptxas for the cuda-oxide backend");
        assert!(
            ptxas_status.success(),
            "ptxas failed to build the cuda-oxide backend"
        );
    } else {
        let mut sm121_w4a16_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
        sm121_w4a16_nvcc.args([
            "-std=c++17",
            "-O3",
            "--use_fast_math",
            "--generate-code=arch=compute_121a,code=sm_121a",
            "-I",
            &cuda_include,
            "-c",
            "native/sm121_w4a16.cu",
            "-o",
            &sm121_w4a16_object,
        ]);
        let sm121_w4a16_status = sm121_w4a16_nvcc
            .status()
            .expect("failed to run nvcc for SM121 W4A16 kernels");
        assert!(
            sm121_w4a16_status.success(),
            "nvcc failed to build SM121 W4A16 kernels"
        );
    }

    if cutlass_available {
        let mut cutlass_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
        cutlass_nvcc.args([
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-DCUTLASS_VERSIONS_GENERATED",
            "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
            "--expt-relaxed-constexpr",
            "-ftemplate-backtrace-limit=0",
            "-DCUTLASS_TEST_LEVEL=0",
            "-DCUTLASS_TEST_ENABLE_CACHED_RESULTS=1",
            "-DCUTLASS_CONV_UNIT_TEST_RIGOROUS_SIZE_ENABLED=1",
            "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
            "-Xcompiler=-fno-strict-aliasing",
            "--generate-code=arch=compute_121a,code=sm_121a",
            "-I",
            &cuda_include,
            "-I",
            cutlass_include
                .to_str()
                .expect("CUTLASS include path is UTF-8"),
            "-I",
            cutlass_util_include
                .to_str()
                .expect("CUTLASS util include path is UTF-8"),
            "-I",
            cutlass_common_include
                .to_str()
                .expect("CUTLASS common include path is UTF-8"),
            "-I",
            cutlass_generated_include
                .to_str()
                .expect("CUTLASS generated include path is UTF-8"),
            "-c",
            "native/cutlass_gemv.cu",
            "-o",
            &cutlass_gemv_object,
        ]);
        let cutlass_status = cutlass_nvcc
            .status()
            .expect("failed to run nvcc for CUTLASS GEMV");
        assert!(
            cutlass_status.success(),
            "nvcc failed to build CUTLASS GEMV"
        );

        let mut grouped_nvcc = std::process::Command::new(format!("{cuda_root}/bin/nvcc"));
        grouped_nvcc.args([
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-DCUTLASS_VERSIONS_GENERATED",
            "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
            "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
            "--expt-relaxed-constexpr",
            "-ftemplate-backtrace-limit=0",
            "-DCUTLASS_TEST_LEVEL=0",
            "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
            "-Xcompiler=-fno-strict-aliasing",
            "--generate-code=arch=compute_121a,code=sm_121a",
            "-I",
            &cuda_include,
            "-I",
            cutlass_include
                .to_str()
                .expect("CUTLASS include path is UTF-8"),
            "-I",
            cutlass_util_include
                .to_str()
                .expect("CUTLASS util include path is UTF-8"),
            "-I",
            cutlass_common_include
                .to_str()
                .expect("CUTLASS common include path is UTF-8"),
            "-I",
            cutlass_generated_include
                .to_str()
                .expect("CUTLASS generated include path is UTF-8"),
            "-c",
            "native/cutlass_grouped_gemm.cu",
            "-o",
            &cutlass_grouped_gemm_object,
        ]);
        let grouped_status = grouped_nvcc
            .status()
            .expect("failed to run nvcc for CUTLASS grouped GEMM");
        assert!(
            grouped_status.success(),
            "nvcc failed to build CUTLASS grouped GEMM"
        );
    } else {
        let stub_status = std::process::Command::new("g++")
            .args([
                "-std=c++17",
                "-O2",
                "-I",
                &cuda_include,
                "-c",
                "native/cutlass_gemv_stub.cpp",
                "-o",
                &cutlass_gemv_object,
            ])
            .status()
            .expect("failed to run g++ for CUTLASS GEMV stub");
        assert!(
            stub_status.success(),
            "g++ failed to build CUTLASS GEMV stub"
        );

        let grouped_stub_status = std::process::Command::new("g++")
            .args([
                "-std=c++17",
                "-O2",
                "-I",
                &cuda_include,
                "-c",
                "native/cutlass_grouped_gemm_stub.cpp",
                "-o",
                &cutlass_grouped_gemm_object,
            ])
            .status()
            .expect("failed to run g++ for CUTLASS grouped GEMM stub");
        assert!(
            grouped_stub_status.success(),
            "g++ failed to build CUTLASS grouped GEMM stub"
        );
    }

    let mut archive_objects = vec![
        dory_object.as_str(),
        dory2_object.as_str(),
        nemotron_decision_object.as_str(),
        lfm2_object.as_str(),
        lfm3_object.as_str(),
        inkling2_object.as_str(),
        oracle_object.as_str(),
        gpu_counters_object.as_str(),
        non_gemm_object.as_str(),
        bitnet_object.as_str(),
        ternary_g64_object.as_str(),
        deepseek4_object.as_str(),
        ngram_object.as_str(),
        gemma4_attention_object.as_str(),
        sm12x_mma_object.as_str(),
        cutlass_gemv_object.as_str(),
        cutlass_grouped_gemm_object.as_str(),
    ];
    let flash_attention = cutlass_include.is_dir();
    println!("cargo:rustc-check-cfg=cfg(eider_flash_attention)");
    if flash_attention {
        println!("cargo:rustc-cfg=eider_flash_attention");
        let status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
            .args([
                "-std=c++17",
                "-O3",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                "--generate-code=arch=compute_121a,code=sm_121a",
                "-I",
            ])
            .arg(&cutlass_include)
            .args([
                "-c",
                "native/dory_flash_attention.cu",
                "-o",
                &dory_flash_object,
            ])
            .status()
            .expect("failed to run nvcc for Dory FlashAttention");
        assert!(status.success(), "nvcc failed to build Dory FlashAttention");
        archive_objects.push(dory_flash_object.as_str());
        let dory2_flash_status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
            .args([
                "-std=c++17",
                "-O3",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                "--generate-code=arch=compute_121a,code=sm_121a",
                "-I",
            ])
            .arg(&cutlass_include)
            .args([
                "-c",
                "native/dory2_flash_attention.cu",
                "-o",
                &dory2_flash_object,
            ])
            .status()
            .expect("failed to run nvcc for Dory 2.0 FlashAttention");
        assert!(
            dory2_flash_status.success(),
            "nvcc failed to build Dory 2.0 FlashAttention"
        );
        archive_objects.push(dory2_flash_object.as_str());
        let nd_flash_status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
            .args([
                "-std=c++17",
                "-O3",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                "--generate-code=arch=compute_121a,code=sm_121a",
                "-I",
            ])
            .arg(&cutlass_include)
            .args([
                "-c",
                "native/nemotron_decision_flash.cu",
                "-o",
                &nemotron_decision_flash_object,
            ])
            .status()
            .expect("failed to run nvcc for Nemotron Decision FlashAttention");
        assert!(
            nd_flash_status.success(),
            "nvcc failed to build Nemotron Decision FlashAttention"
        );
        archive_objects.push(nemotron_decision_flash_object.as_str());
    }
    println!("cargo:rerun-if-changed=native/dory_flash_attention.cu");
    println!("cargo:rerun-if-changed=native/dory2_flash_attention.cu");
    println!("cargo:rerun-if-changed=native/nemotron_decision_flash.cu");
    println!("cargo:rerun-if-changed=native/vendor/flash-attention");
    let nd_status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
        .arg(if flash_attention {
            "-DEIDER_FLASH_ATTENTION=1"
        } else {
            "-DEIDER_FLASH_ATTENTION=0"
        })
        .args([
            "-std=c++17",
            "-O3",
            "--fmad=false",
            "--generate-code=arch=compute_121a,code=sm_121a",
            "-I",
            &cuda_include,
            "-c",
            "native/nemotron_decision.cu",
            "-o",
            &nemotron_decision_object,
        ])
        .status()
        .expect("failed to run nvcc for Nemotron Decision kernels");
    assert!(
        nd_status.success(),
        "nvcc failed to build Nemotron Decision kernels"
    );
    println!("cargo:rerun-if-changed=native/nemotron_decision.cu");
    let dory_status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
        .arg(if flash_attention {
            "-DEIDER_FLASH_ATTENTION=1"
        } else {
            "-DEIDER_FLASH_ATTENTION=0"
        })
        .args([
            "-std=c++17",
            "-O3",
            "--fmad=false",
            "--generate-code=arch=compute_121a,code=sm_121a",
            "-I",
            &cuda_include,
            "-c",
            "native/dory.cu",
            "-o",
            &dory_object,
        ])
        .status()
        .expect("failed to run nvcc for Dory kernels");
    assert!(dory_status.success(), "nvcc failed to build Dory kernels");
    println!("cargo:rerun-if-changed=native/dory.cu");
    let dory2_status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
        .arg(if flash_attention {
            "-DEIDER_FLASH_ATTENTION=1"
        } else {
            "-DEIDER_FLASH_ATTENTION=0"
        })
        .args([
            "-std=c++17",
            "-O3",
            "--fmad=false",
            "--generate-code=arch=compute_121a,code=sm_121a",
            "-I",
            &cuda_include,
            "-c",
            "native/dory2.cu",
            "-o",
            &dory2_object,
        ])
        .status()
        .expect("failed to run nvcc for Dory 2.0 kernels");
    assert!(
        dory2_status.success(),
        "nvcc failed to build Dory 2.0 kernels"
    );
    println!("cargo:rerun-if-changed=native/dory2.cu");
    let lfm2_status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
        .args([
            "-std=c++17",
            "-O3",
            "--generate-code=arch=compute_121a,code=sm_121a",
            "-I",
            &cuda_include,
            "-c",
            "native/lfm2.cu",
            "-o",
            &lfm2_object,
        ])
        .status()
        .expect("failed to run nvcc for LFM2 kernels");
    assert!(lfm2_status.success(), "nvcc failed to build LFM2 kernels");
    let lfm3_status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
        .args([
            "-std=c++17",
            "-O3",
            "--generate-code=arch=compute_121a,code=sm_121a",
            "-I",
            &cuda_include,
            "-c",
            "native/lfm3.cu",
            "-o",
            &lfm3_object,
        ])
        .status()
        .expect("failed to run nvcc for LFM3 kernels");
    assert!(lfm3_status.success(), "nvcc failed to build LFM3 kernels");
    let inkling2_status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
        .args([
            "-std=c++17",
            "-O3",
            "--generate-code=arch=compute_121a,code=sm_121a",
            "-I",
            &cuda_include,
            "-c",
            "native/inkling2.cu",
            "-o",
            &inkling2_object,
        ])
        .status()
        .expect("failed to run nvcc for Inkling 2 kernels");
    assert!(
        inkling2_status.success(),
        "nvcc failed to build Inkling 2 kernels"
    );
    let ggml_object = format!("{out_dir}/ggml_blocks.o");
    let ggml_status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
        .args([
            "-std=c++17",
            "-O3",
            "--generate-code=arch=compute_121a,code=sm_121a",
            "-I",
            &cuda_include,
            "-c",
            "native/ggml_blocks.cu",
            "-o",
            &ggml_object,
        ])
        .status()
        .expect("failed to run nvcc for GGML block kernels");
    assert!(
        ggml_status.success(),
        "nvcc failed to build GGML block kernels"
    );
    archive_objects.push(ggml_object.as_str());
    let lilicorr_status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
        .args([
            "-std=c++17",
            "-O3",
            "-arch=sm_121",
            "-I",
            &cuda_include,
            "-c",
            "native/lilicorr.cu",
            "-o",
            &lilicorr_object,
        ])
        .status()
        .expect("failed to run nvcc for LiLiCorr kernels");
    assert!(
        lilicorr_status.success(),
        "nvcc failed to build LiLiCorr kernels"
    );
    archive_objects.push(lilicorr_object.as_str());
    let sink_attention_object = format!("{out_dir}/sink_attention.o");
    let status = std::process::Command::new(format!("{cuda_root}/bin/nvcc"))
        .args([
            "-std=c++17",
            "-O3",
            "-arch=sm_121",
            "-I",
            &cuda_include,
            "-c",
            "native/sink_attention.cu",
            "-o",
            &sink_attention_object,
        ])
        .status()
        .expect("failed to run nvcc for sink attention");
    assert!(status.success(), "nvcc failed to build sink attention");
    archive_objects.push(sink_attention_object.as_str());
    println!("cargo:rerun-if-changed=native/sink_attention.cu");
    if !cuda_oxide {
        archive_objects.push(qwen36_gdn_object.as_str());
        archive_objects.push(qwen38_object.as_str());
        archive_objects.push(sm121_w4a16_object.as_str());
    }
    if std::path::Path::new(&archive).exists() {
        std::fs::remove_file(&archive).expect("failed to replace fp4 oracle archive");
    }
    let archive_status = std::process::Command::new("ar")
        .args(["crs", &archive])
        .args(archive_objects)
        .status()
        .expect("failed to run ar for fp4 oracle");
    assert!(archive_status.success(), "ar failed to archive fp4 oracle");

    println!("cargo:rustc-link-search=native={cuda_root}/targets/sbsa-linux/lib");
    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-lib=static=fp4_oracle");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=cupti");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rerun-if-changed=native/fp4_oracle.cpp");
    println!("cargo:rerun-if-changed=native/gpu_counters.cpp");
    println!("cargo:rerun-if-changed=native/non_gemm.cu");
    println!("cargo:rerun-if-changed=native/nemotron3_ssd.cuh");
    println!("cargo:rerun-if-changed=native/bitnet.cu");
    println!("cargo:rerun-if-changed=native/ternary_g64.cu");
    println!("cargo:rerun-if-changed=native/deepseek4.cu");
    println!("cargo:rerun-if-changed=native/ngram.cu");
    println!("cargo:rerun-if-changed=native/lfm2.cu");
    println!("cargo:rerun-if-changed=native/lfm3.cu");
    println!("cargo:rerun-if-changed=native/inkling2.cu");
    println!("cargo:rerun-if-changed=native/ggml_blocks.cu");
    println!("cargo:rerun-if-changed=native/lilicorr.cu");
    println!("cargo:rerun-if-changed=native/qwen36_gdn.cu");
    println!("cargo:rerun-if-changed=native/qwen38.cu");
    println!("cargo:rerun-if-changed=native/gemma4_attention.cu");
    println!("cargo:rerun-if-changed=native/sm12x_mma.cu");
    println!("cargo:rerun-if-changed=native/sm121_w4a16.cu");
    println!("cargo:rerun-if-changed=../../backends/cuda-oxide/Cargo.toml");
    println!("cargo:rerun-if-changed=../../backends/cuda-oxide/Cargo.lock");
    println!("cargo:rerun-if-changed=../../backends/cuda-oxide/rust-toolchain.toml");
    println!("cargo:rerun-if-changed=../../backends/cuda-oxide/src");
    println!("cargo:rerun-if-changed=native/cutlass_gemv.cu");
    println!("cargo:rerun-if-changed=native/cutlass_gemv_stub.cpp");
    println!("cargo:rerun-if-changed=native/cutlass_grouped_gemm.cu");
    println!("cargo:rerun-if-changed=native/cutlass_grouped_gemm_stub.cpp");
    println!("cargo:rerun-if-changed=native/README.md");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUTLASS_DIR");
    println!("cargo:rerun-if-env-changed=CUTLASS_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=BUILD_DIR");
    println!("cargo:rerun-if-env-changed=EIDER_AUTO_SETUP_CUTLASS");
    println!("cargo:rerun-if-env-changed=EIDER_REQUIRE_CUTLASS");
    println!("cargo:rerun-if-env-changed=CARGO_OXIDE");
}
