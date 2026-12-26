use eider_inference::nemotron_decision::{
    NemotronDecisionAttentionLayout, NemotronDecisionModel, NemotronDecisionWorkspace,
};
use eider_runtime::decision::{
    DecisionPromptCompiler, DecisionPromptQuestion, DecisionPromptRequest, DecisionRequest,
};
use micromeasure::{
    BenchContext, BenchSampleResult, BenchmarkMainOptions, BenchmarkRuntimeOptions,
    ComparisonPolicy, MeasurementDomain, MetricValue, Throughput, black_box, run_benchmark_main,
};
use serde_json::json;
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};

const PINNED_NVFP4_REVISION: &str = "0fd7092f83574b762c23aef162fe79b1c651b368";
const BRANCH_COUNTS: [usize; 3] = [1, 8, 32];

#[derive(Clone, Copy)]
enum BenchMode {
    OwnQuestion,
    SharedStateCold,
    SharedStateWarm,
}

struct DecisionCase {
    model: Rc<NemotronDecisionModel>,
    workspace: NemotronDecisionWorkspace,
    request: DecisionRequest,
    mode: BenchMode,
}

struct DecisionBench {
    case: Rc<RefCell<DecisionCase>>,
}

impl BenchContext for DecisionBench {
    fn prepare(_num_chunks: usize) -> Self {
        panic!("nemotron35_decision requires its shared model factory")
    }

    fn chunk_size() -> Option<usize> {
        Some(1)
    }
}

impl DecisionCase {
    fn new(model: Rc<NemotronDecisionModel>, request: DecisionRequest, mode: BenchMode) -> Self {
        let mut workspace = model
            .new_workspace(4096)
            .expect("allocate Nemotron Decision workspace");
        let suffixes = request
            .branches
            .iter()
            .map(|b| b.suffix_tokens.as_slice())
            .collect::<Vec<_>>();
        // Warm cuBLASLt plans and (for SharedStateWarm) populate the shared-state KV cache.
        match mode {
            BenchMode::OwnQuestion => {
                model
                    .score_own_question_wave(&mut workspace, &request.prefix_tokens, &suffixes)
                    .expect("warm own-question wave");
            }
            BenchMode::SharedStateCold | BenchMode::SharedStateWarm => {
                model
                    .score_shared_state_wave(&mut workspace, &request.prefix_tokens, &suffixes)
                    .expect("warm shared-state wave");
            }
        }
        Self {
            model,
            workspace,
            request,
            mode,
        }
    }

    fn run(&mut self) -> BenchSampleResult {
        let suffixes = self
            .request
            .branches
            .iter()
            .map(|b| b.suffix_tokens.as_slice())
            .collect::<Vec<_>>();
        if matches!(self.mode, BenchMode::SharedStateCold) {
            self.workspace.clear_cached_prefix();
        }
        let started = Instant::now();
        let outputs = match self.mode {
            BenchMode::OwnQuestion => self
                .model
                .score_own_question_wave(
                    &mut self.workspace,
                    &self.request.prefix_tokens,
                    &suffixes,
                )
                .expect("own-question wave"),
            BenchMode::SharedStateCold | BenchMode::SharedStateWarm => self
                .model
                .score_shared_state_wave(
                    &mut self.workspace,
                    &self.request.prefix_tokens,
                    &suffixes,
                )
                .expect("shared-state wave"),
        };
        let elapsed = started.elapsed();
        black_box(&outputs);

        let branches = self.request.branches.len();
        let total_tokens = match self.mode {
            BenchMode::OwnQuestion => self
                .request
                .branches
                .iter()
                .map(|b| self.request.prefix_tokens.len() + b.suffix_tokens.len())
                .sum::<usize>(),
            BenchMode::SharedStateCold => self.request.logical_input_tokens(),
            BenchMode::SharedStateWarm => self
                .request
                .branches
                .iter()
                .map(|b| b.suffix_tokens.len())
                .sum::<usize>(),
        };

        BenchSampleResult::operations(branches as u64)
            .push_metric(MetricValue::new(
                "wave_ms",
                elapsed.as_secs_f64() * 1000.0,
                "ms",
            ))
            .push_metric(MetricValue::new(
                "effective_tok_s",
                total_tokens as f64 / elapsed.as_secs_f64().max(1e-9),
                "tok/s",
            ))
            .push_metric(MetricValue::new(
                "workspace_mib",
                self.workspace.device_bytes() as f64 / (1024.0 * 1024.0),
                "MiB",
            ))
    }
}

fn decision_sample(bench: &mut DecisionBench, _count: usize, _chunk: usize) -> BenchSampleResult {
    bench.case.borrow_mut().run()
}

fn model_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("NEMOTRON_DECISION_MODEL") {
        return PathBuf::from(dir);
    }
    let hf_cache = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let hf_home = std::env::var_os("HF_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    let cache = std::env::var_os("XDG_CACHE_HOME")
                        .map(PathBuf::from)
                        .unwrap_or_else(|| {
                            PathBuf::from(std::env::var_os("HOME").expect("HOME must be set"))
                                .join(".cache")
                        });
                    cache.join("huggingface")
                });
            hf_home.join("hub")
        });
    hf_cache
        .join("models--nvidia--NVIDIA-Nemotron-3.5-Decision-8B-NVFP4")
        .join("snapshots")
        .join(PINNED_NVFP4_REVISION)
}

fn build_request(
    compiler: &DecisionPromptCompiler,
    state_repeats: usize,
    count: usize,
) -> DecisionRequest {
    let state =
        "The production checkout service has been returning HTTP 503 errors for all customers \
        since 09:15 UTC after the database failover completed. Payments are failing and support \
        tickets are spiking across every region. "
            .repeat(state_repeats);
    let questions = (0..count)
        .map(|i| match i % 3 {
            0 => (
                format!("urgent_{i}"),
                DecisionPromptQuestion::Noul {
                    instructions: json!("Does this incident require immediate escalation?"),
                    true_description: "Yes".to_string(),
                    false_description: "No".to_string(),
                },
            ),
            1 => (
                format!("team_{i}"),
                DecisionPromptQuestion::Choice {
                    instructions: json!("Which team should own this incident?"),
                    options: vec![
                        (
                            "billing".to_string(),
                            Some("Invoices and pricing".to_string()),
                        ),
                        (
                            "operations".to_string(),
                            Some("Service outages and SRE".to_string()),
                        ),
                        (
                            "marketing".to_string(),
                            Some("Campaigns and email".to_string()),
                        ),
                    ],
                },
            ),
            _ => (
                format!("severity_{i}"),
                DecisionPromptQuestion::Score {
                    instructions: json!("How severe is the customer impact?"),
                    levels: vec![
                        "Minor".to_string(),
                        "Degraded".to_string(),
                        "Outage".to_string(),
                    ],
                },
            ),
        })
        .collect();
    compiler
        .prepare(DecisionPromptRequest {
            state: json!({ "incident": state }),
            questions,
        })
        .expect("compile benchmark decision request")
}

fn validate_correctness(model: &NemotronDecisionModel, compiler: &DecisionPromptCompiler) {
    let request = build_request(compiler, 1, 3);
    let suffixes = request
        .branches
        .iter()
        .map(|b| b.suffix_tokens.as_slice())
        .collect::<Vec<_>>();
    let mut ws = model.new_workspace(2048).expect("validation workspace");

    let own = model
        .score_own_question_wave(&mut ws, &request.prefix_tokens, &suffixes)
        .expect("own-question validation");
    let shared_cold = model
        .score_shared_state_wave(&mut ws, &request.prefix_tokens, &suffixes)
        .expect("shared-state cold validation");
    let shared_warm = model
        .score_shared_state_wave(&mut ws, &request.prefix_tokens, &suffixes)
        .expect("shared-state warm validation");

    for (label, outputs) in [
        ("own_question", &own),
        ("shared_cold", &shared_cold),
        ("shared_warm", &shared_warm),
    ] {
        let urgent = model
            .extract_branch_logits(&outputs[0], &request.branches[0].label_token_ids)
            .expect("urgent logits");
        assert!(
            urgent[0] > urgent[1],
            "{label}: expected urgent true > false, got {urgent:?}"
        );
        let team = model
            .extract_branch_logits(&outputs[1], &request.branches[1].label_token_ids)
            .expect("team logits");
        assert!(
            team[1] > team[0] && team[1] > team[2],
            "{label}: expected operations highest, got {team:?}"
        );
        let severity = model
            .extract_branch_logits(&outputs[2], &request.branches[2].label_token_ids)
            .expect("severity logits");
        assert!(
            severity[2] > severity[1] && severity[2] > severity[0],
            "{label}: expected outage highest, got {severity:?}"
        );
    }

    for (branch_idx, (cold, warm)) in shared_cold.iter().zip(&shared_warm).enumerate() {
        let ids = &request.branches[branch_idx].label_token_ids;
        let a = model.extract_branch_logits(cold, ids).unwrap();
        let b = model.extract_branch_logits(warm, ids).unwrap();
        for (&x, &y) in a.iter().zip(&b) {
            assert!(
                (x - y).abs() < 0.05,
                "shared-state cold vs warm mismatch on branch {branch_idx}: {x} vs {y}"
            );
        }
    }
}

fn main() {
    let dir = model_dir();
    let compiler = DecisionPromptCompiler::from_model_dir(&dir)
        .expect("load Nemotron Decision prompt compiler");
    let model = Rc::new(
        NemotronDecisionModel::load(
            &dir,
            Some(NemotronDecisionAttentionLayout::StateSeesNoQuestions),
        )
        .expect("load Nemotron Decision model"),
    );

    validate_correctness(&model, &compiler);

    run_benchmark_main(
        BenchmarkMainOptions {
            suite: Some("nemotron35-decision".to_string()),
            comparison_policy: ComparisonPolicy::None,
            save_results: true,
            runtime: BenchmarkRuntimeOptions {
                warm_up_duration: Duration::from_millis(100),
                benchmark_duration: Duration::from_secs(2),
                min_samples: 3,
                max_samples: 5,
            },
            ..BenchmarkMainOptions::default()
        },
        |runner| {
            for (group_name, state_repeats) in [
                ("Nemotron 3.5 Decision short state (~100 tok)", 1usize),
                ("Nemotron 3.5 Decision long state (~1000 tok)", 25usize),
            ] {
                runner.group::<DecisionBench>(group_name, |group| {
                    let group = group
                        .throughput(Throughput::per_operation(1, "questions"))
                        .measurement_domain(MeasurementDomain::Gpu);
                    for branches in BRANCH_COUNTS {
                        let request = build_request(&compiler, state_repeats, branches);
                        let prefix_len = request.prefix_tokens.len();
                        for (mode_name, mode) in [
                            ("own_question", BenchMode::OwnQuestion),
                            ("shared_cold", BenchMode::SharedStateCold),
                            ("shared_warm", BenchMode::SharedStateWarm),
                        ] {
                            let model = Rc::clone(&model);
                            let req = request.clone();
                            let factory = move || DecisionBench {
                                case: Rc::new(RefCell::new(DecisionCase::new(
                                    Rc::clone(&model),
                                    req.clone(),
                                    mode,
                                ))),
                            };
                            group.factory(&factory).bench_sample(
                                &format!("{mode_name}_q{branches}_s{prefix_len}"),
                                decision_sample,
                            );
                        }
                    }
                });
            }
        },
    );
}
