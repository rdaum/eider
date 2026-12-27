//! GB10 micromeasure benchmark for Dory 2.0 NVFP4 (prefill, CUDA-graph decode,
//! self-speculative `loop_draft`, and hybrid prefix cache restore).

use eider_inference::dory2::{
    Dory2KvCacheMode, Dory2Model, Dory2PrefillWorkspace, Dory2PrefixCache, Dory2Sequence,
};
use micromeasure::{
    BenchContext, BenchSampleResult, BenchmarkMainOptions, BenchmarkRuntimeOptions,
    ComparisonPolicy, MeasurementDomain, MetricValue, Throughput, black_box, run_benchmark_main,
};
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{Duration, Instant};

const PROMPT_IDS: &[u32] = &[
    10, 3263, 1010, 7493, 1395, 1032, 1049, 1055, 1364, 1032, 1050, 1051, 1063, 11, 1010, 10, 1503,
    19464, 1010, 12, 1010,
];
const DECODE_TOKENS: usize = 32;

fn model_dir() -> PathBuf {
    if let Ok(path) = std::env::var("DORY2_NVFP4_MODEL") {
        return PathBuf::from(path);
    }
    PathBuf::from(format!(
        "{}/models/dory-2.0-4b-nvfp4",
        std::env::var("HOME").unwrap_or_default()
    ))
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("non-empty logits")
        .0 as u32
}

#[derive(Clone, Copy)]
enum BenchKind {
    Prefill512,
    Decode32,
    LoopDraft3,
    LoopDraft3Ctx8k,
    PrefixRestore511,
}

struct Dory2Case {
    model: Rc<Dory2Model>,
    ws: Dory2PrefillWorkspace,
    seq: Dory2Sequence,
    cache: Dory2PrefixCache,
    prefill_512: Vec<u32>,
    kind: BenchKind,
}

struct Dory2Bench {
    case: Rc<RefCell<Dory2Case>>,
}

impl BenchContext for Dory2Bench {
    fn prepare(_num_chunks: usize) -> Self {
        panic!("dory2_decode requires its shared model factory")
    }

    fn chunk_size() -> Option<usize> {
        Some(1)
    }
}

impl Dory2Case {
    fn new(model: Rc<Dory2Model>, kind: BenchKind) -> Self {
        let loops = model.config().n_recurrent_loops;
        let enable_spec = loops > 1
            && matches!(
                kind,
                BenchKind::LoopDraft3 | BenchKind::LoopDraft3Ctx8k | BenchKind::PrefixRestore511
            );
        let ws_cap = if matches!(kind, BenchKind::LoopDraft3Ctx8k) {
            2048
        } else {
            512
        };
        let seq_cap = if matches!(kind, BenchKind::LoopDraft3Ctx8k) {
            10_240
        } else {
            2048
        };
        let mut ws = model.new_workspace(ws_cap).expect("workspace");
        let mut seq = model.new_sequence(seq_cap, enable_spec).expect("sequence");
        let mut cache = model.new_prefix_cache(if matches!(kind, BenchKind::LoopDraft3Ctx8k) {
            4 * 1024 * 1024 * 1024
        } else {
            512 * 1024 * 1024
        });
        let prefill_512: Vec<u32> = PROMPT_IDS.iter().copied().cycle().take(512).collect();

        // Warm kernels / CUDA graphs / retained prefix cache before timing.
        match kind {
            BenchKind::Prefill512 => {
                model
                    .prefill(&mut ws, &mut seq, &prefill_512)
                    .expect("warm prefill");
                model.synchronize().expect("sync");
            }
            BenchKind::Decode32 => {
                model
                    .prefill(&mut ws, &mut seq, PROMPT_IDS)
                    .expect("warm prefill");
                let tok = model.argmax_with_logit(&mut seq).expect("argmax").0;
                model.decode(&mut ws, &mut seq, tok).expect("warm decode");
                model.synchronize().expect("sync");
            }
            BenchKind::LoopDraft3 => {
                model
                    .prefill(&mut ws, &mut seq, PROMPT_IDS)
                    .expect("warm prefill");
                let anchor = model.argmax_with_logit(&mut seq).expect("argmax").0;
                let drafted = model
                    .draft_self_speculative(&mut ws, &mut seq, anchor, 3, |logits| {
                        Ok(greedy_argmax(logits))
                    })
                    .expect("warm draft");
                let mut block = vec![anchor];
                block.extend_from_slice(&drafted);
                model
                    .verify_self_speculative(&mut ws, &mut seq, &block)
                    .expect("warm verify");
                model
                    .accept_verified(&mut ws, &mut seq, &block, 1)
                    .expect("warm accept");
                model.synchronize().expect("sync");
            }
            BenchKind::LoopDraft3Ctx8k => {
                // Seed an 8,192-token retained prefix (matching multi-turn Pi context),
                // then warm unaligned 367-token tail prefill and 3-draft verify graphs.
                let prefix_8k: Vec<u32> = PROMPT_IDS.iter().copied().cycle().take(8192).collect();
                for chunk in prefix_8k.chunks(2048) {
                    model
                        .prefill_hidden(&mut ws, &mut seq, chunk)
                        .expect("warm 8k prefix");
                }
                cache
                    .retain(&model, &seq, &prefix_8k)
                    .expect("retain 8k prefix");
                let tail_367: Vec<u32> = PROMPT_IDS.iter().copied().cycle().take(367).collect();
                model
                    .prefill(&mut ws, &mut seq, &tail_367)
                    .expect("warm 367 tail");
                let anchor = model.argmax_with_logit(&mut seq).expect("argmax").0;
                let drafted = model
                    .draft_self_speculative(&mut ws, &mut seq, anchor, 3, |logits| {
                        Ok(greedy_argmax(logits))
                    })
                    .expect("warm 8k draft");
                let mut block = vec![anchor];
                block.extend_from_slice(&drafted);
                model
                    .verify_self_speculative(&mut ws, &mut seq, &block)
                    .expect("warm 8k verify");
                model
                    .accept_verified(&mut ws, &mut seq, &block, 1)
                    .expect("warm 8k accept");
                model.synchronize().expect("sync");
            }
            BenchKind::PrefixRestore511 => {
                model
                    .prefill_hidden(&mut ws, &mut seq, &prefill_512[..511])
                    .expect("warm retain prefill");
                cache
                    .retain(&model, &seq, &prefill_512[..511])
                    .expect("warm retain");
                model.synchronize().expect("sync");
            }
        }
        Self {
            model,
            ws,
            seq,
            cache,
            prefill_512,
            kind,
        }
    }

    fn run(&mut self) -> BenchSampleResult {
        match self.kind {
            BenchKind::Prefill512 => {
                self.seq.reset(&self.model).expect("reset");
                let t0 = Instant::now();
                self.model
                    .prefill(&mut self.ws, &mut self.seq, &self.prefill_512)
                    .expect("prefill 512");
                self.model.synchronize().expect("sync");
                let elapsed = t0.elapsed();
                let tok_s = 512.0 / elapsed.as_secs_f64().max(1e-9);
                BenchSampleResult::operations(512)
                    .push_metric(MetricValue::new(
                        "prefill_ms",
                        elapsed.as_secs_f64() * 1000.0,
                        "ms",
                    ))
                    .push_metric(MetricValue::new("tok_per_s", tok_s, "tok/s"))
            }
            BenchKind::Decode32 => {
                self.seq.reset(&self.model).expect("reset");
                self.model
                    .prefill(&mut self.ws, &mut self.seq, PROMPT_IDS)
                    .expect("prefill");
                let mut tok = self
                    .model
                    .argmax_with_logit(&mut self.seq)
                    .expect("argmax")
                    .0;
                self.model.synchronize().expect("sync");
                let t0 = Instant::now();
                for _ in 0..DECODE_TOKENS {
                    self.model
                        .decode(&mut self.ws, &mut self.seq, tok)
                        .expect("decode");
                    tok = self
                        .model
                        .argmax_with_logit(&mut self.seq)
                        .expect("argmax")
                        .0;
                }
                self.model.synchronize().expect("sync");
                let elapsed = t0.elapsed();
                black_box(tok);
                let tok_s = DECODE_TOKENS as f64 / elapsed.as_secs_f64().max(1e-9);
                BenchSampleResult::operations(DECODE_TOKENS as u64)
                    .push_metric(MetricValue::new(
                        "decode_ms",
                        elapsed.as_secs_f64() * 1000.0,
                        "ms",
                    ))
                    .push_metric(MetricValue::new("tok_per_s", tok_s, "tok/s"))
            }
            BenchKind::LoopDraft3 => {
                self.seq.reset(&self.model).expect("reset");
                self.model
                    .prefill(&mut self.ws, &mut self.seq, PROMPT_IDS)
                    .expect("prefill");
                let mut anchor = self
                    .model
                    .argmax_with_logit(&mut self.seq)
                    .expect("argmax")
                    .0;
                self.model.synchronize().expect("sync");
                let vocab = self.model.config().vocab_size;
                let t0 = Instant::now();
                let mut emitted = 0usize;
                let mut drafted_total = 0usize;
                let mut accepted_total = 0usize;
                while emitted < DECODE_TOKENS {
                    let steps = 3usize.min(DECODE_TOKENS - emitted);
                    let drafted = self
                        .model
                        .draft_self_speculative(&mut self.ws, &mut self.seq, anchor, steps, |l| {
                            Ok(greedy_argmax(l))
                        })
                        .expect("draft");
                    drafted_total += drafted.len();
                    let mut block = Vec::with_capacity(steps + 1);
                    block.push(anchor);
                    block.extend_from_slice(&drafted);
                    self.model
                        .verify_self_speculative(&mut self.ws, &mut self.seq, &block)
                        .expect("verify");
                    let vlogits = self
                        .model
                        .verified_logits_to_host(&self.ws, &self.seq)
                        .expect("vlogits");
                    let mut all_ok = true;
                    let mut round = Vec::with_capacity(steps + 1);
                    for (row, &d) in drafted.iter().enumerate() {
                        let tok = greedy_argmax(&vlogits[row * vocab..(row + 1) * vocab]);
                        round.push(tok);
                        if tok != d {
                            all_ok = false;
                            break;
                        }
                        accepted_total += 1;
                    }
                    let kept = if all_ok {
                        let bonus = greedy_argmax(&vlogits[steps * vocab..(steps + 1) * vocab]);
                        round.push(bonus);
                        steps + 1
                    } else {
                        round.len()
                    };
                    self.model
                        .accept_verified(&mut self.ws, &mut self.seq, &block, kept)
                        .expect("accept");
                    emitted += round.len();
                    anchor = *round.last().unwrap();
                }
                self.model.synchronize().expect("sync");
                let elapsed = t0.elapsed();
                black_box(anchor);
                let tok_s = emitted as f64 / elapsed.as_secs_f64().max(1e-9);
                let accept_pct = if drafted_total > 0 {
                    100.0 * accepted_total as f64 / drafted_total as f64
                } else {
                    0.0
                };
                BenchSampleResult::operations(emitted as u64)
                    .push_metric(MetricValue::new(
                        "decode_ms",
                        elapsed.as_secs_f64() * 1000.0,
                        "ms",
                    ))
                    .push_metric(MetricValue::new("tok_per_s", tok_s, "tok/s"))
                    .push_metric(MetricValue::new("accept_pct", accept_pct, "%"))
            }
            BenchKind::LoopDraft3Ctx8k => {
                self.seq.reset(&self.model).expect("reset");
                let prompt_8559: Vec<u32> = PROMPT_IDS.iter().copied().cycle().take(8559).collect();
                let restored = self
                    .cache
                    .restore(&self.model, &mut self.seq, &prompt_8559)
                    .expect("restore 8k");
                assert_eq!(restored, 8192);
                let tail_t0 = Instant::now();
                self.model
                    .prefill(&mut self.ws, &mut self.seq, &prompt_8559[restored..])
                    .expect("tail prefill 367");
                let mut anchor = self
                    .model
                    .argmax_with_logit(&mut self.seq)
                    .expect("argmax")
                    .0;
                self.model.synchronize().expect("sync");
                let tail_elapsed = tail_t0.elapsed();

                let vocab = self.model.config().vocab_size;
                let t0 = Instant::now();
                let mut emitted = 0usize;
                let mut drafted_total = 0usize;
                let mut accepted_total = 0usize;
                while emitted < DECODE_TOKENS {
                    let steps = 3usize.min(DECODE_TOKENS - emitted);
                    let drafted = self
                        .model
                        .draft_self_speculative(&mut self.ws, &mut self.seq, anchor, steps, |l| {
                            Ok(greedy_argmax(l))
                        })
                        .expect("draft 8k");
                    drafted_total += drafted.len();
                    let mut block = Vec::with_capacity(steps + 1);
                    block.push(anchor);
                    block.extend_from_slice(&drafted);
                    self.model
                        .verify_self_speculative(&mut self.ws, &mut self.seq, &block)
                        .expect("verify 8k");
                    let vlogits = self
                        .model
                        .verified_logits_to_host(&self.ws, &self.seq)
                        .expect("vlogits 8k");
                    let mut all_ok = true;
                    let mut round = Vec::with_capacity(steps + 1);
                    for (row, &d) in drafted.iter().enumerate() {
                        let tok = greedy_argmax(&vlogits[row * vocab..(row + 1) * vocab]);
                        round.push(tok);
                        if tok != d {
                            all_ok = false;
                            break;
                        }
                        accepted_total += 1;
                    }
                    let kept = if all_ok {
                        let bonus = greedy_argmax(&vlogits[steps * vocab..(steps + 1) * vocab]);
                        round.push(bonus);
                        steps + 1
                    } else {
                        round.len()
                    };
                    self.model
                        .accept_verified(&mut self.ws, &mut self.seq, &block, kept)
                        .expect("accept 8k");
                    emitted += round.len();
                    anchor = *round.last().unwrap();
                }
                self.model.synchronize().expect("sync");
                let elapsed = t0.elapsed();
                black_box(anchor);
                let tok_s = emitted as f64 / elapsed.as_secs_f64().max(1e-9);
                let tail_tok_s = 367.0 / tail_elapsed.as_secs_f64().max(1e-9);
                let accept_pct = if drafted_total > 0 {
                    100.0 * accepted_total as f64 / drafted_total as f64
                } else {
                    0.0
                };
                BenchSampleResult::operations(emitted as u64)
                    .push_metric(MetricValue::new(
                        "tail367_ms",
                        tail_elapsed.as_secs_f64() * 1000.0,
                        "ms",
                    ))
                    .push_metric(MetricValue::new("tail367_tok_s", tail_tok_s, "tok/s"))
                    .push_metric(MetricValue::new(
                        "decode_ms",
                        elapsed.as_secs_f64() * 1000.0,
                        "ms",
                    ))
                    .push_metric(MetricValue::new("tok_per_s", tok_s, "tok/s"))
                    .push_metric(MetricValue::new("accept_pct", accept_pct, "%"))
            }
            BenchKind::PrefixRestore511 => {
                self.seq.reset(&self.model).expect("reset");
                let t0 = Instant::now();
                let restored = self
                    .cache
                    .restore(&self.model, &mut self.seq, &self.prefill_512)
                    .expect("restore");
                assert_eq!(restored, 511);
                let elapsed = t0.elapsed();
                BenchSampleResult::operations(1).push_metric(MetricValue::new(
                    "restore_ms",
                    elapsed.as_secs_f64() * 1000.0,
                    "ms",
                ))
            }
        }
    }
}

fn dory2_sample(ctx: &mut Dory2Bench, _count: usize, _chunk: usize) -> BenchSampleResult {
    ctx.case.borrow_mut().run()
}

fn main() {
    let dir = model_dir();
    eprintln!("benchmarking Dory 2.0 NVFP4 at {}", dir.display());

    // Validate correctness on K=4 before timing.
    let model_k4 = Rc::new(
        Dory2Model::load(&dir, Some(4), Some(Dory2KvCacheMode::PerLoop))
            .expect("load Dory 2.0 K=4"),
    );
    {
        let mut ws = model_k4.new_workspace(64).expect("val ws");
        let mut seq = model_k4.new_sequence(128, false).expect("val seq");
        model_k4
            .prefill(&mut ws, &mut seq, PROMPT_IDS)
            .expect("val prefill");
        let top1 = model_k4.argmax_with_logit(&mut seq).expect("val argmax").0;
        assert_eq!(top1, 1784, "Dory 2.0 K=4 validation top-1 mismatch");
    }
    let model_k2 = Rc::new(
        Dory2Model::load(&dir, Some(2), Some(Dory2KvCacheMode::PerLoop))
            .expect("load Dory 2.0 K=2"),
    );
    let model_k1 = Rc::new(
        Dory2Model::load(&dir, Some(1), Some(Dory2KvCacheMode::PerLoop))
            .expect("load Dory 2.0 K=1"),
    );

    run_benchmark_main(
        BenchmarkMainOptions {
            suite: Some("dory2-nvfp4".to_string()),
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
            for (label, model) in [
                ("Dory 2.0 NVFP4 K=1", &model_k1),
                ("Dory 2.0 NVFP4 K=2", &model_k2),
                ("Dory 2.0 NVFP4 K=4", &model_k4),
            ] {
                let loops = model.config().n_recurrent_loops;
                runner.group::<Dory2Bench>(label, |group| {
                    let group = group
                        .throughput(Throughput::per_operation(1, "runs"))
                        .measurement_domain(MeasurementDomain::Gpu);

                    let cases: Vec<(&str, BenchKind)> = if loops == 4 {
                        vec![
                            ("prefill_512", BenchKind::Prefill512),
                            ("decode_32tok", BenchKind::Decode32),
                            ("loop_draft3_32tok", BenchKind::LoopDraft3),
                            ("loop_draft3_ctx8k_32tok", BenchKind::LoopDraft3Ctx8k),
                            ("prefix_restore_511", BenchKind::PrefixRestore511),
                        ]
                    } else if loops > 1 {
                        vec![
                            ("prefill_512", BenchKind::Prefill512),
                            ("decode_32tok", BenchKind::Decode32),
                            ("loop_draft3_32tok", BenchKind::LoopDraft3),
                            ("prefix_restore_511", BenchKind::PrefixRestore511),
                        ]
                    } else {
                        vec![
                            ("prefill_512", BenchKind::Prefill512),
                            ("decode_32tok", BenchKind::Decode32),
                        ]
                    };
                    for (name, kind) in cases {
                        let m = Rc::clone(model);
                        let factory = move || Dory2Bench {
                            case: Rc::new(RefCell::new(Dory2Case::new(Rc::clone(&m), kind))),
                        };
                        group.factory(&factory).bench_sample(name, dory2_sample);
                    }
                });
            }
        },
    );
}
