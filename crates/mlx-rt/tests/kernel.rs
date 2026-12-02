//! Custom Metal kernels (`mlx_rt::fast::MetalKernel`): what fails and where, the count of
//! compilations, kernels shared between threads, and what they compute against the Python MLX of
//! the pinned version (the `kernels` group of tools/make_reference.py, after MLX's own tests of
//! `metal_kernel`).
use std::sync::Arc;

use mlx_rt::fast::{KernelSource, Launch, MetalKernel, TemplateArg};
use mlx_rt::{version, Array, Compiled, Dtype, Worker};

mod support;

use support::Reference;

const ADD: &str = "uint i = thread_position_in_grid.x; out[i] = a[i] + b[i];";

fn add_kernel() -> MetalKernel {
    MetalKernel::new(&KernelSource::new("add", &["a", "b"], &["out"], ADD)).unwrap()
}

fn launch(outputs: &'static [(&'static [i32], Dtype)], n: i32) -> Launch<'static> {
    Launch { grid: [n, 1, 1], threadgroup: [32, 1, 1], outputs, ..Default::default() }
}

#[test]
fn a_kernel_adds() {
    let kernel = add_kernel();
    let a = Array::from_f32(&(0..64).map(|i| i as f32).collect::<Vec<_>>(), &[64]).unwrap();
    let b = Array::full(&[64], 0.5f32).unwrap();
    let out = kernel.call(&[&a, &b], &launch(&[(&[64], Dtype::Float32)], 64)).unwrap();
    let want: Vec<f32> = (0..64).map(|i| i as f32 + 0.5).collect();
    assert_eq!(out[0].to_vec_f32().unwrap(), want);
}

#[test]
fn a_grid_counts_threads_not_threadgroups() {
    // 100 threads in groups of 32: four groups, the last one of 4 threads. `a` has no dimension,
    // so the kernel has it as a reference, not a pointer
    let kernel = MetalKernel::new(&KernelSource::new(
        "positions",
        &["a"],
        &["out"],
        "uint i = thread_position_in_grid.x; out[i] = a + i;",
    ))
    .unwrap();
    let a = Array::scalar(1000u32).unwrap();
    let launch = Launch {
        grid: [100, 1, 1],
        threadgroup: [32, 1, 1],
        outputs: &[(&[100], Dtype::Uint32)],
        ..Default::default()
    };
    let out = kernel.call(&[&a], &launch).unwrap();
    assert_eq!(out[0].to_vec::<u32>().unwrap(), (1000..1100).collect::<Vec<u32>>());
}

#[test]
fn a_source_that_does_not_compile_is_an_error_of_the_evaluation() {
    let kernel = MetalKernel::new(&KernelSource::new(
        "broken",
        &["a"],
        &["out"],
        "uint i = thread_position_in_grid.x; out[i] = a[i] +* 1;",
    ))
    .unwrap();
    let a = Array::zeros(&[8], Dtype::Float32).unwrap();
    let out = kernel.call(&[&a], &launch(&[(&[8], Dtype::Float32)], 8)).unwrap();
    let error = out[0].eval().unwrap_err();
    println!("{error}");
    assert!(!error.message().is_empty());
    // the thread carries on: other work evaluates afterwards
    let fine = add_kernel().call(&[&a, &a], &launch(&[(&[8], Dtype::Float32)], 8)).unwrap();
    assert_eq!(fine[0].to_vec_f32().unwrap(), vec![0.0; 8]);
    assert_eq!(a.add(&a).unwrap().sum(None, false).unwrap().item_f32().unwrap(), 0.0);
}

#[test]
fn wrong_arguments_are_errors_of_the_call() {
    let kernel = add_kernel();
    let a = Array::zeros(&[8], Dtype::Float32).unwrap();
    let error = kernel.call(&[&a], &launch(&[(&[8], Dtype::Float32)], 8)).unwrap_err();
    assert!(error.message().contains("1 inputs given, 2 named"), "{error}");
    // no output shape
    let error = kernel.call(&[&a, &a], &launch(&[], 8)).unwrap_err();
    assert!(error.message().contains("0 output shapes given, 1 outputs named"), "{error}");
    let error = kernel.call(&[&a, &a], &launch(&[(&[8], Dtype::Float32)], 0)).unwrap_err();
    assert!(error.message().contains("at least 1"), "{error}");
    let template = [("not a name", TemplateArg::Int(1))];
    let error =
        kernel.call(&[&a, &a], &Launch { template: &template, ..launch(&[(&[8], Dtype::Float32)], 8) }).unwrap_err();
    assert!(error.message().contains("not a Metal identifier"), "{error}");
}

#[test]
fn wrong_sources_are_errors_of_new() {
    let no_outputs = KernelSource::new("none", &["a"], &[], "");
    assert!(MetalKernel::new(&no_outputs).unwrap_err().message().contains("no outputs"));
    let bad_name = KernelSource::new("my-kernel", &["a"], &["out"], "");
    assert!(MetalKernel::new(&bad_name).unwrap_err().message().contains("not a Metal identifier"));
    let twice = KernelSource::new("twice", &["a", "a"], &["out"], "");
    assert!(MetalKernel::new(&twice).unwrap_err().message().contains("named twice"));
    let zero = KernelSource::new("zero", &["a"], &["out"], "out[0] = 0;\0");
    assert!(MetalKernel::new(&zero).is_err());
}

#[test]
fn a_threadgroup_too_large_is_an_error_of_the_evaluation() {
    let kernel = add_kernel();
    let a = Array::zeros(&[8], Dtype::Float32).unwrap();
    let launch =
        Launch { grid: [8, 1, 1], threadgroup: [4096, 1, 1], outputs: &[(&[8], Dtype::Float32)], ..Default::default() };
    let out = kernel.call(&[&a, &a], &launch).unwrap();
    let error = out[0].eval().unwrap_err();
    assert!(error.message().contains("hread group size"), "{error}");
}

#[test]
fn compilations_count_instantiations() {
    let kernel = MetalKernel::new(&KernelSource::new(
        "scaled",
        &["a"],
        &["out"],
        "uint i = thread_position_in_grid.x; out[i] = a[i] * N;",
    ))
    .unwrap();
    assert_eq!(kernel.compilations(), 0);
    let a = Array::ones(&[16], Dtype::Float32).unwrap();
    let call = |a: &Array, n: i32, out: Dtype| {
        let shape = [16];
        let outputs = [(&shape[..], out)];
        let template = [("N", TemplateArg::Int(n))];
        let launch = Launch {
            grid: [16, 1, 1],
            threadgroup: [16, 1, 1],
            outputs: &outputs,
            template: &template,
            init_value: None,
        };
        kernel.call(&[a], &launch).unwrap()[0].eval().unwrap();
    };
    call(&a, 2, Dtype::Float32);
    call(&a, 2, Dtype::Float32);
    assert_eq!(kernel.compilations(), 1);
    // a template argument that changes: one more each time, as with one that follows a length
    call(&a, 3, Dtype::Float32);
    call(&a, 4, Dtype::Float32);
    assert_eq!(kernel.compilations(), 3);
    // another input element type, another output element type
    call(&a.astype(Dtype::Float16).unwrap(), 2, Dtype::Float32);
    call(&a, 2, Dtype::Float16);
    assert_eq!(kernel.compilations(), 5);
    // another shape of the same kind is the same instantiation
    let longer = Array::ones(&[32], Dtype::Float32).unwrap();
    call(&longer, 2, Dtype::Float32);
    assert_eq!(kernel.compilations(), 5);
}

#[test]
fn one_kernel_on_several_workers_at_once() {
    let kernel = Arc::new(add_kernel());
    let workers: Vec<Worker> = (0..4).map(|i| Worker::spawn(&format!("kernel {i}")).unwrap()).collect();
    let tickets: Vec<_> = workers
        .iter()
        .enumerate()
        .map(|(w, worker)| {
            let kernel = kernel.clone();
            worker.submit(move || {
                let mut total = 0.0;
                for round in 0..50 {
                    let a = Array::full(&[256], (w * 100 + round) as f32)?;
                    let b = Array::full(&[256], 1.0f32)?;
                    let launch = Launch {
                        grid: [256, 1, 1],
                        threadgroup: [64, 1, 1],
                        outputs: &[(&[256], Dtype::Float32)],
                        ..Default::default()
                    };
                    let out = kernel.call(&[&a, &b], &launch)?;
                    let values = out[0].to_vec_f32()?;
                    assert!(values.iter().all(|&v| v == (w * 100 + round) as f32 + 1.0));
                    total += values[0];
                }
                Ok(total)
            })
        })
        .collect();
    for (w, ticket) in tickets.into_iter().enumerate() {
        let want: f32 = (0..50).map(|round| (w * 100 + round) as f32 + 1.0).sum();
        assert_eq!(ticket.wait().unwrap(), want);
    }
    assert_eq!(kernel.compilations(), 1);
}

#[test]
fn a_kernel_is_send_and_sync() {
    fn shared<T: Send + Sync>() {}
    shared::<MetalKernel>();
}

/// The kernels of `metal_kernels` in tools/make_reference.py, with the same sources.
mod kernels {
    pub const COPY: &str = "uint elem = thread_position_in_grid.x; out1[elem] = a[elem];";
    pub const ARGS: &str = "
            uint elem = thread_position_in_grid.x;
            T tmp = a[0];
            if (e) {
                out1[elem] = a[1] + b[2] + c[3] + d + f + tmp;
            } else {
                out1[elem] = 1;
            }
            out2[elem] = a[1] + b[2] + c[1] - d;
        ";
    pub const STRIDED: &str = "
        uint elem = thread_position_in_grid.x;
        uint loc = elem_to_loc(elem, inp_shape, inp_strides, inp_ndim);
        T tmp = inp[loc];
        out[elem] = metal::precise::exp(tmp) * threads_per_simdgroup;
    ";
    pub const CONTIGUOUS: &str = "
        uint elem = thread_position_in_grid.x;
        T tmp = inp[elem];
        out[elem] = metal::precise::exp(tmp) * threads_per_simdgroup;
    ";
    pub const HELPER_HEADER: &str = "template <typename T> T do_exp(T x) { return metal::precise::exp(x); }";
    pub const HELPER: &str = "uint elem = thread_position_in_grid.x; out1[elem] = do_exp(a[elem]);";
    pub const HISTOGRAM: &str = "
            uint elem = thread_position_in_grid.x;
            atomic_fetch_add_explicit(&counts[bins[elem]], 1.0f, memory_order_relaxed);
        ";
}

#[test]
fn metal_kernels_match_python() {
    let reference = Reference::load("kernels");
    let copy = MetalKernel::new(&KernelSource::new("copy", &["a"], &["out1"], kernels::COPY)).unwrap();
    let small = |outputs| Launch { grid: [4, 1, 1], threadgroup: [2, 1, 1], outputs, ..Default::default() };
    let mut seen = Vec::new();
    for case in reference.cases("metal_kernel") {
        let kernel = case.params["kernel"].as_str().unwrap();
        match kernel {
            "copy" => {
                let out = copy.call(&[case.array("a")], &small(&[(&[2, 2], Dtype::Float32)])).unwrap();
                case.compare("output", &out[0], 0.0);
            }
            "args" => {
                let source = KernelSource::new("args", &["a", "b", "c", "d"], &["out1", "out2"], kernels::ARGS);
                let args = MetalKernel::new(&source).unwrap();
                let template = [
                    ("e", TemplateArg::Bool(case.flag("e"))),
                    ("f", TemplateArg::Int(3)),
                    ("T", TemplateArg::Dtype(Dtype::Float16)),
                ];
                let launch = Launch {
                    grid: [6, 1, 1],
                    threadgroup: [2, 1, 1],
                    outputs: &[(&[3, 2], Dtype::Float32), (&[3, 2], Dtype::Int32)],
                    template: &template,
                    init_value: None,
                };
                let inputs = [case.array("a"), case.array("b"), case.array("c"), case.array("d")];
                assert_eq!(inputs[3].ndim(), 0, "d is a scalar");
                let out = args.call(&inputs, &launch).unwrap();
                case.compare("output", &out[0], 1e-5);
                case.compare("output2", &out[1], 0.0);
            }
            "strides" => {
                let row_contiguous = case.flag("row_contiguous");
                let (name, body) = match row_contiguous {
                    true => ("strides_copied", kernels::CONTIGUOUS),
                    false => ("strides_in_place", kernels::STRIDED),
                };
                let source = KernelSource { row_contiguous, ..KernelSource::new(name, &["inp"], &["out"], body) };
                let kernel = MetalKernel::new(&source).unwrap();
                let launch = Launch {
                    grid: [24, 1, 1],
                    threadgroup: [256, 1, 1],
                    outputs: &[(&[4, 6], Dtype::Float32)],
                    template: &[("T", TemplateArg::Dtype(Dtype::Float32))],
                    init_value: None,
                };
                // a view: the transpose of what Python stored, as Python passed it
                let out = kernel.call(&[&case.array("x").transpose().unwrap()], &launch).unwrap();
                case.compare("output", &out[0], 1e-4);
            }
            "helper" => {
                let source = KernelSource {
                    header: kernels::HELPER_HEADER,
                    ..KernelSource::new("helper", &["a"], &["out1"], kernels::HELPER)
                };
                let helper = MetalKernel::new(&source).unwrap();
                let out = helper.call(&[case.array("a")], &small(&[(&[2, 2], Dtype::Float32)])).unwrap();
                case.compare("output", &out[0], 1e-5);
            }
            "histogram" => {
                let source = KernelSource {
                    atomic_outputs: true,
                    ..KernelSource::new("histogram", &["bins"], &["counts"], kernels::HISTOGRAM)
                };
                let histogram = MetalKernel::new(&source).unwrap();
                let launch = Launch {
                    grid: [100, 1, 1],
                    threadgroup: [32, 1, 1],
                    outputs: &[(&[8], Dtype::Float32)],
                    init_value: Some(case.float("init_value")),
                    ..Default::default()
                };
                let out = histogram.call(&[case.array("bins")], &launch).unwrap();
                case.compare("output", &out[0], 0.0);
            }
            "compiled" => {
                let kernel = MetalKernel::new(&KernelSource::new("copy", &["a"], &["out1"], kernels::COPY)).unwrap();
                let function = Compiled::new(move |inputs| {
                    let doubled = inputs[0].mul_scalar(2.0)?;
                    let launch = Launch {
                        grid: [4, 1, 1],
                        threadgroup: [2, 1, 1],
                        outputs: &[(&[2, 2], Dtype::Float32)],
                        ..Default::default()
                    };
                    let copied = kernel.call(&[&doubled], &launch)?;
                    Ok(vec![copied[0].add_scalar(1.0)?])
                })
                .unwrap();
                for _ in 0..2 {
                    let out = function.call(&[case.array("x")]).unwrap();
                    case.compare("output", &out[0], 1e-6);
                }
            }
            other => panic!("{}: no kernel {other}", case.name),
        }
        seen.push(kernel.to_string());
    }
    seen.sort();
    seen.dedup();
    assert_eq!(seen, ["args", "compiled", "copy", "helper", "histogram", "strides"]);
}

#[test]
fn the_kernels_reference_was_made_with_the_pinned_core() {
    let reference = Reference::load("kernels");
    assert_eq!(reference.listing["mlx_version"].as_str().unwrap(), version().unwrap());
}
