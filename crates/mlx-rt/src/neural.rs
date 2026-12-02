//! One model through Core AI where the system has it, and through Core ML elsewhere.
//!
//! Core AI ([`coreai`](crate::coreai)) is there from macOS 27; Core ML ([`coreml`](crate::coreml))
//! from macOS 14. Their formats differ and neither converts the other's, so a [`Model`] is made
//! from both files of the same model, an `.aimodel` and an `.mlpackage` (or `.mlmodelc`), and
//! uses the first that loads: Core AI when it is available, Core ML otherwise. Inputs and outputs
//! are MLX arrays either way, with the same names.
//!
//! With the `coreai` cargo feature, which needs the macOS 27 SDK to build; the program it makes
//! runs on macOS 14 and later.
use std::path::{Path, PathBuf};

use crate::array::Array;
use crate::coreai;
use crate::coreml;
use crate::error::{Error, Result};
use crate::wait::Wait;
use crate::worker::Cx;

/// Where a model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    CoreAi,
    CoreMl,
}

/// Which processors a model may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Units {
    /// The CPU only, through either framework.
    Cpu,
    /// The GPU, through Core AI only ([`coreai::ComputeUnits::PreferGpu`], encoded on the worker's
    /// own queue). Core ML has no GPU mode whose work keeps to the worker's order, so through Core
    /// ML the model runs on the CPU instead, and [`Model::units`] says [`Units::Cpu`].
    Gpu,
    /// The Neural Engine where there is one. Through Core ML, the CPU and the Neural Engine
    /// (`.cpuAndNeuralEngine`); through Core AI, the Neural Engine preferred
    /// ([`coreai::ComputeUnits::PreferNeuralEngine`], encoded on the worker's own queue after MLX's
    /// work on it has completed).
    NeuralEngine,
}

/// The files of one model in both formats. Either may be left out; the one that is there is used.
#[derive(Debug, Clone, Default)]
pub struct Files {
    /// The `.aimodel` (or `.aimodelc`), for Core AI
    pub core_ai: Option<PathBuf>,
    /// The `.mlpackage`, `.mlmodel` or `.mlmodelc`, for Core ML
    pub core_ml: Option<PathBuf>,
    /// The Core AI function to run; `main` if not said
    pub function: Option<String>,
}

#[derive(Clone)]
enum Loaded {
    CoreAi(coreai::Function),
    CoreMl(coreml::Model),
}

/// A model that runs through Core AI or Core ML, whichever loaded. `Send`, `Sync` and `Clone`.
#[derive(Clone)]
pub struct Model {
    loaded: Loaded,
    units: Units,
}

impl Model {
    /// Loads the Core AI file where Core AI is available, and the Core ML file otherwise, or if
    /// Core AI fails to load the model (its error is then part of Core ML's, if that fails too).
    pub fn load(files: &Files, units: Units) -> Result<Model> {
        let mut failed = None;
        if let Some(path) = &files.core_ai {
            if coreai::is_available() {
                match Self::load_core_ai(path, files.function.as_deref().unwrap_or("main"), units) {
                    Ok(function) => return Ok(Model { loaded: Loaded::CoreAi(function), units }),
                    Err(error) => failed = Some(error),
                }
            }
        }
        let Some(path) = &files.core_ml else {
            return Err(failed.unwrap_or_else(|| {
                Error::new("Core AI is not available on this system and no Core ML file was given")
            }));
        };
        // Core ML's GPU modes would put work outside the worker's order: the CPU instead
        let (units, coreml_units) = match units {
            Units::Cpu | Units::Gpu => (Units::Cpu, coreml::ComputeUnits::CpuOnly),
            Units::NeuralEngine => (Units::NeuralEngine, coreml::ComputeUnits::CpuAndNeuralEngine),
        };
        match coreml::Model::load(path, coreml_units) {
            Ok(model) => Ok(Model { loaded: Loaded::CoreMl(model), units }),
            Err(error) => Err(match failed {
                Some(first) => Error::new(format!("Core AI: {}; Core ML: {}", first.message(), error.message())),
                None => error,
            }),
        }
    }

    fn load_core_ai(path: &Path, function: &str, units: Units) -> Result<coreai::Function> {
        let units = match units {
            Units::Cpu => coreai::ComputeUnits::CpuOnly,
            Units::Gpu => coreai::ComputeUnits::PreferGpu,
            Units::NeuralEngine => coreai::ComputeUnits::PreferNeuralEngine,
        };
        let function = coreai::Model::load(path, units)?.function(function)?;
        if !function.states().is_empty() {
            return Err(Error::new(format!(
                "function {:?} has states, which Core ML's side of a neural::Model does not have; use mlx_rt::coreai",
                function.name()
            )));
        }
        Ok(function)
    }

    pub fn backend(&self) -> Backend {
        match self.loaded {
            Loaded::CoreAi(_) => Backend::CoreAi,
            Loaded::CoreMl(_) => Backend::CoreMl,
        }
    }

    /// The units in effect: those asked for, except [`Units::Cpu`] for [`Units::Gpu`] through Core
    /// ML.
    pub fn units(&self) -> Units {
        self.units
    }

    /// The names of the inputs, in byte order.
    pub fn inputs(&self) -> Vec<String> {
        match &self.loaded {
            Loaded::CoreAi(function) => function.inputs().iter().map(|v| v.name.clone()).collect(),
            Loaded::CoreMl(model) => model.inputs().iter().map(|f| f.name.clone()).collect(),
        }
    }

    /// The names of the outputs, in byte order.
    pub fn outputs(&self) -> Vec<String> {
        match &self.loaded {
            Loaded::CoreAi(function) => function.outputs().iter().map(|v| v.name.clone()).collect(),
            Loaded::CoreMl(model) => model.outputs().iter().map(|f| f.name.clone()).collect(),
        }
    }

    /// Starts an inference and returns a [`Prediction`] to wait for with
    /// [`Step::Wait`](crate::Step::Wait), as [`coreml::Model::predict`] and
    /// [`coreai::Function::predict`] do.
    pub fn predict(&self, cx: &mut Cx<'_>, inputs: &[(&str, &Array)]) -> Result<Prediction> {
        Ok(Prediction(match &self.loaded {
            Loaded::CoreAi(function) => match self.units {
                Units::Cpu => Running::CoreAi(function.predict(cx, inputs, &[])?),
                Units::Gpu | Units::NeuralEngine => Running::CoreAi(function.predict_ordered(cx, inputs, &[])?),
            },
            Loaded::CoreMl(model) => Running::CoreMl(model.predict(cx, inputs)?),
        }))
    }
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model").field("backend", &self.backend()).field("units", &self.units).finish()
    }
}

enum Running {
    CoreAi(coreai::Prediction),
    CoreMl(coreml::Prediction),
}

/// An inference of a [`Model`] running outside the worker. `Send`.
pub struct Prediction(Running);

impl Prediction {
    /// What the step returns as [`Step::Wait`](crate::Step::Wait).
    pub fn wait(&self) -> Wait {
        match &self.0 {
            Running::CoreAi(p) => p.wait(),
            Running::CoreMl(p) => p.wait(),
        }
    }

    pub fn is_done(&self) -> bool {
        match &self.0 {
            Running::CoreAi(p) => p.is_done(),
            Running::CoreMl(p) => p.is_done(),
        }
    }

    /// The outputs once the inference has ended.
    pub fn finish(self, cx: &mut Cx<'_>) -> Result<Outputs> {
        Ok(match self.0 {
            Running::CoreAi(p) => Outputs::CoreAi(p.finish(cx)?),
            Running::CoreMl(p) => Outputs::CoreMl(p.finish(cx)?),
        })
    }
}

/// The outputs of an inference, with the report of the framework that ran it.
#[derive(Debug)]
pub enum Outputs {
    CoreAi(coreai::Outputs),
    CoreMl(coreml::Outputs),
}

impl Outputs {
    /// Output `name`, taken out.
    pub fn take(&mut self, name: &str) -> Result<Array> {
        match self {
            Outputs::CoreAi(outputs) => outputs.take(name),
            Outputs::CoreMl(outputs) => outputs.take(name),
        }
    }

    /// How many inputs and outputs were copied on the way.
    pub fn copies(&self) -> usize {
        match self {
            Outputs::CoreAi(outputs) => outputs.report().copies(),
            Outputs::CoreMl(outputs) => outputs.report().copies(),
        }
    }
}
