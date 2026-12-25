//! What a Qwen4 checkpoint holds once loaded, told from the headers of its files, against the
//! models built from the small checkpoint of `common.rs`: with and without the
//! multi-token-prediction head, with the experts in memory and left in files, in both layouts
//! of names.
#[path = "common.rs"]
mod common;

use common::Names;
use mlx_rt::{Dtype, Parameters, StoredArrays};
use mlx_rt_models::qwen4::config::Config;
use mlx_rt_models::qwen4::model::Model;
use mlx_rt_models::qwen4::{self, ExpertFiles, Options, TableOptions, TableUse};
use mlx_rt_models::{CheckError, Checkpoint, CheckpointFiles, Held, LoadEstimate, LoadOptions, PartKind, Registry};

fn estimate(files: &CheckpointFiles, options: &Options) -> LoadEstimate {
    qwen4::estimate_with(files, &LoadOptions::default(), options).unwrap()
}

/// The bytes of the part of `kind` in memory, in the files, or unread.
fn part(estimate: &LoadEstimate, kind: PartKind, held: Held) -> u64 {
    estimate.part(kind, held).map_or(0, |part| part.bytes)
}

const IN_FILES: Held = Held::Files { kept: 0 };

/// That the estimate's bytes in memory are those of the model's arrays, but for what the model
/// computed when it was built: a layer's constants, and the weights of its norms, which it
/// keeps in float32 whatever the files have. Vectors all: 400 bytes of the small model stored in
/// float32, and 1 % of it stored in bfloat16, whose matrices are no larger than its vectors.
#[track_caller]
fn close(estimate: &LoadEstimate, model: &Model) {
    let (estimated, held) = (estimate.resident_bytes(), model.bytes() as u64);
    assert!(estimated <= held && (held - estimated) * 50 <= held, "estimated {estimated}, held {held}");
}

#[test]
fn the_model_in_memory_and_the_table_in_the_files() {
    for (names, dtype) in [(Names::Vlm { separate: true }, Dtype::Float32), (Names::Lm, Dtype::Bfloat16)] {
        let dir = common::write_with(&format!("estimate-{names:?}-{dtype:?}"), dtype, names, true);
        let files = CheckpointFiles::open(&dir).unwrap();
        let model = common::load(&dir).unwrap();
        let default = estimate(&files, &Options::default());
        close(&default, &model);
        assert_eq!(default.resident_bytes(), part(&default, PartKind::Model, Held::Memory));
        // the registry's is the same
        assert_eq!(Registry::builtin().estimate(&dir, &LoadOptions::default()).unwrap(), default);

        // the table stays in the files, and its row cache keeps the rows that fit it
        let table = default.part(PartKind::RowTable, IN_FILES).expect("the table's part");
        let stored: u64 = files.arrays.iter().filter(|a| a.name.contains("ngram_embedding")).map(|a| a.bytes).sum();
        assert_eq!((table.bytes, default.in_files_bytes()), (stored, stored));
        assert!(table.bytes > 0 && default.kept_bytes() == table.bytes, "a table shorter than its cache is all kept");
        let watch = TableUse::new();
        let options = TableOptions { cache_rows: 64, watch: Some(watch.clone()), ..TableOptions::default() };
        let Checkpoint { config, params, .. } = Checkpoint::open(&dir).unwrap();
        let config = Config::from_json(&config).unwrap();
        let stored = StoredArrays::from_dir(&dir).unwrap();
        let _cached = Model::load_options(&config, &params, &stored, false, &options).unwrap();
        let cached = estimate(&files, &Options::new().table(options));
        assert_eq!(cached.kept_bytes(), watch.get()[0].bytes as u64);
        assert_eq!(cached.held_bytes(), cached.resident_bytes() + cached.kept_bytes());
        let none = estimate(&files, &Options::new().table(TableOptions { cache_rows: 0, ..TableOptions::default() }));
        assert_eq!((none.kept_bytes(), none.in_files_bytes()), (0, table.bytes));

        // the head is unread until it is asked for, the tower of no vision configuration always
        let head: u64 = files.under("mtp").map(|array| array.bytes).sum();
        assert_eq!(part(&default, PartKind::ProposalHead, Held::Unread), head);
        assert_eq!(
            part(&default, PartKind::VisionTower, Held::Unread),
            files.under("vision_tower").map(|a| a.bytes).sum::<u64>()
        );
        let with_head = estimate(&files, &Options::new().mtp(true));
        close(&with_head, &common::load_with_head(&dir).unwrap());
        assert_eq!(part(&with_head, PartKind::ProposalHead, Held::Memory), head);
        assert_eq!(with_head.resident_bytes(), default.resident_bytes() + head);
        assert_eq!(estimate(&files, &Options::new().text_only(true)), default);
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn the_experts_left_in_files_are_kept_under_their_limit() {
    let dir = common::write("estimate-experts", Dtype::Float32, Names::Vlm { separate: true });
    let files = CheckpointFiles::open(&dir).unwrap();
    let in_memory = estimate(&files, &Options::default());
    let stacks: u64 = files.arrays.iter().filter(|a| a.name.contains(".mlp.switch_mlp.")).map(|a| a.bytes).sum();
    assert!(stacks > 0);
    for limit in [0, 4096, stacks / 2, u64::MAX - 1] {
        let experts = ExpertFiles { dir: dir.join("experts"), limit };
        let Checkpoint { config, params, .. } = Checkpoint::open(&dir).unwrap();
        let config = Config::from_json(&config).unwrap();
        let stored = StoredArrays::from_dir(&dir).unwrap();
        let model =
            Model::load_mapped(&config, &params, &stored, false, &TableOptions::default(), Some(&experts)).unwrap();
        params.finish().unwrap();
        model.eval().unwrap();

        let estimate = estimate(&files, &Options::new().experts(Some(experts)));
        close(&estimate, &model);
        assert_eq!(estimate.resident_bytes(), in_memory.resident_bytes() - stacks);
        let part = estimate.part(PartKind::Experts, IN_FILES).expect("the experts' part");
        assert_eq!(part.bytes, stacks);
        assert_eq!(part.held, Held::Files { kept: limit.min(stacks) });
        assert_eq!(model.experts_pool.as_ref().unwrap().limit(), limit);
        assert_eq!(estimate.kept_bytes(), limit.min(stacks) + in_memory.kept_bytes());
        assert_eq!(estimate.in_files_bytes(), stacks + in_memory.in_files_bytes());
    }
    // without a limit, the one chosen for the machine: these experts fit any
    let unlimited = ExpertFiles { dir: dir.join("experts"), limit: u64::MAX };
    let estimate = estimate(&files, &Options::new().experts(Some(unlimited)));
    assert_eq!(estimate.part(PartKind::Experts, IN_FILES).unwrap().held, Held::Files { kept: stacks });
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_embedding_table_left_in_the_files_is_not_held() {
    for (names, dtype) in [(Names::Vlm { separate: true }, Dtype::Float32), (Names::Lm, Dtype::Bfloat16)] {
        let dir = common::write_with(&format!("estimate-embedding-{names:?}-{dtype:?}"), dtype, names, true);
        let files = CheckpointFiles::open(&dir).unwrap();
        let in_memory = estimate(&files, &Options::default());
        let table: u64 = files.arrays.iter().filter(|a| a.name.contains("embed_tokens.")).map(|a| a.bytes).sum();
        assert!(table > 0);
        let in_files = estimate(&files, &Options::new().embedding_in_files(true));
        // the model as the loader builds it with the option holds what the estimate says
        let model = common::load_with(&dir, |config| config.embedding_in_files = true).unwrap();
        close(&in_files, &model);
        assert_eq!(in_files.resident_bytes(), in_memory.resident_bytes() - table);
        // in the part of the tables in the files, of which no more is kept than without
        assert_eq!(
            part(&in_files, PartKind::RowTable, IN_FILES),
            part(&in_memory, PartKind::RowTable, IN_FILES) + table
        );
        assert_eq!(in_files.kept_bytes(), in_memory.kept_bytes());
        assert_eq!(in_files.held_bytes(), in_memory.held_bytes() - table);
        // with the head, which reads the picked tokens' rows
        let with_head = estimate(&files, &Options::new().embedding_in_files(true).mtp(true));
        close(&with_head, &common::load_head_with(&dir, |config| config.embedding_in_files = true).unwrap());
        // not with a draft model, which reads the table in memory
        let draft = Options::new().embedding_in_files(true).draft(Some(dir.clone()));
        let refused = qwen4::estimate_with(&files, &LoadOptions::default(), &draft);
        assert!(matches!(refused, Err(CheckError::Refused { .. })), "{refused:?}");
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn what_the_loader_refuses() {
    let dir = common::write("estimate-refused", Dtype::Float32, Names::Vlm { separate: false });
    let files = CheckpointFiles::open(&dir).unwrap();
    let options = LoadOptions { adapters: vec![("lora".into(), dir.clone())] };
    let refused = qwen4::estimate(&files, &options).unwrap_err();
    assert_eq!(refused, CheckError::refused("adapter lora: adapters are not written for Qwen4"));

    // a table of other rows than the configuration's, and one that is not there
    let table = files.arrays.iter().find(|a| a.name.ends_with("ngram_embedding.shards.0.weight")).unwrap().name.clone();
    let mut other = files.clone();
    other.arrays.iter_mut().find(|array| array.name == table).unwrap().shape[0] += 1;
    assert!(
        matches!(qwen4::estimate(&other, &LoadOptions::default()), Err(CheckError::Shape { array, .. }) if array == table)
    );
    let mut other = files.clone();
    other.arrays.retain(|array| array.name != table);
    assert_eq!(qwen4::estimate(&other, &LoadOptions::default()), Err(CheckError::Missing { array: table }));

    // neither layout of names
    let mut other = files.clone();
    other.arrays.retain(|array| !array.name.contains("embed_tokens"));
    assert!(matches!(qwen4::estimate(&other, &LoadOptions::default()), Err(CheckError::Refused { .. })));

    // a draft model that is not there
    let draft = Options::new().draft(Some(dir.join("no-draft")));
    let missing = qwen4::estimate_with(&files, &LoadOptions::default(), &draft);
    assert!(matches!(missing, Err(CheckError::Files { .. })));
    // and one that is: its arrays beside the model's
    let with = qwen4::estimate_with(&files, &LoadOptions::default(), &Options::new().draft(Some(dir.clone()))).unwrap();
    let all: u64 = files.arrays.iter().map(|array| array.bytes).sum();
    assert_eq!(part(&with, PartKind::DraftModel, Held::Memory), all);
    let _ = std::fs::remove_dir_all(dir);
}
