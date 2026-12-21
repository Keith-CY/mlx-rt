//! The frequency penalty on logits: only the rows of the requests that have one change, by the
//! penalty times how often each token stands among the last of the row's sequence.
use mlx_rt::serve::{FrequencyPenalty, HookRow, LogitsHook};
use mlx_rt::Array;

#[test]
fn only_the_rows_of_requests_with_a_penalty_change() {
    let logits = || Array::from_f32(&[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0], &[2, 4]).unwrap();
    let mut frequency = FrequencyPenalty::new(20);
    let rows = [HookRow { request: 10, generated: 0 }, HookRow { request: 11, generated: 2 }];
    // 9 is no token of the vocabulary of 4: not counted
    let seen: [&[u32]; 2] = [&[3, 3, 3], &[3, 1, 3, 9]];
    // no request has a penalty: the logits as they are
    assert_eq!(frequency.apply(&rows, &seen, logits()).unwrap().to_vec_f32().unwrap(), logits().to_vec_f32().unwrap());

    frequency.set(11, 0.5);
    assert!(frequency.wants(11) && !frequency.wants(10));
    assert!(LogitsHook::checks_proposed(&frequency, 11) && !LogitsHook::checks_proposed(&frequency, 10));
    let out = frequency.apply(&rows, &seen, logits()).unwrap();
    assert_eq!(out.shape(), vec![2, 4]);
    assert_eq!(out.to_vec_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 1.0, 1.5, 3.0, 3.0]);
    // the hook does the same
    let hooked = frequency.logits_after(&rows, &seen, logits()).unwrap();
    assert_eq!(hooked.to_vec_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 1.0, 1.5, 3.0, 3.0]);

    // a window of the last two tokens: 3 and 9 for the second row
    let narrow = FrequencyPenalty::new(2);
    narrow.set(11, 0.5);
    let out = narrow.apply(&rows, &seen, logits()).unwrap();
    assert_eq!(out.to_vec_f32().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 3.5]);

    LogitsHook::ended(&mut frequency, 11);
    assert!(!frequency.wants(11));
    assert_eq!(frequency.apply(&rows, &seen, logits()).unwrap().to_vec_f32().unwrap(), logits().to_vec_f32().unwrap());
}
