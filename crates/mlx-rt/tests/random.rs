use mlx_rt::{random, Array, Dtype};

fn mean(a: &Array) -> f32 {
    a.mean(None, false).unwrap().item_f32().unwrap()
}

#[test]
fn a_key_is_two_words_made_from_the_seed() {
    let key = random::key(7).unwrap();
    assert_eq!(key.dtype(), Some(Dtype::Uint32));
    assert_eq!(key.to_vec::<u32>().unwrap(), vec![0, 7]);
    assert_eq!(random::key((3 << 32) | 9).unwrap().to_vec::<u32>().unwrap(), vec![3, 9]);
}

#[test]
fn split_gives_two_new_keys() {
    let key = random::key(7).unwrap();
    let (a, b) = random::split(&key).unwrap();
    let (a, b) = (a.to_vec::<u32>().unwrap(), b.to_vec::<u32>().unwrap());
    assert_eq!(a.len(), 2);
    assert_eq!(b.len(), 2);
    assert_ne!(a, b);
    assert_ne!(a, vec![0, 7]);
    // the same key splits the same way
    let (again, _) = random::split(&key).unwrap();
    assert_eq!(again.to_vec::<u32>().unwrap(), a);
    // floats are not a key
    assert!(random::split(&Array::from_f32(&[1.0, 2.0], &[2]).unwrap()).and_then(|(a, _)| a.eval()).is_err());
}

#[test]
fn normal_has_the_mean_and_spread_asked_for() {
    let key = random::key(1).unwrap();
    let a = random::normal(&[64, 64], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
    assert_eq!(a.shape(), vec![64, 64]);
    assert_eq!(a.dtype(), Some(Dtype::Float32));
    // 4096 samples: the mean is within 0.1 of zero two times in ten billion
    assert!(mean(&a).abs() <= 0.1, "mean {}", mean(&a));
    let spread = mean(&a.square().unwrap()).sqrt();
    assert!((spread - 1.0).abs() <= 0.1, "standard deviation {spread}");

    let moved = random::normal(&[64, 64], Dtype::Float32, 5.0, 0.5, Some(&key)).unwrap();
    assert!((mean(&moved) - 5.0).abs() <= 0.05, "mean {}", mean(&moved));
    let centred = moved.sub(&Array::scalar(5.0f32).unwrap()).unwrap();
    let spread = mean(&centred.square().unwrap()).sqrt();
    assert!((spread - 0.5).abs() <= 0.05, "standard deviation {spread}");

    // a key decides the values
    let again = random::normal(&[64, 64], Dtype::Float32, 0.0, 1.0, Some(&key)).unwrap();
    assert_eq!(again.to_vec_f32().unwrap(), a.to_vec_f32().unwrap());
    let other = random::normal(&[64, 64], Dtype::Float32, 0.0, 1.0, Some(&random::key(2).unwrap())).unwrap();
    assert_ne!(other.to_vec_f32().unwrap(), a.to_vec_f32().unwrap());

    let half = random::normal(&[8], Dtype::Float16, 0.0, 1.0, Some(&key)).unwrap();
    assert_eq!(half.dtype(), Some(Dtype::Float16));
    assert!(random::normal(&[8], Dtype::Int32, 0.0, 1.0, Some(&key)).is_err());
    assert!(random::normal(&[-1], Dtype::Float32, 0.0, 1.0, Some(&key)).is_err());
}

#[test]
fn seed_restarts_the_sequence_of_this_thread() {
    random::seed(42).unwrap();
    let first = random::normal(&[16], Dtype::Float32, 0.0, 1.0, None).unwrap().to_vec_f32().unwrap();
    let second = random::normal(&[16], Dtype::Float32, 0.0, 1.0, None).unwrap().to_vec_f32().unwrap();
    // the sequence moves on with every draw
    assert_ne!(first, second);
    random::seed(42).unwrap();
    let again = random::normal(&[16], Dtype::Float32, 0.0, 1.0, None).unwrap().to_vec_f32().unwrap();
    assert_eq!(again, first);
    let uniform = random::uniform(&[16], Dtype::Float32, 0.0, 1.0, None).unwrap().to_vec_f32().unwrap();
    random::seed(42).unwrap();
    random::normal(&[16], Dtype::Float32, 0.0, 1.0, None).unwrap();
    let uniform_again = random::uniform(&[16], Dtype::Float32, 0.0, 1.0, None).unwrap().to_vec_f32().unwrap();
    assert_eq!(uniform_again, uniform);

    // another thread has a sequence of its own: seeding there does not restart this one
    random::seed(42).unwrap();
    std::thread::spawn(|| {
        random::seed(42).unwrap();
        let there = random::normal(&[16], Dtype::Float32, 0.0, 1.0, None).unwrap().to_vec_f32().unwrap();
        random::seed(1).unwrap();
        there
    })
    .join()
    .map(|there| assert_eq!(there, first))
    .unwrap();
    let here = random::normal(&[16], Dtype::Float32, 0.0, 1.0, None).unwrap().to_vec_f32().unwrap();
    assert_eq!(here, first);
}

#[test]
fn uniform_stays_in_its_range() {
    let key = random::key(3).unwrap();
    let a = random::uniform(&[64, 64], Dtype::Float32, -2.0, 6.0, Some(&key)).unwrap();
    assert_eq!(a.shape(), vec![64, 64]);
    let values = a.to_vec_f32().unwrap();
    assert!(values.iter().all(|&v| (-2.0..6.0).contains(&v)));
    // the mean of 4096 values spread over a width of 8 is within 0.25 of the middle
    assert!((mean(&a) - 2.0).abs() <= 0.25, "mean {}", mean(&a));
    assert!(values.iter().any(|&v| v < 0.0) && values.iter().any(|&v| v > 4.0));
    let again = random::uniform(&[64, 64], Dtype::Float32, -2.0, 6.0, Some(&key)).unwrap();
    assert_eq!(again.to_vec_f32().unwrap(), values);
    assert!(random::uniform(&[4], Dtype::Int32, 0.0, 1.0, Some(&key)).is_err());
}

#[test]
fn categorical_draws_by_the_softmax_of_the_logits() {
    let key = random::key(5).unwrap();
    // two distributions, each with all its weight on one entry
    let certain = Array::from_f32(&[0.0, 100.0, 0.0, 100.0, 0.0, 0.0], &[2, 3]).unwrap();
    let picks = random::categorical(&certain, -1, Some(&key)).unwrap();
    assert_eq!(picks.dtype(), Some(Dtype::Uint32));
    assert_eq!(picks.shape(), vec![2]);
    assert_eq!(picks.to_vec::<u32>().unwrap(), vec![1, 0]);
    // along the other axis: three distributions over two entries
    assert_eq!(random::categorical(&certain, 0, Some(&key)).unwrap().to_vec::<u32>().unwrap()[..2], [1, 0]);
    assert!(random::categorical(&certain, 2, Some(&key)).is_err());

    // logits 0 and ln 3: the second entry three times in four
    let logits = Array::from_f32(&[0.0, 1.0986123], &[2]).unwrap();
    let draws = random::categorical_samples(&logits, -1, 4000, Some(&key)).unwrap();
    assert_eq!(draws.shape(), vec![4000]);
    let ones: u32 = draws.to_vec::<u32>().unwrap().iter().sum();
    assert!((2850..=3150).contains(&ones), "{ones} of 4000");
    let again = random::categorical_samples(&logits, -1, 4000, Some(&key)).unwrap();
    assert_eq!(again.to_vec::<u32>().unwrap(), draws.to_vec::<u32>().unwrap());

    // without a key: from this thread's sequence
    random::seed(9).unwrap();
    let a = random::categorical_samples(&logits, -1, 64, None).unwrap().to_vec::<u32>().unwrap();
    random::seed(9).unwrap();
    let b = random::categorical_samples(&logits, -1, 64, None).unwrap().to_vec::<u32>().unwrap();
    assert_eq!(a, b);
}
