//! [`mlx_rt::observe_inputs`]: the layers that know their path report their inputs, and only
//! while an observer is set, on the thread that set it.
use std::cell::RefCell;
use std::rc::Rc;

use mlx_rt::{observe_inputs, Array, Error, Linear};

#[test]
fn named_layers_report_their_inputs_while_observed() {
    let weight = Array::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
    let named = Linear::new(weight.clone(), None).at("tower.layers.0.proj");
    let unnamed = Linear::new(weight, None);
    let x = Array::from_f32(&[1.0, 0.0, -1.0, 2.0, 2.0, 2.0], &[2, 3]).unwrap();

    // no observer: nothing is called
    assert_eq!(named.forward(&x).unwrap().shape(), [2, 2]);

    let seen = Rc::new(RefCell::new(Vec::new()));
    let into = seen.clone();
    let inner = named.clone();
    let before = observe_inputs(Some(Box::new(move |path, input| {
        // a product of the observer's own is not observed
        inner.forward(input)?;
        into.borrow_mut().push((path.to_string(), input.shape(), input.to_vec_f32()?));
        Ok(())
    })));
    assert!(before.is_none());
    named.forward(&x).unwrap();
    unnamed.forward(&x).unwrap();
    // some of a layer's outputs are another layer, which has no path
    named.outputs(&Array::from_slice(&[1u32], &[1]).unwrap()).unwrap().forward(&x).unwrap();
    named.clone().forward(&x).unwrap();
    // another thread has no observer
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let weight = Array::from_f32(&[1.0, 2.0, 3.0], &[1, 3]).unwrap();
            let other = Linear::new(weight, None).at("elsewhere");
            other.forward(&Array::from_f32(&[1.0, 1.0, 1.0], &[1, 3]).unwrap()).unwrap();
        });
    });
    {
        let seen = seen.borrow();
        assert_eq!(seen.len(), 2);
        for (path, shape, values) in seen.iter() {
            assert_eq!(path, "tower.layers.0.proj");
            assert_eq!(shape, &[2, 3]);
            assert_eq!(values, &[1.0, 0.0, -1.0, 2.0, 2.0, 2.0]);
        }
    }

    // an observer's error is the product's
    let first = observe_inputs(Some(Box::new(|path, _| Err(Error::new(format!("no more of {path}"))))));
    assert!(first.is_some());
    let failed = named.forward(&x).unwrap_err();
    assert!(failed.to_string().contains("no more of tower.layers.0.proj"), "{failed}");

    assert!(observe_inputs(None).is_some());
    named.forward(&x).unwrap();
    assert_eq!(seen.borrow().len(), 2);
}
