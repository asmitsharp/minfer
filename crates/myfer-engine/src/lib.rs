pub mod generate;

pub trait Model {
    fn forward(&mut self, id: u32, position: usize) -> Vec<f32>;
}

pub struct ZeroModel {
    vocab_size: usize,
}

impl ZeroModel {
    pub fn new(vocab_size: usize) -> Self {
        Self { vocab_size }
    }
}

impl Model for ZeroModel {
    fn forward(&mut self, _id: u32, _position: usize) -> Vec<f32> {
        let vecs = vec![0f32; self.vocab_size];
        vecs
    }
}

/// Greedy sampling: return the id of the highest logit.
///
/// - Borrows the logits (`&[f32]`): it only reads them, so the caller keeps ownership.
/// - Ties: the FIRST maximum wins (strict `>` below), so all-zeros gives id 0.
/// - NaN: never wins, because every comparison with NaN is false.
/// - Empty input: there is no answer, so it panics loudly (Lesson 5: refuse, don't guess).
pub fn argmax(logits: &[f32]) -> u32 {
    assert!(!logits.is_empty(), "argmax: logits is empty");

    // Start below every real number, so negative logits still win.
    // Starting at 0.0 would wrongly return id 0 for [-3.0, -1.0, -2.0].
    let mut best_id: usize = 0;
    let mut best_val = f32::NEG_INFINITY;

    // `.iter()` lends each value as `&f32`; `&val` unpacks it to a plain f32.
    for (id, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_id = id;
        }
    }

    // `id` is a usize (an index into memory); token ids are u32.
    // try_from refuses loudly instead of silently truncating with `as`.
    u32::try_from(best_id).expect("argmax: vocab larger than u32::MAX")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_picks_largest() {
        assert_eq!(argmax(&[1.0, 5.0, 3.0]), 1);
    }

    #[test]
    fn argmax_all_zeros_is_id_zero() {
        assert_eq!(argmax(&[0.0, 0.0, 0.0]), 0);
    }

    #[test]
    fn argmax_tie_keeps_first() {
        assert_eq!(argmax(&[2.0, 7.0, 7.0]), 1);
    }

    #[test]
    fn argmax_all_negative() {
        assert_eq!(argmax(&[-3.0, -1.0, -2.0]), 1);
    }

    #[test]
    fn argmax_ignores_nan() {
        assert_eq!(argmax(&[f32::NAN, 2.0, 9.0, f32::NAN]), 2);
    }

    #[test]
    #[should_panic(expected = "logits is empty")]
    fn argmax_empty_panics() {
        argmax(&[]);
    }

    #[test]
    fn argmax_of_zero_model_is_zero() {
        // The book's "perfect test": zeros in, id 0 out.
        let mut model = ZeroModel::new(151_000);
        let logits = model.forward(0, 0);
        assert_eq!(argmax(&logits), 0);
        // `logits` is still usable here because argmax only borrowed it.
        assert_eq!(logits.len(), 151_000);
    }

    #[test]
    fn test_zero_model_forward() {
        let vocab_size = 151_000;
        let mut model = ZeroModel::new(vocab_size);
        let output = model.forward(0, 0);
        assert_eq!(output.len(), vocab_size);
        assert!(output.iter().all(|&x| x == 0.0));
    }
}
