use crate::{argmax, Model};

pub fn generate(model: &mut impl Model, prompt: &[u32], stop_id: u32, max_len: usize) -> Vec<u32> {
    let (&last, rest) = prompt.split_last().expect("generate: prompt is empty");

    let mut out = Vec::with_capacity(max_len);
    if max_len == 0 {
        return out;
    }

    for (position, &id) in rest.iter().enumerate() {
        model.forward(id, position);
    }

    let mut position = rest.len();
    let logits = model.forward(last, position);
    position += 1;

    let mut id = argmax(&logits);

    loop {
        println!("({position}, {id})");
        out.push(id);

        // stop before calling forward again, so no work is wasted.
        if id == stop_id || out.len() == max_len {
            break;
        }
        let logits = model.forward(id, position);
        position += 1;
        id = argmax(&logits);
    }

    out
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::ZeroModel;

    struct RecordingModel {
        positions: Vec<usize>,
        vocab_size: usize,
    }

    impl RecordingModel {
        fn new(vocab_size: usize) -> Self {
            Self {
                positions: Vec::new(),
                vocab_size,
            }
        }
    }

    impl Model for RecordingModel {
        fn forward(&mut self, _token_id: u32, position: usize) -> Vec<f32> {
            self.positions.push(position);
            vec![0.0; self.vocab_size]
        }
    }

    #[test]
    fn position_no_gap() {
        let mut model = RecordingModel::new(10);
        let prompt: [u32; 3] = [0, 0, 0];
        let stop_id = 999;
        let max_len = 4;

        let out = generate(&mut model, &prompt, stop_id, max_len);

        assert_eq!(out.len(), 4);
        assert_eq!(model.positions, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn stops_at_max_len() {
        let mut model = ZeroModel::new(10);
        let out = generate(&mut model, &[1, 2], 999, 5);

        assert_eq!(out.len(), 5)
    }

    #[test]
    fn stops_on_stop_id() {
        let mut model = ZeroModel::new(10);
        let out = generate(&mut model, &[1, 2], 0, 5);

        assert_eq!(out, vec![0])
    }

    #[test]
    fn max_len_zero_returns_empty() {
        let mut model = ZeroModel::new(10);
        let out = generate(&mut model, &[1, 2], 999, 0);

        assert!(out.is_empty());
    }

    #[test]
    #[should_panic(expected = "generate: prompt is empty")]
    fn empty_prompt_panics() {
        let mut model = ZeroModel::new(10);
        generate(&mut model, &[], 999, 5);
    }
}
