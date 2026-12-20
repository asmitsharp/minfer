use myfer_engine::{generate::generate, ZeroModel};
use std::process::exit;

const VOCAB_SIZE: usize = 10;
const STOP_ID: u32 = 999;
const MAX_LEN: usize = 10;

/// Turns command-line arguments into prompt ids.
fn parse_prompt(args: &[String], vocab_size: usize) -> Result<Vec<u32>, String> {
    if args.is_empty() {
        return Err("no token ids given. usage: myfer-cli <id> [<id> ...]".to_string());
    }

    let mut prompt = Vec::with_capacity(args.len());
    for (i, arg) in args.iter().enumerate() {
        let id: u32 = arg
            .parse()
            .map_err(|_| format!("argument {} is not a token id: {arg:?}", i + 1))?;

        if id as usize >= vocab_size {
            return Err(format!(
                "argument {} is id {id}, but the vocabulary has only {vocab_size} ids (0..{})",
                i + 1,
                vocab_size - 1
            ));
        }
        prompt.push(id);
    }
    Ok(prompt)
}

fn main() {
    // skip(1): the first argument is the program's own name.
    let args: Vec<String> = std::env::args().skip(1).collect();

    let prompt = match parse_prompt(&args, VOCAB_SIZE) {
        Ok(prompt) => prompt,
        Err(msg) => {
            eprintln!("myfer: {msg}");
            exit(2);
        }
    };

    println!("prompt: {prompt:?}");

    let mut model = ZeroModel::new(VOCAB_SIZE);
    let out = generate(&mut model, &prompt, STOP_ID, MAX_LEN);
    println!("generated: {out:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_valid_ids() {
        assert_eq!(parse_prompt(&args(&["1", "2", "3"]), 10), Ok(vec![1, 2, 3]));
    }

    #[test]
    fn refuses_empty() {
        let err = parse_prompt(&args(&[]), 10).unwrap_err();
        assert!(err.contains("no token ids"));
    }

    #[test]
    fn refuses_non_number_and_names_it() {
        let err = parse_prompt(&args(&["10", "abc"]), 100).unwrap_err();
        assert!(err.contains("argument 2"));
        assert!(err.contains("\"abc\""));
    }

    #[test]
    fn refuses_negative() {
        assert!(parse_prompt(&args(&["-5"]), 10).is_err());
    }

    #[test]
    fn refuses_id_outside_vocab() {
        let err = parse_prompt(&args(&["9", "10"]), 10).unwrap_err();
        assert!(err.contains("argument 2 is id 10"));
    }
}
