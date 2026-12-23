use myfer_file::{read_model_file_header, Value};
use std::process::exit;

const MAX_TEXT: usize = 80;

fn main() {
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: gguf-dump <file.gguf>");
        exit(2);
    };

    let gguf = match read_model_file_header(&path) {
        Ok(gguf) => gguf,
        Err(msg) => {
            eprintln!("gguf-dump: {msg}");
            exit(1);
        }
    };

    println!("version: {}", gguf.version);
    println!("metadata entries: {}", gguf.metadata.len());
    println!("tensors: {}", gguf.tensors.len());

    println!("\nmetadata");
    for (key, value) in &gguf.metadata {
        match value {
            Value::Array(items) => println!("{key} = [{} items]", items.len()),
            Value::Str(text) if text.len() > MAX_TEXT => {
                println!("{key} = [text, {} bytes]", text.len())
            }
            other => println!("{key} = {other:?}"),
        }
    }

    println!("\ntensors");
    for tensor in &gguf.tensors {
        let size = match tensor.byte_size() {
            Ok(size) => size,
            Err(msg) => {
                eprintln!("gguf-dump: {}: {msg}", tensor.name);
                exit(1);
            }
        };
        let start = gguf.data_start + tensor.offset;
        let end = start + size;
        println!(
            "{} {:?} {:?} {start}..{end}",
            tensor.name, tensor.dims, tensor.tensor_type,
        );
    }
}
