use myfer_nums::quant::{
    decode_q4_0_block, decode_q4_1_block, decode_q5_0_block, decode_q5_1_block, decode_q8_0_block,
};
use std::io;

fn decode(format: &str, bytes: &[u8]) -> [f32; 32] {
    match format {
        "Q4_0" => decode_q4_0_block(bytes.try_into().expect("18 bytes")),
        "Q4_1" => decode_q4_1_block(bytes.try_into().expect("20 bytes")),
        "Q5_0" => decode_q5_0_block(bytes.try_into().expect("22 bytes")),
        "Q5_1" => decode_q5_1_block(bytes.try_into().expect("24 bytes")),
        "Q8_0" => decode_q8_0_block(bytes.try_into().expect("34 bytes")),
        other => panic!("no decoder for {other}"),
    }
}

fn main() {
    let format = std::env::args().nth(1).expect("usage: dequant <format>");
    for line in io::stdin().lines() {
        let line = line.expect("stdin should be readable");
        let bytes: Vec<u8> = (0..line.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&line[i..i + 2], 16).expect("hex byte"))
            .collect();

        let weights: Vec<String> = decode(&format, &bytes)
            .iter()
            .map(|w| format!("{:08x}", w.to_bits()))
            .collect();
        println!("{}", weights.join(" "));
    }
}
