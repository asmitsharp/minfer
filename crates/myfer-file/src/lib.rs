use std::{
    fs::File,
    io::{self, ErrorKind, Read, Seek},
};

#[derive(Debug)]
pub enum Value {
    Str(String),
    U32(u32),
    F32(f32),
    I32(i32),
    Bool(bool),
    Array(Vec<Value>),
}

#[derive(Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub tensor_type: u32,
    pub offset: u64,
}

impl TensorInfo {
    pub fn read_tensor_file(file: &mut File) -> io::Result<TensorInfo> {
        let name = read_string(file)?;
        let count = read_u32(file)?;
        let mut dims: Vec<u64> = Vec::new();
        for _ in 0..count {
            dims.push(read_u64(file)?);
        }
        let tensor_type = read_u32(file)?;
        let offset = read_u64(file)?;

        Ok(TensorInfo {
            name,
            dims,
            tensor_type,
            offset,
        })
    }

    pub fn byte_size(&self) -> io::Result<u64> {
        let num_weights: u64 = self.dims.iter().product();
        let (weights_per_block, bytes_per_block) = match self.tensor_type {
            0 => (1, 4),      // F32
            6 => (32, 22),    // Q5_0
            8 => (32, 34),    // Q8_0
            12 => (256, 144), // Q4_K
            14 => (256, 210), // Q6_K
            other => {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!("Unsupported tensor type: {other}"),
                ));
            }
        };
        Ok((num_weights / weights_per_block) * bytes_per_block)
    }
}

pub fn read_model_file_header(path: &str) -> std::io::Result<()> {
    let mut file = File::open(path)?;
    let mut buf = [0u8; 24];
    file.read_exact(&mut buf)?;
    println!("{:02x?}", buf);
    if &buf[0..4] != b"GGUF" {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Not valid format GGUF file"),
        ));
    }
    let vers = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    let tensors_count = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let metadata_count = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    println!(
        "Version : {}  Tensor Count: {}, Metadata Count: {}",
        vers, tensors_count, metadata_count
    );

    let mut tensor_stack: Vec<TensorInfo> = Vec::new();

    for _ in 0..metadata_count {
        let key = read_string(&mut file)?;
        let val_type = read_u32(&mut file)?;
        let value = read_value(&mut file, val_type)?;
        match &value {
            Value::Array(items) => println!("{} | type {} | {} items", key, val_type, items.len()),
            other => println!("{} | type {} | {:?}", key, val_type, other),
        }
    }
    println!("metadata ends at {}", file.stream_position()?);

    for i in 0..tensors_count {
        let tensor = TensorInfo::read_tensor_file(&mut file)?;
        let size = tensor.byte_size()?;
        tensor_stack.push(tensor);

        println!("Tensor {} Size : {}", i, size);
    }
    let data_start = align_up(file.stream_position()?, 32);
    let mut expected = 0;
    for tensor in &tensor_stack {
        if tensor.offset != expected {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "Tensor '{}' offset mismatch: expected {}, got {}",
                    tensor.name, expected, tensor.offset
                ),
            ));
        }
        expected = expected + tensor.byte_size()?;
    }
    let computed_model_size = data_start + expected;
    let model_file_size = file.metadata()?.len();
    println!("Data Start + Expected = {}", computed_model_size);
    if model_file_size != computed_model_size {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "Model Size : '{}' differs from the computed size : {}",
                model_file_size, computed_model_size
            ),
        ));
    }
    Ok(())
}

pub fn align_up(position: u64, alignment: u64) -> u64 {
    position.next_multiple_of(alignment)
}

pub fn read_string(file: &mut File) -> io::Result<String> {
    let mut buf_len = [0u8; 8];
    file.read_exact(&mut buf_len)?;
    let len = u64::from_le_bytes(buf_len);
    let mut buf_key = vec![0u8; len as usize];
    file.read_exact(&mut buf_key)?;
    String::from_utf8(buf_key).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))
}

pub fn read_u32(file: &mut File) -> io::Result<u32> {
    let mut buf_len = [0u8; 4];
    file.read_exact(&mut buf_len)?;
    let value_type = u32::from_le_bytes(buf_len);
    Ok(value_type)
}

pub fn read_f32(file: &mut File) -> io::Result<f32> {
    let mut buf_len = [0u8; 4];
    file.read_exact(&mut buf_len)?;
    let value_type = f32::from_le_bytes(buf_len);
    Ok(value_type)
}

pub fn read_i32(file: &mut File) -> io::Result<i32> {
    let mut buf = [0u8; 4];
    file.read_exact(&mut buf)?;
    Ok(i32::from_le_bytes(buf))
}

pub fn read_bool(file: &mut File) -> io::Result<bool> {
    let mut buf = [0u8; 1];
    file.read_exact(&mut buf)?;
    Ok(buf[0] != 0)
}

pub fn read_u64(file: &mut File) -> io::Result<u64> {
    let mut buf_len = [0u8; 8];
    file.read_exact(&mut buf_len)?;
    let value_type = u64::from_le_bytes(buf_len);
    Ok(value_type)
}

pub fn read_value(file: &mut File, val_type: u32) -> io::Result<Value> {
    match val_type {
        4 => {
            let number = read_u32(file)?;
            Ok(Value::U32(number))
        }
        8 => {
            let text = read_string(file)?;
            Ok(Value::Str(text))
        }
        6 => {
            let number = read_f32(file)?;
            Ok(Value::F32(number))
        }
        5 => {
            let number = read_i32(file)?;
            Ok(Value::I32(number))
        }
        7 => {
            let flag = read_bool(file)?;
            Ok(Value::Bool(flag))
        }
        9 => {
            let item_type = read_u32(file)?;
            let count = read_u64(file)?;
            let mut arr: Vec<Value> = Vec::new();
            for _ in 0..count {
                arr.push(read_value(file, item_type)?);
            }
            Ok(Value::Array(arr))
        }
        other => Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("unknown metadata value type {other}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use std::io::ErrorKind;

    use super::*;
    #[test]
    fn print_header() {
        read_model_file_header("/Users/asmitsingh/.cache/myfer/qwen2.5-0.5b-instruct-q4_k_m.gguf")
            .unwrap();
    }

    #[test]
    fn test_valid_gguf_file_parser() {
        let result = read_model_file_header("Cargo.toml").unwrap_err();
        assert_eq!(result.kind(), ErrorKind::InvalidData);
        assert_eq!(result.to_string(), "Not valid format GGUF file");
    }

    #[test]
    fn truncated_model() {
        let result =
            read_model_file_header("/Users/asmitsingh/.cache/myfer/truncated.gguf").unwrap_err();
        assert_eq!(result.kind(), ErrorKind::InvalidData)
    }
}
