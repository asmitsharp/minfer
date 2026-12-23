use std::{
    fs::File,
    io::{self, ErrorKind, Read, Seek, SeekFrom},
};

#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    Q5_0 = 6,
    Q8_0 = 8,
    Q4_K = 12,
    Q6_K = 14,
}

impl DType {
    pub fn block_info(&self) -> (u64, u64) {
        match self {
            DType::F32 => (1, 4),
            DType::Q5_0 => (32, 22),
            DType::Q8_0 => (32, 34),
            DType::Q4_K => (256, 144),
            DType::Q6_K => (256, 210),
        }
    }

    /// Bytes in one row of `weights` weights. A row must be made of whole blocks.
    pub fn row_bytes(&self, weights: u64) -> io::Result<u64> {
        let (weights_per_block, bytes_per_block) = self.block_info();
        if weights % weights_per_block != 0 {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("a row of {weights} weights is not a multiple of the {self:?} block size {weights_per_block}"),
            ));
        }
        Ok(weights / weights_per_block * bytes_per_block)
    }
}

impl TryFrom<u32> for DType {
    type Error = io::Error;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(DType::F32),
            6 => Ok(DType::Q5_0),
            8 => Ok(DType::Q8_0),
            12 => Ok(DType::Q4_K),
            14 => Ok(DType::Q6_K),
            other => Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("Unsupported tensor type: {other}"),
            )),
        }
    }
}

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
pub struct GgufFile {
    pub version: u32,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub data_start: u64,
}

#[derive(Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub tensor_type: DType,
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
        let raw_type = read_u32(file)?;
        let tensor_type = DType::try_from(raw_type)?;
        let offset = read_u64(file)?;

        Ok(TensorInfo {
            name,
            dims,
            tensor_type,
            offset,
        })
    }

    pub fn byte_size(&self) -> io::Result<u64> {
        let Some(row_length) = self.dims.first() else {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("tensor '{}' has no dimensions", self.name),
            ));
        };
        let rows: u64 = self.dims[1..].iter().product();
        Ok(self.tensor_type.row_bytes(*row_length)? * rows)
    }
}

pub fn read_model_file_header(path: &str) -> std::io::Result<GgufFile> {
    let mut file = File::open(path)?;
    let mut buf = [0u8; 24];
    read_bytes(&mut file, &mut buf, "header")?;
    //println!("{:02x?}", buf);
    if &buf[0..4] != b"GGUF" {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Not valid format GGUF file"),
        ));
    }
    let vers = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    let tensors_count = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let metadata_count = u64::from_le_bytes(buf[16..24].try_into().unwrap());

    if vers != 3 {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "Model Version : '{}' is not the expected version : {}",
                vers, 3
            ),
        ));
    }

    println!(
        "Version : {}  Tensor Count: {}, Metadata Count: {}",
        vers, tensors_count, metadata_count
    );

    let mut tensor_stack: Vec<TensorInfo> = Vec::new();
    let mut metadata: Vec<(String, Value)> = Vec::new();

    for _ in 0..metadata_count {
        let key = read_string(&mut file)?;
        let val_type = read_u32(&mut file)?;
        let value = read_value(&mut file, val_type)?;
        metadata.push((key, value));
    }
    //println!("metadata ends at {}", file.stream_position()?);

    for _ in 0..tensors_count {
        let tensor = TensorInfo::read_tensor_file(&mut file)?;
        tensor_stack.push(tensor);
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
    //println!("Data Start + Expected = {}", computed_model_size);
    if model_file_size != computed_model_size {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!(
                "Model Size : '{}' differs from the computed size : {}",
                model_file_size, computed_model_size
            ),
        ));
    }
    Ok(GgufFile {
        version: vers,
        metadata,
        tensors: tensor_stack,
        data_start,
    })
}

pub fn align_up(position: u64, alignment: u64) -> u64 {
    position.next_multiple_of(alignment)
}

/// Fills `buf` from the file. If it can't, the error says what was being read and where.
fn read_bytes(file: &mut File, buf: &mut [u8], what: &str) -> io::Result<()> {
    let position = file.stream_position()?;
    file.read_exact(buf).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("Failed to read {what} at offset {position}: {e}"),
        )
    })
}

pub fn read_string(file: &mut File) -> io::Result<String> {
    let mut buf_len = [0u8; 8];
    read_bytes(file, &mut buf_len, "string length")?;
    let len = u64::from_le_bytes(buf_len);

    // Check the length before allocating: a damaged file can claim any number.
    let position = file.stream_position()?;
    let remaining = file.metadata()?.len().saturating_sub(position);
    if len > remaining {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            format!("string at byte {position} claims {len} bytes, but only {remaining} are left"),
        ));
    }

    let mut buf_key = vec![0u8; len as usize];
    read_bytes(file, &mut buf_key, "string text")?;
    String::from_utf8(buf_key).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))
}

pub fn read_u32(file: &mut File) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    read_bytes(file, &mut buf, "u32")?;
    Ok(u32::from_le_bytes(buf))
}

pub fn read_f32(file: &mut File) -> io::Result<f32> {
    let mut buf = [0u8; 4];
    read_bytes(file, &mut buf, "f32")?;
    Ok(f32::from_le_bytes(buf))
}

pub fn read_i32(file: &mut File) -> io::Result<i32> {
    let mut buf = [0u8; 4];
    read_bytes(file, &mut buf, "i32")?;
    Ok(i32::from_le_bytes(buf))
}

pub fn read_bool(file: &mut File) -> io::Result<bool> {
    let mut buf = [0u8; 1];
    read_bytes(file, &mut buf, "bool")?;
    Ok(buf[0] != 0)
}

pub fn read_u64(file: &mut File) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    read_bytes(file, &mut buf, "u64")?;
    Ok(u64::from_le_bytes(buf))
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

pub fn read_tensor_bytes(path: &str, gguf: &GgufFile, tensor: &TensorInfo) -> io::Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let start = gguf.data_start + tensor.offset;
    file.seek(SeekFrom::Start(start))?;

    let size = tensor.byte_size()? as usize;
    let mut bytes_buffer: Vec<u8> = vec![0u8; size];
    read_bytes(&mut file, &mut bytes_buffer, &tensor.name)?;

    Ok(bytes_buffer)
}
#[cfg(test)]
mod tests {
    use std::io::ErrorKind;

    use super::*;
    #[test]
    fn print_header() {
        let gguf = read_model_file_header(
            "/Users/asmitsingh/.cache/myfer/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        )
        .unwrap();
        assert_eq!(gguf.tensors.len(), 291);
        assert_eq!(gguf.metadata.len(), 26);
        assert_eq!(gguf.data_start, 5947744);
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

    /// Builds a 24-byte GGUF header with no tensors.
    fn fake_header(version: u32, metadata_count: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&version.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        bytes.extend_from_slice(&metadata_count.to_le_bytes());
        bytes
    }

    /// Saves the bytes as a temporary file, reads it, and returns the error.
    fn read_fake_file(name: &str, bytes: &[u8]) -> io::Error {
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, bytes).unwrap();
        read_model_file_header(path.to_str().unwrap()).unwrap_err()
    }

    #[test]
    fn refuses_wrong_version() {
        let bytes = fake_header(4, 0);
        let err = read_fake_file("myfer_bad_version.gguf", &bytes);
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("'4'"));
    }

    #[test]
    fn refuses_huge_string_length() {
        let mut bytes = fake_header(3, 1);
        bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // length of the first key
        let err = read_fake_file("myfer_huge_string.gguf", &bytes);
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("at byte 32"));
    }

    #[test]
    fn names_the_field_when_file_ends_early() {
        let mut bytes = fake_header(3, 1);
        bytes.extend_from_slice(&[0u8; 4]); // half of the first key's length
        let err = read_fake_file("myfer_ends_early.gguf", &bytes);
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
        assert!(err.to_string().contains("string length at offset 24"));
    }

    #[test]
    fn dtype_error_check() {
        let err = DType::try_from(99).unwrap_err();
        assert!(err.to_string().contains("99"))
    }
}
