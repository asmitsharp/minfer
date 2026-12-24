pub mod quant;

use core::fmt;
use myfer_file::DType;
use std::borrow::Cow;
use std::io;

#[derive(Debug)]
pub enum ViewError {
    UnalignedBlock { offset: usize, block_size: usize },
    Shape(io::Error),
}

impl fmt::Display for ViewError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ViewError::UnalignedBlock { offset, block_size } => {
                write!(
                    f,
                    "offset {} is not aligned to block size {}",
                    offset, block_size
                )
            }
            ViewError::Shape(err) => write!(f, "{}", err),
        }
    }
}

#[derive(Debug)]
pub struct Tensor<'a> {
    /// Borrowed from someone else, or owned by this tensor.
    bytes: Cow<'a, [u8]>,
    shape: [usize; 4],
    strides: [usize; 4],
    dtype: DType,
}

impl<'a> Tensor<'a> {
    /// Pass a `&[u8]` to borrow the bytes, or a `Vec<u8>` to hand them over. Neither copies.
    pub fn new(
        bytes: impl Into<Cow<'a, [u8]>>,
        shape: [usize; 4],
        dtype: DType,
    ) -> io::Result<Tensor<'a>> {
        let bytes = bytes.into();
        let strides = strides(dtype, shape)?;
        let bytes_check = strides[3] * shape[3];
        if bytes_check != bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("expected {} bytes, got {}", bytes_check, bytes.len()),
            ));
        }

        Ok(Tensor {
            bytes,
            shape,
            strides,
            dtype,
        })
    }

    /// A view of `count` rows. It borrows from this tensor, so it can't outlive it.
    pub fn rows(&self, first_row: usize, count: usize) -> io::Result<Tensor<'_>> {
        if first_row + count > self.shape[1] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "requested {count} rows from row {first_row}, but the tensor has {}",
                    self.shape[1]
                ),
            ));
        }

        let start = first_row * self.strides[1];
        let end = (first_row + count) * self.strides[1];
        let slice = &self.bytes[start..end];
        let new_shape = [self.shape[0], count, 1, 1];

        Tensor::new(slice, new_shape, self.dtype)
    }

    pub fn reinterpret(
        &self,
        dtype: DType,
        offset: usize,
        shape: [usize; 4],
    ) -> Result<Tensor<'_>, ViewError> {
        let (_, bytes_per_block) = dtype.block_info();
        let block_size = bytes_per_block as usize;

        if offset % block_size != 0 {
            return Err(ViewError::UnalignedBlock { offset, block_size });
        }

        let s = strides(dtype, shape).map_err(ViewError::Shape)?;
        let needed = s[3] * shape[3];
        let end = offset + needed;

        let slice = self.bytes.get(offset..end).ok_or_else(|| {
            ViewError::Shape(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "requested {}..{} exceeds tensor length {}",
                    offset,
                    end,
                    self.bytes.len()
                ),
            ))
        })?;

        Tensor::new(slice, shape, dtype).map_err(ViewError::Shape)
    }
}

pub fn strides(dtype: DType, shape: [usize; 4]) -> io::Result<[usize; 4]> {
    let (_, bytes_per_block) = dtype.block_info();
    let block = bytes_per_block as usize;
    let row = dtype.row_bytes(shape[0] as u64)? as usize;
    let matrix = row * shape[1];
    let group = matrix * shape[2];
    Ok([block, row, matrix, group])
}

pub fn offset(index: [usize; 4], strides: [usize; 4]) -> usize {
    let mut position = 0;
    for i in 0..4 {
        position += index[i] * strides[i];
    }
    position
}

pub fn shape_4d(dims: &[u64]) -> io::Result<[usize; 4]> {
    if dims.len() > 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected at most 4 dims, got {}", dims.len()),
        ));
    }

    let mut shape = [1usize; 4];
    for (i, &dim) in dims.iter().enumerate() {
        shape[i] = dim as usize
    }

    Ok(shape)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_bias() {
        let s = strides(DType::F32, [128, 1, 1, 1]).unwrap();
        assert_eq!(s, [4, 512, 512, 512]);
        assert_eq!(offset([5, 0, 0, 0], s), 20);
    }

    #[test]
    fn q5_0_embedding_table() {
        let s = strides(DType::Q5_0, [896, 151936, 1, 1]).unwrap();
        assert_eq!(s, [22, 616, 93_592_576, 93_592_576]);
        assert_eq!(offset([0, 2, 0, 0], s), 1232);
        // Row 2, block 3: two rows down, then three blocks along.
        assert_eq!(offset([3, 2, 0, 0], s), 1232 + 66);
    }

    #[test]
    fn refuses_a_row_that_cuts_a_block() {
        let err = strides(DType::Q5_0, [100, 1, 1, 1]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("100"));
    }

    #[test]
    fn tensor_new_validates_byte_length() {
        let shape = [64, 3, 1, 1];
        let dtype = DType::Q5_0;
        let expected_size = 132;

        let ok_bytes = vec![0u8; expected_size];
        assert!(Tensor::new(&ok_bytes, shape, dtype).is_ok());

        let short_bytes = vec![0u8; expected_size - 1];
        let short_err = Tensor::new(&short_bytes, shape, dtype);
        assert!(short_err.is_err());

        let long_bytes = vec![0u8; expected_size + 1];
        let long_err = Tensor::new(&long_bytes, shape, dtype);
        assert!(long_err.is_err());
    }

    #[test]
    fn rows_returns_zero_copy_view() {
        let bytes = vec![0u8; 132];
        let tensor = Tensor::new(&bytes, [64, 3, 1, 1], DType::Q5_0).unwrap();

        let view = tensor.rows(1, 2).unwrap();
        assert_eq!(view.shape, [64, 2, 1, 1]);
        assert_eq!(view.bytes.len(), 88);
        assert_eq!(view.strides, [22, 44, 88, 88]);
        assert_eq!(view.bytes.as_ptr(), bytes[44..].as_ptr());

        // out of bounds: row 2 + 2 rows = 4 > 3.
        assert!(tensor.rows(2, 2).is_err());
    }

    /// The bytes are created here, but the tensor takes them with it when it leaves.
    fn make_owned_tensor() -> Tensor<'static> {
        let bytes = vec![0u8; 132];
        Tensor::new(bytes, [64, 3, 1, 1], DType::Q5_0).unwrap()
    }

    #[test]
    fn owned_tensor_gives_zero_copy_views() {
        let tensor = make_owned_tensor();
        assert!(matches!(tensor.bytes, Cow::Owned(_)));

        let view = tensor.rows(1, 2).unwrap();
        assert!(matches!(view.bytes, Cow::Borrowed(_)));
        assert_eq!(view.bytes.as_ptr(), tensor.bytes[44..].as_ptr());
    }

    #[test]
    fn new_does_not_copy_a_vec() {
        let bytes = vec![0u8; 132];
        let before = bytes.as_ptr();
        let tensor = Tensor::new(bytes, [64, 3, 1, 1], DType::Q5_0).unwrap();
        assert_eq!(tensor.bytes.as_ptr(), before);
    }

    #[test]
    fn reinterpret_checks_alignment_and_bounds() {
        // Q5_0 [896, 2, 1, 1]: 896 / 32 = 28 blocks * 22 bytes = 616 bytes/row * 2 = 1232 bytes
        let bytes = vec![0u8; 1232];
        let tensor = Tensor::new(&bytes, [896, 2, 1, 1], DType::Q5_0).unwrap();

        // 1. Q5_0 at 308, [32, 1, 1, 1] -> works, 22 bytes long
        let v1 = tensor.reinterpret(DType::Q5_0, 308, [32, 1, 1, 1]).unwrap();
        assert_eq!(v1.bytes.len(), 22);

        // 2. Q4_K at 144, [256, 1, 1, 1] -> works, 144 bytes long
        let v2 = tensor
            .reinterpret(DType::Q4_K, 144, [256, 1, 1, 1])
            .unwrap();
        assert_eq!(v2.bytes.len(), 144);

        // 3. Q4_K at 616, [256, 1, 1, 1] -> UnalignedBlock(616, 144)
        let err3 = tensor
            .reinterpret(DType::Q4_K, 616, [256, 1, 1, 1])
            .unwrap_err();
        assert!(matches!(
            err3,
            ViewError::UnalignedBlock {
                offset: 616,
                block_size: 144
            }
        ));

        // 4. Q4_K at 1152, [256, 1, 1, 1] -> refused (1152 + 144 = 1296 > 1232)
        let err4 = tensor
            .reinterpret(DType::Q4_K, 1152, [256, 1, 1, 1])
            .unwrap_err();
        assert!(matches!(err4, ViewError::Shape(_)));
    }

    #[test]
    fn reads_real_token_embd_row() {
        let home = std::env::var("HOME").unwrap();
        let path = format!("{home}/.cache/myfer/qwen2.5-0.5b-instruct-q4_k_m.gguf");

        let gguf = myfer_file::read_model_file_header(&path).unwrap();
        let info = gguf
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .expect("token_embd.weight not found");

        let shape = shape_4d(&info.dims).unwrap();
        let bytes = myfer_file::read_tensor_bytes(&path, &gguf, info).unwrap();

        let tensor = Tensor::new(&bytes, shape, info.tensor_type).unwrap();
        let row = tensor.rows(12_345, 1).unwrap();

        assert_eq!(row.bytes.len(), 616);
        assert_eq!(&row.bytes[..4], &[0x98, 0x18, 0x8a, 0xc4]);
    }

    #[test]
    fn all_tensors_match_file_spacing() {
        let home = std::env::var("HOME").unwrap();
        let path = format!("{home}/.cache/myfer/qwen2.5-0.5b-instruct-q4_k_m.gguf");

        let gguf = myfer_file::read_model_file_header(&path).unwrap();
        let file_len = std::fs::metadata(&path).unwrap().len();

        let mut tensors: Vec<_> = gguf.tensors.iter().collect();
        tensors.sort_by_key(|t| t.offset);

        for i in 0..tensors.len() {
            let info = tensors[i];
            let shape = shape_4d(&info.dims).unwrap();
            let s = strides(info.tensor_type, shape).unwrap();
            let expected = s[3] * shape[3];

            let actual_space = if i + 1 < tensors.len() {
                tensors[i + 1].offset - info.offset
            } else {
                file_len - (gguf.data_start + info.offset)
            };

            assert_eq!(
                expected as u64, actual_space,
                "size mismatch for tensor {}",
                info.name
            );
        }
    }
}
