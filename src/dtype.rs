#[repr(u16)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum DType {
    Bool = 0,
    Int8 = 1,
    UInt8 = 2,
    Int16 = 3,
    UInt16 = 4,
    Int32 = 5,
    UInt32 = 6,
    Int64 = 7,
    UInt64 = 8,
    Float32 = 11,
    Float64 = 12,
}
impl DType {
    pub const fn item_size(self) -> usize {
        match self {
            Self::Bool | Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 => 2,
            Self::Int32 | Self::UInt32 | Self::Float32 => 4,
            Self::Int64 | Self::UInt64 | Self::Float64 => 8,
        }
    }
    pub fn from_numpy_num(num: i32) -> Result<Self, String> {
        u16::try_from(num)
            .ok()
            .and_then(|v| Self::try_from(v).ok())
            .ok_or_else(|| format!("Desteklenmeyen numpy dtype num: {num}"))
    }
}

impl TryFrom<u16> for DType {
    type Error = u16;
    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Bool),
            1 => Ok(Self::Int8),
            2 => Ok(Self::UInt8),
            3 => Ok(Self::Int16),
            4 => Ok(Self::UInt16),
            5 => Ok(Self::Int32),
            6 => Ok(Self::UInt32),
            7 => Ok(Self::Int64),
            8 => Ok(Self::UInt64),
            11 => Ok(Self::Float32),
            12 => Ok(Self::Float64),
            other => Err(other),
        }
    }
}
