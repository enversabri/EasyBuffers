use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BufferError {
    NotFound(String),
    InvalidArgument(String),
    Closed,
    ReadOnly,
    WriterDead(String),
    Io(String),
}

impl fmt::Display for BufferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(msg)
            | Self::InvalidArgument(msg)
            | Self::WriterDead(msg)
            | Self::Io(msg) => {
                write!(f, "{msg}")
            }
            Self::Closed => write!(f, "Buffer kapatılmış!"),
            Self::ReadOnly => write!(f, "Salt-okunur (read-only) buffer'a yazılamaz!"),
        }
    }
}

impl std::error::Error for BufferError {}

impl From<std::io::Error> for BufferError {
    fn from(err: std::io::Error) -> Self {
        match err.kind() {
            std::io::ErrorKind::NotFound => Self::NotFound(err.to_string()),
            _ => Self::Io(err.to_string()),
        }
    }
}

#[cfg(feature = "python")]
impl From<BufferError> for pyo3::PyErr {
    fn from(err: BufferError) -> Self {
        match err {
            BufferError::NotFound(msg) => pyo3::exceptions::PyFileNotFoundError::new_err(msg),
            BufferError::InvalidArgument(msg) => pyo3::exceptions::PyValueError::new_err(msg),
            BufferError::Closed => pyo3::exceptions::PyRuntimeError::new_err("Buffer kapatılmış!"),
            BufferError::ReadOnly => {
                pyo3::exceptions::PyPermissionError::new_err("Salt-okunur buffer'a yazılamaz!")
            }
            BufferError::WriterDead(msg) => pyo3::exceptions::PyRuntimeError::new_err(msg),
            BufferError::Io(msg) => pyo3::exceptions::PyRuntimeError::new_err(msg),
        }
    }
}
