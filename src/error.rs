#[derive(Debug, thiserror::Error)]
pub enum MlirError {
    #[error("parse error at {line}:{column}: {message}")]
    Parse { message: String, line: usize, column: usize },

    #[error("lowering error: {message}")]
    Lower { message: String },

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid module: {0}")]
    InvalidModule(String),

    #[error("dialect {0} happens error: {1}")]
    Dialect(&'static str, String),

    #[error("no insertion point")]
    NoInsertionPoint,

    #[error("attr {0} not found in operation")]
    AttrNotFound(String),

    #[error("attr {0} has unexpected type, expected {1}")]
    AttrTypeMismatch(String, &'static str),

    #[error("region {0} not found in operation")]
    RegionNotFound(usize),

    #[error("block {0} not found in region")]
    BlockNotFound(usize),

    #[error("pass error: {0}")]
    Pass(String),
}

pub type MlirResult<T> = std::result::Result<T, MlirError>;
