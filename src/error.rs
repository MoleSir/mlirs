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
}

pub type MlirResult<T> = std::result::Result<T, MlirError>;
