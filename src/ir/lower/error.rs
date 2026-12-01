use crate::MlirError;

impl From<LowerError> for MlirError {
    fn from(err: LowerError) -> Self {
        MlirError::Lower { message: err.to_string() }
    }
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum LowerError {
    #[error("undefined value '{0}'")]
    UndefinedValue(String),

    #[error("operand count {0} does not match input type count {1}")]
    OperandTypeCount(usize, usize),

    #[error("result binding count {0} does not match result type count {1}")]
    ResultTypeCount(usize, usize),

    #[error("duplicate block label '{0}'")]
    DuplicateBlockLabel(String),

    #[error("unknown successor block '{0}'")]
    UnknownSuccessor(String),

    #[error("duplicate attribute '{0}'")]
    DuplicateAttribute(String),

    #[error("unsupported type '{0}'")]
    UnsupportedType(String),

    #[error("unsupported attribute '{0}'")]
    UnsupportedAttribute(String),

    #[error("invalid attribute '{0}'")]
    InvalidAttribute(String),

    #[error("unsupported location '{0}'")]
    UnsupportedLocation(String),

    #[error("invalid location '{0}'")]
    InvalidLocation(String),
}
