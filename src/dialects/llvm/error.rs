use crate::MlirError;

#[derive(Debug, thiserror::Error)]
pub enum LlvmDialectError {
    #[error("expected operation `{expected}`, but got `{actual}`")]
    UnexpectedOperation { expected: String, actual: String },

    #[error("llvm.mlir.constant requires an integer or float attribute")]
    ConstantRequiresNumericValue,

    #[error("llvm.mlir.constant value must be a typed attribute")]
    ConstantRequiresTypedValue,

    #[error("llvm.mlir.constant expects exactly one result, found {0}")]
    ConstantResultCount(usize),

    #[error("llvm.mlir.constant expects no operands, found {0}")]
    ConstantOperandCount(usize),

    #[error("llvm.mlir.constant result type does not match value attribute type")]
    ConstantResultTypeMismatch,

    #[error("expect llvm function type, but got {0}")]
    ExpectFunctionType(String),

    #[error("llvm.func arguments out of range {0} >= {1}")]
    ArgumentIndexOutOfRange(usize, usize),

    #[error("llvm.func expects no operands, found {0}")]
    FunctionOperandCount(usize),

    #[error("llvm.func expects no results, found {0}")]
    FunctionResultCount(usize),

    #[error("llvm.func expects {expected} block arguments, found {actual}")]
    FunctionArgumentCount { expected: usize, actual: usize },

    #[error("llvm.func argument {index} type mismatch: expected {expected}, got {actual}")]
    FunctionArgumentTypeMismatch { index: usize, expected: String, actual: String },

    #[error("llvm.return expects zero or one operand, found {0}")]
    ReturnOperandCount(usize),

    #[error("llvm.return expects no results, found {0}")]
    ReturnResultCount(usize),

    #[error("llvm.call expects at most one result, found {0}")]
    CallResultCount(usize),

    #[error("{op} expects {expected} operands, found {actual}")]
    OperandCount { op: &'static str, expected: usize, actual: usize },

    #[error("{op} expects {expected} results, found {actual}")]
    ResultCount { op: &'static str, expected: usize, actual: usize },

    #[error("expected integer operand for {op}, got {actual}")]
    ExpectedIntegerType { op: &'static str, actual: String },

    #[error("expected float operand for {op}, got {actual}")]
    ExpectedFloatType { op: &'static str, actual: String },

    #[error("{op} operands must have the same type, got {lhs} and {rhs}")]
    OperandTypeMismatch { op: &'static str, lhs: String, rhs: String },

    #[error("{op} result type {actual} does not match operand type {expected}")]
    ResultTypeMismatch { op: &'static str, expected: String, actual: String },

    #[error("{op} has invalid `{attribute}` attribute")]
    InvalidAttribute { op: &'static str, attribute: &'static str },

    #[error("invalid comparison predicate `{predicate}` for {op}")]
    InvalidPredicate { op: &'static str, predicate: String },

    #[error("expected pointer operand for {op}, got {actual}")]
    ExpectedPointerType { op: &'static str, actual: String },

    #[error("expected pointer result type for {op}, got {actual}")]
    ExpectedPointerResult { op: &'static str, actual: String },

    #[error("llvm.mlir.global initializer must be a typed attribute")]
    GlobalInitializerRequiresType,

    #[error("llvm.mlir.global initializer type {actual} does not match global type {expected}")]
    GlobalInitializerTypeMismatch { expected: String, actual: String },

    #[error("{op} condition must be i1, got {actual}")]
    ExpectedI1Condition { op: &'static str, actual: String },

    #[error("{op} expects {expected} successors, found {actual}")]
    SuccessorCount { op: &'static str, expected: usize, actual: usize },

    #[error("{op} expects {expected} block operands, found {actual}")]
    BlockOperandCount { op: &'static str, expected: usize, actual: usize },

    #[error("{op} block operand {index} type mismatch: expected {expected}, got {actual}")]
    BlockOperandTypeMismatch { op: &'static str, index: usize, expected: String, actual: String },

    #[error("{op} invalid cast from {from} to {to}: {reason}")]
    InvalidCast { op: &'static str, from: String, to: String, reason: &'static str },

    #[error("{op} expects at least one successor")]
    MissingSuccessor { op: &'static str },

    #[error("{op} case_values count {actual} does not match successor count {expected}")]
    SwitchCaseCount { op: &'static str, expected: usize, actual: usize },

    #[error("{op} has duplicate case value {value}")]
    DuplicateCaseValue { op: &'static str, value: i64 },

    #[error("{op} case value type {actual} does not match condition type {expected}")]
    CaseValueTypeMismatch { op: &'static str, expected: String, actual: String },

    #[error("{op} result type cannot be void or function, got {actual}")]
    InvalidResultType { op: &'static str, actual: String },

    #[error("{op} result type must be aggregate, got {actual}")]
    ExpectedAggregateResult { op: &'static str, actual: String },

    #[error("{op} has invalid atomic ordering `{ordering}`")]
    InvalidAtomicOrdering { op: &'static str, ordering: String },

    #[error("{op} has invalid atomic binop `{binop}`")]
    InvalidAtomicBinOp { op: &'static str, binop: String },

    #[error("{op} has invalid cmpxchg ordering: success `{success}`, failure `{failure}`")]
    InvalidCmpxchgOrdering { op: &'static str, success: String, failure: String },

    #[error("{op} result type must be !llvm.struct<({expected}, i1)>, got {actual}")]
    ExpectedCmpxchgResult { op: &'static str, expected: String, actual: String },
}

impl From<LlvmDialectError> for MlirError {
    fn from(error: LlvmDialectError) -> Self {
        MlirError::Dialect("llvm", error.to_string())
    }
}
