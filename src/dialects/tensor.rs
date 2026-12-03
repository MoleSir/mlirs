use crate::{
    MlirError, MlirResult, Ref,
    ir::{Context, Dialect, DialectDefine, IndexType, Op, Operation, OperationBuilderOptions, TensorType, Type, Value},
};

// ====================================================================================== //
//               TensorDialect
// ====================================================================================== //

pub struct TensorDialect;

impl DialectDefine for TensorDialect {
    fn namespace(&self) -> &'static str {
        "tensor"
    }

    fn initialize_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}
}

fn tensor_element_and_rank(ty: &Ref<Type>) -> MlirResult<(Ref<Type>, usize)> {
    let ty = ty.read();
    let tensor = ty
        .data_ref::<TensorType>()
        .ok_or_else(|| TensorDialectError::ExpectedTensorType(ty.display()).to_mlir_err())?;
    Ok((tensor.element.clone(), tensor.shape.0.len()))
}

fn check_index(value: &Ref<Value>) -> MlirResult<()> {
    let ty = value.read().ty.clone();
    let ty = ty.read();
    if ty.data_ref::<IndexType>().is_none() {
        return Err(TensorDialectError::ExpectedIndexType(ty.display()).to_mlir_err());
    }
    Ok(())
}

fn check_tensor_and_indices(tensor: &Ref<Value>, indices: &[Ref<Value>]) -> MlirResult<(Ref<Type>, Ref<Type>)> {
    let tensor_ty = tensor.read().ty.clone();
    let (element_ty, rank) = tensor_element_and_rank(&tensor_ty)?;

    if indices.len() != rank {
        return Err(TensorDialectError::IndexCountMismatch { expected: rank, actual: indices.len() }.to_mlir_err());
    }

    for index in indices {
        check_index(index)?;
    }

    Ok((tensor_ty, element_ty))
}

fn type_name(ty: &Ref<Type>) -> String {
    ty.read().display()
}

// ====================================================================================== //
//               ExtractOp
// ====================================================================================== //

pub struct ExtractOp {
    pub operation: Ref<Operation>,
    pub tensor: Ref<Value>,
    pub indices: Vec<Ref<Value>>,
    pub result: Ref<Value>,
}

impl ExtractOp {
    pub const NAME: &'static str = "tensor.extract";
}

impl Op for ExtractOp {
    type Args = (Ref<Value>, Vec<Ref<Value>>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                TensorDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (tensor, indices, result) = {
            let operation = operation.read();
            let tensor = operation
                .operands
                .first()
                .cloned()
                .ok_or_else(|| TensorDialectError::MissingTensorOperand(Self::NAME).to_mlir_err())?;
            let indices = operation.operands[1..].to_vec();

            if operation.results.len() != 1 {
                return Err(TensorDialectError::ResultCount(Self::NAME, operation.results.len()).to_mlir_err());
            }
            let result = operation.results[0].clone();

            (tensor, indices, result)
        };

        let (_, element_ty) = check_tensor_and_indices(&tensor, &indices)?;
        if result.read().ty != element_ty {
            return Err(TensorDialectError::ResultTypeMismatch {
                expected: type_name(&element_ty),
                actual: type_name(&result.read().ty),
            }
            .to_mlir_err());
        }

        Ok(Self { operation, tensor, indices, result })
    }

    fn create_impl(
        context: &mut Context,
        (tensor, indices): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let (_, element_ty) = check_tensor_and_indices(&tensor, &indices)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operand(tensor.clone())
            .operands(indices.clone())
            .result_type(element_ty)
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, tensor, indices, result })
    }
}

pub fn extract(
    context: &mut Context,
    tensor: Ref<Value>,
    indices: impl IntoIterator<Item = Ref<Value>>,
) -> MlirResult<ExtractOp> {
    <ExtractOp as Op>::create(context, (tensor, indices.into_iter().collect()), ())
}

// ====================================================================================== //
//               InsertOp
// ====================================================================================== //

pub struct InsertOp {
    pub operation: Ref<Operation>,
    pub scalar: Ref<Value>,
    pub tensor: Ref<Value>,
    pub indices: Vec<Ref<Value>>,
    pub result: Ref<Value>,
}

impl InsertOp {
    pub const NAME: &'static str = "tensor.insert";
}

impl Op for InsertOp {
    type Args = (Ref<Value>, Ref<Value>, Vec<Ref<Value>>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                TensorDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (scalar, tensor, indices, result) = {
            let operation = operation.read();
            if operation.operands.is_empty() {
                return Err(TensorDialectError::MissingScalarOperand(Self::NAME).to_mlir_err());
            }
            if operation.operands.len() < 2 {
                return Err(TensorDialectError::MissingTensorOperand(Self::NAME).to_mlir_err());
            }

            let scalar = operation.operands[0].clone();
            let tensor = operation.operands[1].clone();
            let indices = operation.operands[2..].to_vec();

            if operation.results.len() != 1 {
                return Err(TensorDialectError::ResultCount(Self::NAME, operation.results.len()).to_mlir_err());
            }
            let result = operation.results[0].clone();

            (scalar, tensor, indices, result)
        };

        let (tensor_ty, element_ty) = check_tensor_and_indices(&tensor, &indices)?;
        let scalar_ty = scalar.read().ty.clone();
        if scalar_ty != element_ty {
            return Err(TensorDialectError::ElementTypeMismatch {
                expected: type_name(&element_ty),
                actual: type_name(&scalar_ty),
            }
            .to_mlir_err());
        }
        if result.read().ty != tensor_ty {
            return Err(TensorDialectError::ResultTypeMismatch {
                expected: type_name(&tensor_ty),
                actual: type_name(&result.read().ty),
            }
            .to_mlir_err());
        }

        Ok(Self { operation, scalar, tensor, indices, result })
    }

    fn create_impl(
        context: &mut Context,
        (scalar, tensor, indices): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let (tensor_ty, element_ty) = check_tensor_and_indices(&tensor, &indices)?;
        let scalar_ty = scalar.read().ty.clone();
        if scalar_ty != element_ty {
            return Err(TensorDialectError::ElementTypeMismatch {
                expected: type_name(&element_ty),
                actual: type_name(&scalar_ty),
            }
            .to_mlir_err());
        }

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([scalar.clone(), tensor.clone()])
            .operands(indices.clone())
            .result_type(tensor_ty)
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, scalar, tensor, indices, result })
    }
}

pub fn insert(
    context: &mut Context,
    scalar: Ref<Value>,
    tensor: Ref<Value>,
    indices: impl IntoIterator<Item = Ref<Value>>,
) -> MlirResult<InsertOp> {
    <InsertOp as Op>::create(context, (scalar, tensor, indices.into_iter().collect()), ())
}

// ====================================================================================== //
//               Error
// ====================================================================================== //

#[derive(Debug, thiserror::Error)]
pub enum TensorDialectError {
    #[error("expected operation `{expected}`, but got `{actual}`")]
    UnexpectedOperation { expected: String, actual: String },

    #[error("expected tensor type, but got {0}")]
    ExpectedTensorType(String),

    #[error("expected index type, but got {0}")]
    ExpectedIndexType(String),

    #[error("expected {expected} indices, got {actual}")]
    IndexCountMismatch { expected: usize, actual: usize },

    #[error("expected element type {expected}, got {actual}")]
    ElementTypeMismatch { expected: String, actual: String },

    #[error("expected result type {expected}, got {actual}")]
    ResultTypeMismatch { expected: String, actual: String },

    #[error("{0} has no tensor operand")]
    MissingTensorOperand(&'static str),

    #[error("{0} has no scalar operand")]
    MissingScalarOperand(&'static str),

    #[error("{0} must have exactly one result, got {1}")]
    ResultCount(&'static str, usize),
}

impl TensorDialectError {
    fn to_mlir_err(self) -> MlirError {
        MlirError::Dialect("tensor", self.to_string())
    }
}

impl Into<MlirError> for TensorDialectError {
    fn into(self) -> MlirError {
        self.to_mlir_err()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MlirError;
    use crate::dialects::arith::{self, ArithDialect};
    use crate::insertion_point;
    use crate::ir::Module;

    fn make_tensor(context: &mut Context, tensor_ty: Ref<Type>) -> Ref<Value> {
        context.operation_builder("test.tensor").result_type(tensor_ty).build().read().results[0].clone()
    }

    #[test]
    fn builds_extract_and_insert() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(TensorDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        let index_ty = context.type_index();
        let tensor_ty = context.type_tensor(i32_ty.clone(), (2, 3));
        let tensor = make_tensor(&mut context, tensor_ty.clone());

        let i = arith::constant(&mut context, index_ty.clone(), 0i64).expect("index i");
        let j = arith::constant(&mut context, index_ty, 1i64).expect("index j");

        let extract_op = super::extract(&mut context, tensor.clone(), [i.clone(), j.clone()]).expect("extract");
        assert_eq!(extract_op.operation.read().name, "tensor.extract");
        assert!(extract_op.tensor == tensor);
        assert_eq!(extract_op.indices.len(), 2);
        assert_eq!(extract_op.result.read().ty.read().display(), "i32");

        let scalar = arith::constant(&mut context, i32_ty, 42i64).expect("scalar");
        let insert_op = super::insert(&mut context, scalar.clone(), tensor.clone(), [i, j]).expect("insert");
        assert_eq!(insert_op.operation.read().name, "tensor.insert");
        assert_eq!(insert_op.operation.read().operands.len(), 4);
        assert!(insert_op.scalar == scalar);
        assert!(insert_op.tensor == tensor);
        assert_eq!(insert_op.result.read().ty.read().display(), "tensor<2x3xi32>");
        assert!(insert_op.result != tensor);

        let extract_view = ExtractOp::from_operation(extract_op.operation.clone()).expect("extract view");
        assert!(extract_view.tensor == tensor);
        assert!(extract_view.result == extract_op.result);

        let insert_view = InsertOp::from_operation(insert_op.operation.clone()).expect("insert view");
        assert!(insert_view.scalar == scalar);
        assert!(insert_view.tensor == tensor);
        assert!(insert_view.result == insert_op.result);
    }

    #[test]
    fn rejects_invalid_extract_and_insert() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        let index_ty = context.type_index();
        let tensor_ty = context.type_tensor(i32_ty.clone(), (2, 3));
        let tensor = make_tensor(&mut context, tensor_ty);
        let i = arith::constant(&mut context, index_ty.clone(), 0i64).expect("index i");
        let value = arith::constant(&mut context, i32_ty.clone(), 0i64).expect("value");

        let err = match super::extract(&mut context, tensor.clone(), [i.clone()]) {
            Ok(_) => panic!("expected rank mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("tensor", _)));

        let err = match super::extract(&mut context, tensor.clone(), [value.clone(), i.clone()]) {
            Ok(_) => panic!("expected non-index operand"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("tensor", _)));

        let err = match super::insert(&mut context, i.clone(), tensor, [i.clone(), i]) {
            Ok(_) => panic!("expected scalar type mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("tensor", _)));
    }
}
