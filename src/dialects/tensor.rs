use crate::{
    IntoRef, MlirError, MlirResult, Ref,
    ir::{
        Context, Dialect, DialectDefine, Dim, IndexType, Op, Operation, OperationBuilderOptions, Shape, TensorType,
        Type, Value,
    },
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

fn tensor_element_and_shape(ty: &Ref<Type>) -> MlirResult<(Ref<Type>, Vec<Dim>)> {
    let ty = ty.read();
    let tensor = ty
        .data_ref::<TensorType>()
        .ok_or_else(|| TensorDialectError::ExpectedTensorType(ty.display()).to_mlir_err())?;
    Ok((tensor.element.clone(), tensor.shape.0.clone()))
}

fn check_empty_sizes(dynamic_sizes: &[Ref<Value>], tensor_ty: &Ref<Type>) -> MlirResult<()> {
    let (_, shape) = tensor_element_and_shape(tensor_ty)?;
    let dynamic_count = shape.iter().filter(|dim| dim.is_dynamic()).count();

    if dynamic_sizes.len() != dynamic_count {
        return Err(TensorDialectError::DynamicSizeCountMismatch {
            expected: dynamic_count,
            actual: dynamic_sizes.len(),
        }
        .to_mlir_err());
    }

    for size in dynamic_sizes {
        check_index(size)?;
    }

    Ok(())
}

fn check_elements(elements: &[Ref<Value>], tensor_ty: &Ref<Type>) -> MlirResult<()> {
    let (element_ty, shape) = tensor_element_and_shape(tensor_ty)?;

    if shape.iter().any(|dim| dim.is_dynamic()) {
        return Err(TensorDialectError::ExpectedStaticShape(type_name(tensor_ty)).to_mlir_err());
    }

    let expected: usize = shape.iter().filter_map(|dim| dim.value()).product();
    if elements.len() != expected {
        return Err(TensorDialectError::ElementCountMismatch { expected, actual: elements.len() }.to_mlir_err());
    }

    for element in elements {
        let ty = element.read().ty.clone();
        if ty != element_ty {
            return Err(TensorDialectError::ElementTypeMismatch {
                expected: type_name(&element_ty),
                actual: type_name(&ty),
            }
            .to_mlir_err());
        }
    }

    Ok(())
}

fn check_splat(scalar: &Ref<Value>, tensor_ty: &Ref<Type>) -> MlirResult<()> {
    let (element_ty, _) = tensor_element_and_shape(tensor_ty)?;
    let scalar_ty = scalar.read().ty.clone();
    if scalar_ty != element_ty {
        return Err(TensorDialectError::ElementTypeMismatch {
            expected: type_name(&element_ty),
            actual: type_name(&scalar_ty),
        }
        .to_mlir_err());
    }
    Ok(())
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

pub fn extract<I>(context: &mut Context, tensor: impl IntoRef<Value>, indices: I) -> MlirResult<Ref<Value>>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let indices = indices.into_iter().map(|index| index.into_ref()).collect();
    Ok(<ExtractOp as Op>::create(context, (tensor.into_ref(), indices), ())?.result)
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

pub fn insert<I>(
    context: &mut Context,
    scalar: impl IntoRef<Value>,
    tensor: impl IntoRef<Value>,
    indices: I,
) -> MlirResult<InsertOp>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let indices = indices.into_iter().map(|index| index.into_ref()).collect();
    <InsertOp as Op>::create(context, (scalar.into_ref(), tensor.into_ref(), indices), ())
}

// ====================================================================================== //
//               EmptyOp
// ====================================================================================== //

pub struct EmptyOp {
    pub operation: Ref<Operation>,
    pub dynamic_sizes: Vec<Ref<Value>>,
    pub result: Ref<Value>,
}

impl EmptyOp {
    pub const NAME: &'static str = "tensor.empty";

    pub fn result(&self) -> Ref<Value> {
        self.result.clone()
    }
}

impl Op for EmptyOp {
    type Args = (Vec<Ref<Value>>, Ref<Type>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                TensorDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (dynamic_sizes, result) = {
            let operation = operation.read();
            if operation.results.len() != 1 {
                return Err(TensorDialectError::ResultCount(Self::NAME, operation.results.len()).to_mlir_err());
            }
            (operation.operands.clone(), operation.results[0].clone())
        };

        check_empty_sizes(&dynamic_sizes, &result.read().ty.clone())?;

        Ok(Self { operation, dynamic_sizes, result })
    }

    fn create_impl(
        context: &mut Context,
        (dynamic_sizes, tensor_ty): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_empty_sizes(&dynamic_sizes, &tensor_ty)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands(dynamic_sizes.clone())
            .result_type(tensor_ty)
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, dynamic_sizes, result })
    }
}

pub fn empty(
    context: &mut Context,
    shape: impl Into<Shape>,
    element_ty: impl IntoRef<Type>,
) -> MlirResult<Ref<Value>> {
    let tensor_ty = context.type_tensor(element_ty, shape);
    let (_, dims) = tensor_element_and_shape(&tensor_ty)?;
    if dims.iter().any(|dim| dim.is_dynamic()) {
        return Err(TensorDialectError::ExpectedStaticShape(type_name(&tensor_ty)).to_mlir_err());
    }

    Ok(<EmptyOp as Op>::create(context, (Vec::new(), tensor_ty), ())?.result)
}

pub fn empty_dynamic<I>(
    context: &mut Context,
    tensor_ty: impl IntoRef<Type>,
    dynamic_sizes: I,
) -> MlirResult<Ref<Value>>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let dynamic_sizes = dynamic_sizes.into_iter().map(|size| size.into_ref()).collect();
    Ok(<EmptyOp as Op>::create(context, (dynamic_sizes, tensor_ty.into_ref()), ())?.result)
}

// ====================================================================================== //
//               FromElementsOp
// ====================================================================================== //

pub struct FromElementsOp {
    pub operation: Ref<Operation>,
    pub elements: Vec<Ref<Value>>,
    pub result: Ref<Value>,
}

impl FromElementsOp {
    pub const NAME: &'static str = "tensor.from_elements";
}

impl Op for FromElementsOp {
    type Args = (Vec<Ref<Value>>, Ref<Type>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                TensorDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (elements, result) = {
            let operation = operation.read();
            if operation.results.len() != 1 {
                return Err(TensorDialectError::ResultCount(Self::NAME, operation.results.len()).to_mlir_err());
            }
            (operation.operands.clone(), operation.results[0].clone())
        };

        check_elements(&elements, &result.read().ty.clone())?;

        Ok(Self { operation, elements, result })
    }

    fn create_impl(
        context: &mut Context,
        (elements, tensor_ty): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_elements(&elements, &tensor_ty)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands(elements.clone())
            .result_type(tensor_ty)
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, elements, result })
    }
}

pub fn from_elements<I>(
    context: &mut Context,
    elements: I,
    shape: impl Into<Shape>,
    element_ty: impl IntoRef<Type>,
) -> MlirResult<FromElementsOp>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let tensor_ty = context.type_tensor(element_ty, shape);
    from_elements_typed(context, elements, tensor_ty)
}

pub fn from_elements_typed<I>(
    context: &mut Context,
    elements: I,
    tensor_ty: impl IntoRef<Type>,
) -> MlirResult<FromElementsOp>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let elements = elements.into_iter().map(|element| element.into_ref()).collect();
    <FromElementsOp as Op>::create(context, (elements, tensor_ty.into_ref()), ())
}

// ====================================================================================== //
//               SplatOp
// ====================================================================================== //

pub struct SplatOp {
    pub operation: Ref<Operation>,
    pub scalar: Ref<Value>,
    pub result: Ref<Value>,
}

impl SplatOp {
    pub const NAME: &'static str = "tensor.splat";
}

impl Op for SplatOp {
    type Args = (Ref<Value>, Ref<Type>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                TensorDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (scalar, result) = {
            let operation = operation.read();
            if operation.operands.len() != 1 {
                return Err(TensorDialectError::OperandCount(Self::NAME, 1, operation.operands.len()).to_mlir_err());
            }
            if operation.results.len() != 1 {
                return Err(TensorDialectError::ResultCount(Self::NAME, operation.results.len()).to_mlir_err());
            }
            (operation.operands[0].clone(), operation.results[0].clone())
        };

        check_splat(&scalar, &result.read().ty.clone())?;

        Ok(Self { operation, scalar, result })
    }

    fn create_impl(
        context: &mut Context,
        (scalar, tensor_ty): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_splat(&scalar, &tensor_ty)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operand(scalar.clone())
            .result_type(tensor_ty)
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, scalar, result })
    }
}

pub fn splat(context: &mut Context, scalar: impl IntoRef<Value>, tensor_ty: impl IntoRef<Type>) -> MlirResult<SplatOp> {
    <SplatOp as Op>::create(context, (scalar.into_ref(), tensor_ty.into_ref()), ())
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

    #[error("{0} expects {1} operand(s), got {2}")]
    OperandCount(&'static str, usize, usize),

    #[error("expected {expected} dynamic dimensions, got {actual} dynamic sizes")]
    DynamicSizeCountMismatch { expected: usize, actual: usize },

    #[error("expected {expected} elements, got {actual}")]
    ElementCountMismatch { expected: usize, actual: usize },

    #[error("expected a static tensor shape, got {0}")]
    ExpectedStaticShape(String),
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
        super::empty_dynamic(context, tensor_ty, Vec::<Ref<Value>>::new()).expect("tensor.empty")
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

        let extracted = super::extract(&mut context, &tensor, [&i, &j]).expect("extract");
        assert_eq!(extracted.read().ty.read().display(), "i32");

        let extract_operation = match &extracted.read().owner {
            crate::ir::ValueOwner::OperationResult(operation) => operation.clone(),
            crate::ir::ValueOwner::BlockArgument(_) => panic!("expected operation result"),
        };
        let extract_view = ExtractOp::from_operation(extract_operation).expect("extract view");
        assert!(extract_view.tensor == tensor);
        assert_eq!(extract_view.indices.len(), 2);
        assert!(extract_view.result == extracted);

        let scalar = arith::constant(&mut context, i32_ty, 42i64).expect("scalar");
        let insert_op = super::insert(&mut context, &scalar, &tensor, [&i, &j]).expect("insert");
        assert_eq!(insert_op.operation.read().name, "tensor.insert");
        assert_eq!(insert_op.operation.read().operands.len(), 4);
        assert!(insert_op.scalar == scalar);
        assert!(insert_op.tensor == tensor);
        assert_eq!(insert_op.result.read().ty.read().display(), "tensor<2x3xi32>");
        assert!(insert_op.result != tensor);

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

    #[test]
    fn builds_tensor_producers() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(TensorDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        let index_ty = context.type_index();
        let tensor_ty = context.type_tensor(i32_ty.clone(), (2, 2));

        let empty_value = super::empty(&mut context, [2, 2], i32_ty.clone()).expect("empty");
        assert_eq!(empty_value.read().ty.read().display(), "tensor<2x2xi32>");

        let empty_operation = match &empty_value.read().owner {
            crate::ir::ValueOwner::OperationResult(operation) => operation.clone(),
            crate::ir::ValueOwner::BlockArgument(_) => panic!("expected operation result"),
        };
        let empty_view = EmptyOp::from_operation(empty_operation).expect("empty view");
        assert_eq!(empty_view.operation.read().name, "tensor.empty");
        assert!(empty_view.dynamic_sizes.is_empty());
        assert!(empty_view.result == empty_value);

        let dynamic_ty = context.type_tensor(i32_ty.clone(), ((), 4));
        let n = arith::constant(&mut context, index_ty, 2i64).expect("dynamic size");
        let dynamic_empty = super::empty_dynamic(&mut context, dynamic_ty, [n]).expect("dynamic empty");
        assert_eq!(dynamic_empty.read().ty.read().display(), "tensor<?x4xi32>");

        let elements: Vec<Ref<Value>> =
            (0..4).map(|i| arith::constant(&mut context, i32_ty.clone(), i as i64).expect("element")).collect();
        let from_elements =
            super::from_elements(&mut context, elements.clone(), [2, 2], i32_ty.clone()).expect("from_elements");
        assert_eq!(from_elements.operation.read().name, "tensor.from_elements");
        assert_eq!(from_elements.elements.len(), 4);
        assert_eq!(from_elements.result.read().ty.read().display(), "tensor<2x2xi32>");

        let typed = super::from_elements_typed(&mut context, elements, tensor_ty.clone()).expect("typed from_elements");
        assert_eq!(typed.result.read().ty.read().display(), "tensor<2x2xi32>");

        let scalar = arith::constant(&mut context, i32_ty, 7i64).expect("scalar");
        let splat = super::splat(&mut context, scalar.clone(), tensor_ty.clone()).expect("splat");
        assert_eq!(splat.operation.read().name, "tensor.splat");
        assert!(splat.scalar == scalar);
        assert_eq!(splat.result.read().ty.read().display(), "tensor<2x2xi32>");

        let from_view = FromElementsOp::from_operation(from_elements.operation.clone()).expect("from_elements view");
        assert!(from_view.result == from_elements.result);

        let splat_view = SplatOp::from_operation(splat.operation.clone()).expect("splat view");
        assert!(splat_view.scalar == scalar);
    }

    #[test]
    fn rejects_invalid_tensor_producers() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        let index_ty = context.type_index();
        let tensor_ty = context.type_tensor(i32_ty.clone(), (2, 2));
        let dynamic_ty = context.type_tensor(i32_ty.clone(), ((), 2));

        let err = match super::empty_dynamic(&mut context, dynamic_ty.clone(), Vec::<Ref<Value>>::new()) {
            Ok(_) => panic!("expected dynamic size mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("tensor", _)));

        let size = arith::constant(&mut context, index_ty, 1i64).expect("size");
        let err = match super::empty_dynamic(&mut context, tensor_ty.clone(), [size]) {
            Ok(_) => panic!("expected too many dynamic sizes"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("tensor", _)));

        let err = match super::empty(&mut context, ((), 2), i32_ty.clone()) {
            Ok(_) => panic!("expected static shape error"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("tensor", _)));

        let elements: Vec<Ref<Value>> =
            (0..3).map(|i| arith::constant(&mut context, i32_ty.clone(), i as i64).expect("element")).collect();
        let err = match super::from_elements(&mut context, elements, [2, 2], i32_ty.clone()) {
            Ok(_) => panic!("expected element count mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("tensor", _)));

        let err = match super::from_elements(&mut context, Vec::<Ref<Value>>::new(), ((), 2), i32_ty.clone()) {
            Ok(_) => panic!("expected static shape error"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("tensor", _)));

        let scalar = arith::constant(&mut context, i32_ty, 1i64).expect("scalar");
        let non_tensor_ty = context.type_i32();
        let err = match super::splat(&mut context, scalar, non_tensor_ty) {
            Ok(_) => panic!("expected non-tensor result"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("tensor", _)));
    }
}
