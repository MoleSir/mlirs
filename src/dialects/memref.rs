use crate::{
    MlirError, MlirResult, Ref,
    ir::{
        Context, Dialect, DialectDefine, Dim, IndexType, MemRefType, Op, Operation, OperationBuilderOptions, Shape, Type,
        Value,
    },
};

// ====================================================================================== //
//               MemRefDialect
// ====================================================================================== //

pub struct MemRefDialect;

impl DialectDefine for MemRefDialect {
    fn namespace(&self) -> &'static str {
        "memref"
    }

    fn initialize_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}
}

// ====================================================================================== //
//               Helpers
// ====================================================================================== //

fn type_name(ty: &Ref<Type>) -> String {
    ty.read().display()
}

fn memref_element_and_shape(ty: &Ref<Type>) -> MlirResult<(Ref<Type>, Vec<Dim>)> {
    let ty = ty.read();
    let memref = ty
        .data_ref::<MemRefType>()
        .ok_or_else(|| MemRefDialectError::ExpectedMemRefType(ty.display()).to_mlir_err())?;
    Ok((memref.element.clone(), memref.shape.0.clone()))
}

fn memref_element_and_rank(ty: &Ref<Type>) -> MlirResult<(Ref<Type>, usize)> {
    let (element, shape) = memref_element_and_shape(ty)?;
    Ok((element, shape.len()))
}

fn check_index(value: &Ref<Value>) -> MlirResult<()> {
    let ty = value.read().ty.clone();
    let ty = ty.read();
    if ty.data_ref::<IndexType>().is_none() {
        return Err(MemRefDialectError::ExpectedIndexType(ty.display()).to_mlir_err());
    }
    Ok(())
}

fn check_index_result(result: &Ref<Value>) -> MlirResult<()> {
    check_index(result)
}

fn check_memref_indices(memref: &Ref<Value>, indices: &[Ref<Value>]) -> MlirResult<(Ref<Type>, Ref<Type>)> {
    let memref_ty = memref.read().ty.clone();
    let (element_ty, rank) = memref_element_and_rank(&memref_ty)?;

    if indices.len() != rank {
        return Err(MemRefDialectError::IndexCountMismatch { expected: rank, actual: indices.len() }.to_mlir_err());
    }

    for index in indices {
        check_index(index)?;
    }

    Ok((memref_ty, element_ty))
}

fn check_alloc_sizes(dynamic_sizes: &[Ref<Value>], memref_ty: &Ref<Type>) -> MlirResult<()> {
    let (_, shape) = memref_element_and_shape(memref_ty)?;
    let dynamic_count = shape.iter().filter(|dim| dim.is_dynamic()).count();

    if dynamic_sizes.len() != dynamic_count {
        return Err(MemRefDialectError::DynamicSizeCountMismatch {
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

fn check_element(value: &Ref<Value>, element_ty: &Ref<Type>) -> MlirResult<()> {
    let ty = value.read().ty.clone();
    if ty != *element_ty {
        return Err(MemRefDialectError::ElementTypeMismatch {
            expected: type_name(element_ty),
            actual: type_name(&ty),
        }
        .to_mlir_err());
    }
    Ok(())
}

fn check_cast(source_ty: &Ref<Type>, result_ty: &Ref<Type>) -> MlirResult<()> {
    let (source_element, source_rank) = memref_element_and_rank(source_ty)?;
    let (result_element, result_rank) = memref_element_and_rank(result_ty)?;

    if source_element != result_element {
        return Err(MemRefDialectError::ElementTypeMismatch {
            expected: type_name(&source_element),
            actual: type_name(&result_element),
        }
        .to_mlir_err());
    }

    if source_rank != result_rank {
        return Err(
            MemRefDialectError::RankMismatch { expected: source_rank, actual: result_rank }.to_mlir_err()
        );
    }

    Ok(())
}

fn check_copy(source_ty: &Ref<Type>, target_ty: &Ref<Type>) -> MlirResult<()> {
    let (source_element, source_rank) = memref_element_and_rank(source_ty)?;
    let (target_element, target_rank) = memref_element_and_rank(target_ty)?;

    if source_element != target_element {
        return Err(MemRefDialectError::ElementTypeMismatch {
            expected: type_name(&source_element),
            actual: type_name(&target_element),
        }
        .to_mlir_err());
    }

    if source_rank != target_rank {
        return Err(
            MemRefDialectError::RankMismatch { expected: source_rank, actual: target_rank }.to_mlir_err()
        );
    }

    Ok(())
}

// ====================================================================================== //
//               AllocOp
// ====================================================================================== //

pub struct AllocOp {
    pub operation: Ref<Operation>,
    pub dynamic_sizes: Vec<Ref<Value>>,
    pub result: Ref<Value>,
}

impl AllocOp {
    pub const NAME: &'static str = "memref.alloc";
}

impl Op for AllocOp {
    type Args = (Vec<Ref<Value>>, Ref<Type>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                MemRefDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (dynamic_sizes, result) = {
            let operation = operation.read();
            if operation.results.len() != 1 {
                return Err(
                    MemRefDialectError::ResultCount(Self::NAME, 1, operation.results.len()).to_mlir_err()
                );
            }
            (operation.operands.clone(), operation.results[0].clone())
        };

        check_alloc_sizes(&dynamic_sizes, &result.read().ty.clone())?;

        Ok(Self { operation, dynamic_sizes, result })
    }

    fn create_impl(
        context: &mut Context,
        (dynamic_sizes, memref_ty): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_alloc_sizes(&dynamic_sizes, &memref_ty)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands(dynamic_sizes.clone())
            .result_type(memref_ty)
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, dynamic_sizes, result })
    }
}

pub fn alloc(
    context: &mut Context,
    shape: impl Into<Shape>,
    element_ty: Ref<Type>,
) -> MlirResult<Ref<Value>> {
    let memref_ty = context.type_memref(element_ty, shape);
    let (_, dims) = memref_element_and_shape(&memref_ty)?;
    if dims.iter().any(|dim| dim.is_dynamic()) {
        return Err(MemRefDialectError::ExpectedStaticShape(type_name(&memref_ty)).to_mlir_err());
    }
    alloc_dynamic(context, memref_ty, Vec::new())
}

pub fn alloc_dynamic(
    context: &mut Context,
    memref_ty: Ref<Type>,
    dynamic_sizes: impl IntoIterator<Item = Ref<Value>>,
) -> MlirResult<Ref<Value>> {
    Ok(<AllocOp as Op>::create(context, (dynamic_sizes.into_iter().collect(), memref_ty), ())?.result)
}

// ====================================================================================== //
//               AllocaOp
// ====================================================================================== //

pub struct AllocaOp {
    pub operation: Ref<Operation>,
    pub dynamic_sizes: Vec<Ref<Value>>,
    pub result: Ref<Value>,
}

impl AllocaOp {
    pub const NAME: &'static str = "memref.alloca";
}

impl Op for AllocaOp {
    type Args = (Vec<Ref<Value>>, Ref<Type>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                MemRefDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (dynamic_sizes, result) = {
            let operation = operation.read();
            if operation.results.len() != 1 {
                return Err(
                    MemRefDialectError::ResultCount(Self::NAME, 1, operation.results.len()).to_mlir_err()
                );
            }
            (operation.operands.clone(), operation.results[0].clone())
        };

        check_alloc_sizes(&dynamic_sizes, &result.read().ty.clone())?;

        Ok(Self { operation, dynamic_sizes, result })
    }

    fn create_impl(
        context: &mut Context,
        (dynamic_sizes, memref_ty): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_alloc_sizes(&dynamic_sizes, &memref_ty)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands(dynamic_sizes.clone())
            .result_type(memref_ty)
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, dynamic_sizes, result })
    }
}

pub fn alloca(
    context: &mut Context,
    shape: impl Into<Shape>,
    element_ty: Ref<Type>,
) -> MlirResult<Ref<Value>> {
    let memref_ty = context.type_memref(element_ty, shape);
    let (_, dims) = memref_element_and_shape(&memref_ty)?;
    if dims.iter().any(|dim| dim.is_dynamic()) {
        return Err(MemRefDialectError::ExpectedStaticShape(type_name(&memref_ty)).to_mlir_err());
    }
    alloca_dynamic(context, memref_ty, Vec::new())
}

pub fn alloca_dynamic(
    context: &mut Context,
    memref_ty: Ref<Type>,
    dynamic_sizes: impl IntoIterator<Item = Ref<Value>>,
) -> MlirResult<Ref<Value>> {
    Ok(<AllocaOp as Op>::create(context, (dynamic_sizes.into_iter().collect(), memref_ty), ())?.result)
}

// ====================================================================================== //
//               LoadOp
// ====================================================================================== //

pub struct LoadOp {
    pub operation: Ref<Operation>,
    pub memref: Ref<Value>,
    pub indices: Vec<Ref<Value>>,
    pub result: Ref<Value>,
}

impl LoadOp {
    pub const NAME: &'static str = "memref.load";
}

impl Op for LoadOp {
    type Args = (Ref<Value>, Vec<Ref<Value>>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                MemRefDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (memref, indices, result) = {
            let operation = operation.read();
            if operation.operands.is_empty() {
                return Err(
                    MemRefDialectError::OperandCount(Self::NAME, 1, operation.operands.len()).to_mlir_err()
                );
            }
            if operation.results.len() != 1 {
                return Err(
                    MemRefDialectError::ResultCount(Self::NAME, 1, operation.results.len()).to_mlir_err()
                );
            }
            (operation.operands[0].clone(), operation.operands[1..].to_vec(), operation.results[0].clone())
        };

        let (_, element_ty) = check_memref_indices(&memref, &indices)?;
        if result.read().ty != element_ty {
            return Err(MemRefDialectError::ResultTypeMismatch {
                expected: type_name(&element_ty),
                actual: type_name(&result.read().ty),
            }
            .to_mlir_err());
        }

        Ok(Self { operation, memref, indices, result })
    }

    fn create_impl(
        context: &mut Context,
        (memref, indices): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let (_, element_ty) = check_memref_indices(&memref, &indices)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operand(memref.clone())
            .operands(indices.clone())
            .result_type(element_ty)
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, memref, indices, result })
    }
}

pub fn load(
    context: &mut Context,
    memref: Ref<Value>,
    indices: impl IntoIterator<Item = Ref<Value>>,
) -> MlirResult<Ref<Value>> {
    Ok(<LoadOp as Op>::create(context, (memref, indices.into_iter().collect()), ())?.result)
}

// ====================================================================================== //
//               StoreOp
// ====================================================================================== //

pub struct StoreOp {
    pub operation: Ref<Operation>,
    pub value: Ref<Value>,
    pub memref: Ref<Value>,
    pub indices: Vec<Ref<Value>>,
}

impl StoreOp {
    pub const NAME: &'static str = "memref.store";
}

impl Op for StoreOp {
    type Args = (Ref<Value>, Ref<Value>, Vec<Ref<Value>>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                MemRefDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (value, memref, indices) = {
            let operation = operation.read();
            if operation.operands.len() < 2 {
                return Err(
                    MemRefDialectError::OperandCount(Self::NAME, 2, operation.operands.len()).to_mlir_err()
                );
            }
            if !operation.results.is_empty() {
                return Err(
                    MemRefDialectError::ResultCount(Self::NAME, 0, operation.results.len()).to_mlir_err()
                );
            }
            (operation.operands[0].clone(), operation.operands[1].clone(), operation.operands[2..].to_vec())
        };

        let (_, element_ty) = check_memref_indices(&memref, &indices)?;
        check_element(&value, &element_ty)?;

        Ok(Self { operation, value, memref, indices })
    }

    fn create_impl(
        context: &mut Context,
        (value, memref, indices): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let (_, element_ty) = check_memref_indices(&memref, &indices)?;
        check_element(&value, &element_ty)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([value.clone(), memref.clone()])
            .operands(indices.clone())
            .build();

        Ok(Self { operation, value, memref, indices })
    }
}

pub fn store(
    context: &mut Context,
    value: Ref<Value>,
    memref: Ref<Value>,
    indices: impl IntoIterator<Item = Ref<Value>>,
) -> MlirResult<StoreOp> {
    <StoreOp as Op>::create(context, (value, memref, indices.into_iter().collect()), ())
}

// ====================================================================================== //
//               DimOp
// ====================================================================================== //

pub struct DimOp {
    pub operation: Ref<Operation>,
    pub memref: Ref<Value>,
    pub index: Ref<Value>,
    pub result: Ref<Value>,
}

impl DimOp {
    pub const NAME: &'static str = "memref.dim";
}

impl Op for DimOp {
    type Args = (Ref<Value>, Ref<Value>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                MemRefDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (memref, index, result) = {
            let operation = operation.read();
            if operation.operands.len() != 2 {
                return Err(
                    MemRefDialectError::OperandCount(Self::NAME, 2, operation.operands.len()).to_mlir_err()
                );
            }
            if operation.results.len() != 1 {
                return Err(
                    MemRefDialectError::ResultCount(Self::NAME, 1, operation.results.len()).to_mlir_err()
                );
            }
            (operation.operands[0].clone(), operation.operands[1].clone(), operation.results[0].clone())
        };

        memref_element_and_rank(&memref.read().ty.clone())?;
        check_index(&index)?;
        check_index_result(&result)?;

        Ok(Self { operation, memref, index, result })
    }

    fn create_impl(
        context: &mut Context,
        (memref, index): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        memref_element_and_rank(&memref.read().ty.clone())?;
        check_index(&index)?;

        let index_ty = context.type_index();
        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([memref.clone(), index.clone()])
            .result_type(index_ty)
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, memref, index, result })
    }
}

pub fn dim(context: &mut Context, memref: Ref<Value>, index: Ref<Value>) -> MlirResult<Ref<Value>> {
    Ok(<DimOp as Op>::create(context, (memref, index), ())?.result)
}

// ====================================================================================== //
//               CastOp
// ====================================================================================== //

pub struct CastOp {
    pub operation: Ref<Operation>,
    pub source: Ref<Value>,
    pub result: Ref<Value>,
}

impl CastOp {
    pub const NAME: &'static str = "memref.cast";
}

impl Op for CastOp {
    type Args = (Ref<Value>, Ref<Type>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                MemRefDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (source, result) = {
            let operation = operation.read();
            if operation.operands.len() != 1 {
                return Err(
                    MemRefDialectError::OperandCount(Self::NAME, 1, operation.operands.len()).to_mlir_err()
                );
            }
            if operation.results.len() != 1 {
                return Err(
                    MemRefDialectError::ResultCount(Self::NAME, 1, operation.results.len()).to_mlir_err()
                );
            }
            (operation.operands[0].clone(), operation.results[0].clone())
        };

        check_cast(&source.read().ty.clone(), &result.read().ty.clone())?;

        Ok(Self { operation, source, result })
    }

    fn create_impl(
        context: &mut Context,
        (source, result_ty): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_cast(&source.read().ty.clone(), &result_ty)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operand(source.clone())
            .result_type(result_ty)
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, source, result })
    }
}

pub fn cast(context: &mut Context, source: Ref<Value>, result_ty: Ref<Type>) -> MlirResult<Ref<Value>> {
    Ok(<CastOp as Op>::create(context, (source, result_ty), ())?.result)
}

// ====================================================================================== //
//               CopyOp
// ====================================================================================== //

pub struct CopyOp {
    pub operation: Ref<Operation>,
    pub source: Ref<Value>,
    pub target: Ref<Value>,
}

impl CopyOp {
    pub const NAME: &'static str = "memref.copy";
}

impl Op for CopyOp {
    type Args = (Ref<Value>, Ref<Value>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                MemRefDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let (source, target) = {
            let operation = operation.read();
            if operation.operands.len() != 2 {
                return Err(
                    MemRefDialectError::OperandCount(Self::NAME, 2, operation.operands.len()).to_mlir_err()
                );
            }
            if !operation.results.is_empty() {
                return Err(
                    MemRefDialectError::ResultCount(Self::NAME, 0, operation.results.len()).to_mlir_err()
                );
            }
            (operation.operands[0].clone(), operation.operands[1].clone())
        };

        check_copy(&source.read().ty.clone(), &target.read().ty.clone())?;

        Ok(Self { operation, source, target })
    }

    fn create_impl(
        context: &mut Context,
        (source, target): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_copy(&source.read().ty.clone(), &target.read().ty.clone())?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([source.clone(), target.clone()])
            .build();

        Ok(Self { operation, source, target })
    }
}

pub fn copy(context: &mut Context, source: Ref<Value>, target: Ref<Value>) -> MlirResult<CopyOp> {
    <CopyOp as Op>::create(context, (source, target), ())
}

// ====================================================================================== //
//               DeallocOp
// ====================================================================================== //

pub struct DeallocOp {
    pub operation: Ref<Operation>,
    pub memref: Ref<Value>,
}

impl DeallocOp {
    pub const NAME: &'static str = "memref.dealloc";
}

impl Op for DeallocOp {
    type Args = Ref<Value>;

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                MemRefDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let memref = {
            let operation = operation.read();
            if operation.operands.len() != 1 {
                return Err(
                    MemRefDialectError::OperandCount(Self::NAME, 1, operation.operands.len()).to_mlir_err()
                );
            }
            if !operation.results.is_empty() {
                return Err(
                    MemRefDialectError::ResultCount(Self::NAME, 0, operation.results.len()).to_mlir_err()
                );
            }
            operation.operands[0].clone()
        };

        memref_element_and_rank(&memref.read().ty.clone())?;

        Ok(Self { operation, memref })
    }

    fn create_impl(
        context: &mut Context,
        memref: Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        memref_element_and_rank(&memref.read().ty.clone())?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operand(memref.clone())
            .build();

        Ok(Self { operation, memref })
    }
}

pub fn dealloc(context: &mut Context, memref: Ref<Value>) -> MlirResult<DeallocOp> {
    <DeallocOp as Op>::create(context, memref, ())
}

// ====================================================================================== //
//               Error
// ====================================================================================== //

#[derive(Debug, thiserror::Error)]
pub enum MemRefDialectError {
    #[error("expected operation `{expected}`, but got `{actual}`")]
    UnexpectedOperation { expected: String, actual: String },

    #[error("expected memref type, but got {0}")]
    ExpectedMemRefType(String),

    #[error("expected index type, but got {0}")]
    ExpectedIndexType(String),

    #[error("expected {expected} indices, got {actual}")]
    IndexCountMismatch { expected: usize, actual: usize },

    #[error("expected {expected} dynamic dimensions, got {actual} dynamic sizes")]
    DynamicSizeCountMismatch { expected: usize, actual: usize },

    #[error("expected element type {expected}, got {actual}")]
    ElementTypeMismatch { expected: String, actual: String },

    #[error("expected result type {expected}, got {actual}")]
    ResultTypeMismatch { expected: String, actual: String },

    #[error("expected rank {expected}, got {actual}")]
    RankMismatch { expected: usize, actual: usize },

    #[error("expected a static memref shape, got {0}")]
    ExpectedStaticShape(String),

    #[error("{0} expects {1} result(s), got {2}")]
    ResultCount(&'static str, usize, usize),

    #[error("{0} expects {1} operand(s), got {2}")]
    OperandCount(&'static str, usize, usize),
}

impl MemRefDialectError {
    fn to_mlir_err(self) -> MlirError {
        MlirError::Dialect("memref", self.to_string())
    }
}

impl Into<MlirError> for MemRefDialectError {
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
    use crate::ir::{Module, Operation, ValueOwner};

    fn operation_of(value: &Ref<Value>) -> Ref<Operation> {
        match &value.read().owner {
            ValueOwner::OperationResult(operation) => operation.clone(),
            ValueOwner::BlockArgument(_) => panic!("expected operation result"),
        }
    }

    #[test]
    fn builds_common_memref_ops() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(MemRefDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        let index_ty = context.type_index();
        let dynamic_ty = context.type_memref(i32_ty.clone(), ((), 3));

        let memref = super::alloc(&mut context, [2, 3], i32_ty.clone()).expect("alloc");
        assert_eq!(memref.read().ty.read().display(), "memref<2x3xi32>");

        let alloc_view = AllocOp::from_operation(operation_of(&memref)).expect("alloc view");
        assert!(alloc_view.dynamic_sizes.is_empty());
        assert!(alloc_view.result == memref);

        let n = arith::constant(&mut context, index_ty.clone(), 4i64).expect("dynamic size");
        let dynamic_memref =
            super::alloc_dynamic(&mut context, dynamic_ty.clone(), [n]).expect("alloc_dynamic");
        assert_eq!(dynamic_memref.read().ty.read().display(), "memref<?x3xi32>");

        let dynamic_view = AllocOp::from_operation(operation_of(&dynamic_memref)).expect("dynamic alloc view");
        assert_eq!(dynamic_view.dynamic_sizes.len(), 1);

        let alloca = super::alloca(&mut context, [2, 3], i32_ty.clone()).expect("alloca");
        assert_eq!(alloca.read().ty.read().display(), "memref<2x3xi32>");

        let alloca_view = AllocaOp::from_operation(operation_of(&alloca)).expect("alloca view");
        assert!(alloca_view.result == alloca);

        let i = arith::constant(&mut context, index_ty.clone(), 0i64).expect("i");
        let j = arith::constant(&mut context, index_ty.clone(), 1i64).expect("j");

        let loaded = super::load(&mut context, memref.clone(), [i.clone(), j.clone()]).expect("load");
        assert_eq!(loaded.read().ty.read().display(), "i32");

        let load_view = LoadOp::from_operation(operation_of(&loaded)).expect("load view");
        assert!(load_view.result == loaded);

        let value = arith::constant(&mut context, i32_ty.clone(), 7i64).expect("value");
        let store = super::store(&mut context, value.clone(), memref.clone(), [i.clone(), j.clone()])
            .expect("store");
        assert_eq!(store.operation.read().name, "memref.store");
        assert!(store.operation.read().results.is_empty());
        assert!(store.value == value);

        let dim_index = arith::constant(&mut context, index_ty, 0i64).expect("dim index");
        let dim_value = super::dim(&mut context, memref.clone(), dim_index).expect("dim");
        assert_eq!(dim_value.read().ty.read().display(), "index");

        let dim_view = DimOp::from_operation(operation_of(&dim_value)).expect("dim view");
        assert!(dim_view.result == dim_value);

        let cast_value = super::cast(&mut context, memref.clone(), dynamic_ty).expect("cast");
        assert_eq!(cast_value.read().ty.read().display(), "memref<?x3xi32>");

        let cast_view = CastOp::from_operation(operation_of(&cast_value)).expect("cast view");
        assert!(cast_view.result == cast_value);

        let other = super::alloc(&mut context, [2, 3], i32_ty.clone()).expect("other");
        let copy = super::copy(&mut context, memref.clone(), other).expect("copy");
        assert!(copy.operation.read().results.is_empty());

        let dealloc = super::dealloc(&mut context, memref.clone()).expect("dealloc");
        assert_eq!(dealloc.operation.read().name, "memref.dealloc");

        let store_view = StoreOp::from_operation(store.operation.clone()).expect("store view");
        assert!(store_view.value == value);

        let dealloc_view = DeallocOp::from_operation(dealloc.operation.clone()).expect("dealloc view");
        assert!(dealloc_view.memref == memref);
    }

    #[test]
    fn rejects_invalid_memref_ops() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(MemRefDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        let index_ty = context.type_index();
        let dynamic_ty = context.type_memref(i32_ty.clone(), ((), 3));
        let memref = super::alloc(&mut context, [2, 3], i32_ty.clone()).expect("alloc");

        let err = match super::alloc_dynamic(&mut context, dynamic_ty.clone(), Vec::<Ref<Value>>::new()) {
            Ok(_) => panic!("expected dynamic size mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("memref", _)));

        let err = match super::alloc(&mut context, ((), 3), i32_ty.clone()) {
            Ok(_) => panic!("expected static shape error"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("memref", _)));

        let i = arith::constant(&mut context, index_ty.clone(), 0i64).expect("i");
        let err = match super::load(&mut context, memref.clone(), [i.clone()]) {
            Ok(_) => panic!("expected rank mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("memref", _)));

        let value = arith::constant(&mut context, i32_ty.clone(), 1i64).expect("value");
        let err = match super::store(&mut context, value.clone(), memref.clone(), [i.clone()]) {
            Ok(_) => panic!("expected rank mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("memref", _)));

        let wrong_value = arith::constant(&mut context, index_ty.clone(), 1i64).expect("wrong value");
        let j = arith::constant(&mut context, index_ty.clone(), 1i64).expect("j");
        let err = match super::store(&mut context, wrong_value, memref.clone(), [i.clone(), j.clone()]) {
            Ok(_) => panic!("expected element type mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("memref", _)));

        let err = match super::cast(&mut context, memref.clone(), i32_ty.clone()) {
            Ok(_) => panic!("expected non-memref cast result"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("memref", _)));

        let other_ty = context.type_memref(index_ty, [2, 3]);
        let other = super::alloc_dynamic(&mut context, other_ty, Vec::<Ref<Value>>::new()).expect("other");
        let err = match super::copy(&mut context, memref, other) {
            Ok(_) => panic!("expected element type mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("memref", _)));
    }
}
