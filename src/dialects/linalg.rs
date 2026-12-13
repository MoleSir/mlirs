use std::any::Any;

use crate::{
    IntoRef, MlirError, MlirResult, Ref,
    dialects::arith,
    insertion_point,
    ir::{
        AffineExpr, AffineMap, AttrData, Attribute, Block, Context, Dialect, DialectDefine, Dim, F32Type, IntegerType,
        MemRefType, Op, Operation, OperationBuilderOptions, RegionKind, Shape, TensorType, Type, Value,
    },
};

// ====================================================================================== //
//               LinalgDialect
// ====================================================================================== //

pub struct LinalgDialect;

impl DialectDefine for LinalgDialect {
    fn namespace(&self) -> &'static str {
        "linalg"
    }

    fn initialize_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}
}

// ====================================================================================== //
//               Matmul
// ====================================================================================== //

pub struct MatmulOp {
    pub inner: GenericOp,
}

impl MatmulOp {
    pub fn results(&self) -> Vec<Ref<Value>> {
        self.inner.operation.read().results.clone()
    }

    pub fn result(&self, index: usize) -> Option<Ref<Value>> {
        self.inner.operation.read().results.get(index).cloned()
    }
}

impl Op for MatmulOp {
    type Args = (Ref<Value>, Ref<Value>, Ref<Value>);

    fn create_impl(context: &mut Context, (a, b, c): Self::Args, options: OperationBuilderOptions) -> MlirResult<Self> {
        let a_ty = a.read().ty.clone();
        let b_ty = b.read().ty.clone();
        let c_ty = c.read().ty.clone();

        let (a_shape, a_element) = tensor_shape_and_element(&a_ty)?;
        let (b_shape, b_element) = tensor_shape_and_element(&b_ty)?;
        let (c_shape, c_element) = tensor_shape_and_element(&c_ty)?;

        if a_shape.0.len() != 2 {
            return Err(LinalgDialectError::MatmulRank { operand: "A", actual: a_shape.0.len() }.to_mlir_err());
        }
        if b_shape.0.len() != 2 {
            return Err(LinalgDialectError::MatmulRank { operand: "B", actual: b_shape.0.len() }.to_mlir_err());
        }
        if c_shape.0.len() != 2 {
            return Err(LinalgDialectError::MatmulRank { operand: "C", actual: c_shape.0.len() }.to_mlir_err());
        }

        if a_element != b_element {
            return Err(LinalgDialectError::MatmulElementTypeMismatch {
                expected: type_name(&a_element),
                actual: type_name(&b_element),
            }
            .to_mlir_err());
        }
        if a_element != c_element {
            return Err(LinalgDialectError::MatmulElementTypeMismatch {
                expected: type_name(&a_element),
                actual: type_name(&c_element),
            }
            .to_mlir_err());
        }

        if !dim_compatible(&a_shape.0[1], &b_shape.0[0]) {
            return Err(LinalgDialectError::MatmulShapeMismatch {
                message: format!("A K dimension {} does not match B K dimension {}", a_shape.0[1], b_shape.0[0]),
            }
            .to_mlir_err());
        }
        if !dim_compatible(&a_shape.0[0], &c_shape.0[0]) {
            return Err(LinalgDialectError::MatmulShapeMismatch {
                message: format!("A M dimension {} does not match C M dimension {}", a_shape.0[0], c_shape.0[0]),
            }
            .to_mlir_err());
        }
        if !dim_compatible(&b_shape.0[1], &c_shape.0[1]) {
            return Err(LinalgDialectError::MatmulShapeMismatch {
                message: format!("B N dimension {} does not match C N dimension {}", b_shape.0[1], c_shape.0[1]),
            }
            .to_mlir_err());
        }

        let is_float = a_element.read().data_ref::<F32Type>().is_some();
        let is_integer = a_element.read().data_ref::<IntegerType>().is_some();
        if !is_float && !is_integer {
            return Err(LinalgDialectError::UnsupportedMatmulElementType(type_name(&a_element)).to_mlir_err());
        }

        let indexing_maps = vec![
            AffineMap::new(3, 0, vec![AffineExpr::Dim(0), AffineExpr::Dim(2)]),
            AffineMap::new(3, 0, vec![AffineExpr::Dim(2), AffineExpr::Dim(1)]),
            AffineMap::new(3, 0, vec![AffineExpr::Dim(0), AffineExpr::Dim(1)]),
        ];
        let iterator_types = vec![IteratorType::Parallel, IteratorType::Parallel, IteratorType::Reduction];

        let generic = <GenericOp as Op>::create_impl(
            context,
            (vec![c_ty.clone()], vec![a.clone(), b.clone()], vec![c.clone()], indexing_maps, iterator_types),
            options,
        )?;

        {
            let mut context = context;
            insertion_point!(context, generic.body.clone());

            let arguments = generic.body.read().arguments.clone();
            let product = if is_float {
                arith::mulf(&mut context, &arguments[0], &arguments[1])?
            } else {
                arith::muli(&mut context, &arguments[0], &arguments[1])?
            };
            let sum = if is_float {
                arith::addf(&mut context, &arguments[2], &product)?
            } else {
                arith::addi(&mut context, &arguments[2], &product)?
            };
            yield_(&mut context, [&sum])?;
        }

        Ok(Self { inner: generic })
    }

    fn from_operation(_operation: Ref<Operation>) -> MlirResult<Self> {
        todo!()
    }
}

pub fn matmul(
    context: &mut Context,
    a: impl IntoRef<Value>,
    b: impl IntoRef<Value>,
    c: impl IntoRef<Value>,
) -> MlirResult<Ref<Value>> {
    let operation = <MatmulOp as Op>::create(context, (a.into_ref(), b.into_ref(), c.into_ref()), ())?;
    operation
        .result(0)
        .ok_or_else(|| LinalgDialectError::ResultCountMismatch { expected: 1, actual: 0 }.to_mlir_err())
}

// ====================================================================================== //
//               GenericOp
// ====================================================================================== //

pub struct GenericOp {
    pub indexing_maps: Vec<AffineMap>,
    pub iterator_types: Vec<IteratorType>,

    pub inputs: Vec<Ref<Value>>,
    pub outputs: Vec<Ref<Value>>,

    pub body: Ref<Block>,

    pub operation: Ref<Operation>,
}

impl Op for GenericOp {
    type Args = (Vec<Ref<Type>>, Vec<Ref<Value>>, Vec<Ref<Value>>, Vec<AffineMap>, Vec<IteratorType>);

    fn create_impl(
        context: &mut Context,
        (result_tensors, inputs, outputs, indexing_maps, iterator_types): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        validate_generic(&result_tensors, &inputs, &outputs, &indexing_maps, &iterator_types)?;

        // indexing_maps 和 iterator_types 都是 attr，封装为 Attr 并且放入 Array
        let indexing_map_attrs = indexing_maps.iter().map(|im| context.attr_affine_map(im.clone())).collect();
        let iterator_type_attrs =
            iterator_types.iter().map(|iterator_type| IteratorType::get(context, *iterator_type)).collect();
        let indexing_map_attr = context.attr_array(indexing_map_attrs);
        let iterator_type_attr = context.attr_array(iterator_type_attrs);
        // linalg.generic uses AttrSizedOperandSegments; the generic MLIR form
        // requires the derived dense i32 array to be present explicitly.
        let operand_segment_sizes = context.attr_dense_i32_array(vec![inputs.len() as i32, outputs.len() as i32]);

        // 根据输入推导 body 的 argument type
        let body_arg_types: Vec<Ref<Type>> = inputs
            .iter()
            .chain(outputs.iter())
            .map(|operand| operand_element_type(&operand.read().ty.clone()))
            .collect();

        let mut builder = context
            .operation_builder("linalg.generic")
            .insert_into(options.block)
            .location(options.location)
            .attribute("indexing_maps", indexing_map_attr)
            .attribute("iterator_types", iterator_type_attr)
            .attribute("operandSegmentSizes", operand_segment_sizes)
            .operands(inputs.clone())
            .operands(outputs.clone())
            .result_types(result_tensors);

        // 构造一个 body，为 body 申请 argument
        let region = builder.add_region(RegionKind::SSAConfig);
        let body = builder.add_block(region);
        for arg_ty in body_arg_types.into_iter() {
            builder.add_block_argument(body.clone(), arg_ty);
        }

        Ok(Self { operation: builder.build(), indexing_maps, iterator_types, inputs, outputs, body })
    }

    fn from_operation(_operation: Ref<Operation>) -> crate::MlirResult<Self> {
        todo!()
    }
}

impl GenericOp {
    pub fn results(&self) -> Vec<Ref<Value>> {
        self.operation.read().results.clone()
    }

    pub fn result(&self, index: usize) -> Option<Ref<Value>> {
        self.operation.read().results.get(index).cloned()
    }
}

pub fn generic<R, I, O, M, T>(
    context: &mut Context,
    result_tensors: R,
    inputs: I,
    outputs: O,
    indexing_maps: M,
    iterator_types: T,
) -> MlirResult<GenericOp>
where
    R: IntoIterator,
    R::Item: IntoRef<Type>,
    I: IntoIterator,
    I::Item: IntoRef<Value>,
    O: IntoIterator,
    O::Item: IntoRef<Value>,
    M: IntoIterator<Item = AffineMap>,
    T: IntoIterator<Item = IteratorType>,
{
    let result_tensors = result_tensors.into_iter().map(|ty| ty.into_ref()).collect();
    let inputs = inputs.into_iter().map(|value| value.into_ref()).collect();
    let outputs = outputs.into_iter().map(|value| value.into_ref()).collect();
    let indexing_maps = indexing_maps.into_iter().collect();
    let iterator_types = iterator_types.into_iter().collect();

    <GenericOp as Op>::create(context, (result_tensors, inputs, outputs, indexing_maps, iterator_types), ())
}

/// Build a buffer-semantics `linalg.generic` whose outputs are memrefs.
///
/// Tensor-output generics return a tensor and take `result_tensors`; memref
/// outputs are written in place and therefore have no SSA results.
pub fn generic_buffer<I, O, M, T>(
    context: &mut Context,
    inputs: I,
    outputs: O,
    indexing_maps: M,
    iterator_types: T,
) -> MlirResult<GenericOp>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
    O: IntoIterator,
    O::Item: IntoRef<Value>,
    M: IntoIterator<Item = AffineMap>,
    T: IntoIterator<Item = IteratorType>,
{
    let inputs = inputs.into_iter().map(|value| value.into_ref()).collect();
    let outputs = outputs.into_iter().map(|value| value.into_ref()).collect();
    let indexing_maps = indexing_maps.into_iter().collect();
    let iterator_types = iterator_types.into_iter().collect();

    <GenericOp as Op>::create(context, (Vec::<Ref<Type>>::new(), inputs, outputs, indexing_maps, iterator_types), ())
}

fn type_name(ty: &Ref<Type>) -> String {
    ty.read().display()
}

fn operand_element_type(ty: &Ref<Type>) -> Ref<Type> {
    let ty_guard = ty.read();
    if let Some(tensor) = ty_guard.data_ref::<TensorType>() {
        tensor.element.clone()
    } else if let Some(memref) = ty_guard.data_ref::<MemRefType>() {
        memref.element.clone()
    } else {
        ty.clone()
    }
}

fn operand_rank(ty: &Ref<Type>) -> usize {
    let ty_guard = ty.read();
    if let Some(tensor) = ty_guard.data_ref::<TensorType>() {
        tensor.shape.0.len()
    } else if let Some(memref) = ty_guard.data_ref::<MemRefType>() {
        memref.shape.0.len()
    } else {
        0
    }
}

fn tensor_shape_and_element(ty: &Ref<Type>) -> MlirResult<(Shape, Ref<Type>)> {
    let ty_guard = ty.read();
    let tensor = ty_guard
        .data_ref::<TensorType>()
        .ok_or_else(|| LinalgDialectError::ExpectedTensorType(ty_guard.display()).to_mlir_err())?;
    Ok((tensor.shape.clone(), tensor.element.clone()))
}

fn dim_compatible(left: &Dim, right: &Dim) -> bool {
    left == right || left.is_dynamic() || right.is_dynamic()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GenericOutputKind {
    Tensor,
    MemRef,
}

fn validate_generic(
    result_tensors: &[Ref<Type>],
    inputs: &[Ref<Value>],
    outputs: &[Ref<Value>],
    indexing_maps: &[AffineMap],
    iterator_types: &[IteratorType],
) -> MlirResult<()> {
    if outputs.is_empty() {
        return Err(LinalgDialectError::NoOutputs.to_mlir_err());
    }

    let mut kind: Option<GenericOutputKind> = None;
    let mut first_shape: Option<Shape> = None;
    for (index, output) in outputs.iter().enumerate() {
        let output_ty = output.read().ty.clone();
        let output_guard = output_ty.read();
        let (this_kind, shape) = if let Some(tensor) = output_guard.data_ref::<TensorType>() {
            (GenericOutputKind::Tensor, tensor.shape.clone())
        } else if let Some(memref) = output_guard.data_ref::<MemRefType>() {
            (GenericOutputKind::MemRef, memref.shape.clone())
        } else {
            return Err(LinalgDialectError::ExpectedTensorOrMemRefType(output_guard.display()).to_mlir_err());
        };
        drop(output_guard);

        if let Some(existing) = kind {
            if existing != this_kind {
                return Err(LinalgDialectError::MixedOutputKinds.to_mlir_err());
            }
        } else {
            kind = Some(this_kind);
        }

        if let Some(expected) = &first_shape {
            if shape != *expected {
                return Err(LinalgDialectError::OutputShapeMismatch { index }.to_mlir_err());
            }
        } else {
            first_shape = Some(shape);
        }

        if this_kind == GenericOutputKind::Tensor {
            let Some(result_ty) = result_tensors.get(index) else {
                return Err(LinalgDialectError::ResultCountMismatch {
                    expected: outputs.len(),
                    actual: result_tensors.len(),
                }
                .to_mlir_err());
            };
            if result_ty != &output_ty {
                return Err(LinalgDialectError::ResultTypeMismatch {
                    index,
                    expected: type_name(&output_ty),
                    actual: type_name(result_ty),
                }
                .to_mlir_err());
            }
        }
    }

    match kind {
        Some(GenericOutputKind::Tensor) => {
            if result_tensors.len() != outputs.len() {
                return Err(LinalgDialectError::ResultCountMismatch {
                    expected: outputs.len(),
                    actual: result_tensors.len(),
                }
                .to_mlir_err());
            }
        }
        Some(GenericOutputKind::MemRef) => {
            if !result_tensors.is_empty() {
                return Err(
                    LinalgDialectError::MemRefOutputRequiresNoResults { actual: result_tensors.len() }.to_mlir_err()
                );
            }
        }
        None => unreachable!("outputs is non-empty"),
    }

    let operand_count = inputs.len() + outputs.len();
    if indexing_maps.len() != operand_count {
        return Err(LinalgDialectError::IndexingMapCountMismatch {
            expected: operand_count,
            actual: indexing_maps.len(),
        }
        .to_mlir_err());
    }

    let loop_count = iterator_types.len();
    for (map_index, (operand, map)) in inputs.iter().chain(outputs.iter()).zip(indexing_maps.iter()).enumerate() {
        if map.dims as usize != loop_count {
            return Err(LinalgDialectError::IndexingMapDimMismatch {
                index: map_index,
                expected: loop_count,
                actual: map.dims as usize,
            }
            .to_mlir_err());
        }

        if map.symbols != 0 {
            return Err(
                LinalgDialectError::IndexingMapHasSymbols { index: map_index, symbols: map.symbols }.to_mlir_err()
            );
        }

        let operand_ty = operand.read().ty.clone();
        let rank = operand_rank(&operand_ty);
        if map.results.len() != rank {
            return Err(LinalgDialectError::IndexingMapResultCountMismatch {
                index: map_index,
                expected: rank,
                actual: map.results.len(),
            }
            .to_mlir_err());
        }

        if map_index >= inputs.len() {
            let mut used = vec![false; loop_count];
            for expr in &map.results {
                let AffineExpr::Dim(dim) = expr else {
                    return Err(LinalgDialectError::OutputMapNotProjectedPermutation { index: map_index }.to_mlir_err());
                };
                let dim = *dim as usize;
                if dim >= loop_count || iterator_types[dim] == IteratorType::Reduction || used[dim] {
                    return Err(LinalgDialectError::OutputMapNotProjectedPermutation { index: map_index }.to_mlir_err());
                }
                used[dim] = true;
            }
        }
    }

    Ok(())
}

// ====================================================================================== //
//               YieldOp
// ====================================================================================== //

pub struct YieldOp {
    pub operation: Ref<Operation>,
}

impl YieldOp {
    pub const NAME: &'static str = "linalg.yield";

    pub fn values(&self) -> Vec<Ref<Value>> {
        self.operation.read().operands.clone()
    }
}

impl Op for YieldOp {
    type Args = Vec<Ref<Value>>;

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                LinalgDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let result_count = operation.read().results.len();
        if result_count != 0 {
            return Err(LinalgDialectError::ResultCountMismatch { expected: 0, actual: result_count }.to_mlir_err());
        }

        Ok(Self { operation })
    }

    fn create_impl(context: &mut Context, values: Self::Args, options: OperationBuilderOptions) -> MlirResult<Self> {
        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands(values)
            .build();

        Ok(Self { operation })
    }
}

pub fn yield_<I>(context: &mut Context, values: I) -> MlirResult<YieldOp>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let values = values.into_iter().map(|value| value.into_ref()).collect();
    <YieldOp as Op>::create(context, values, ())
}

// ====================================================================================== //
//               IteratorType
// ====================================================================================== //

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IteratorType {
    Parallel,
    Reduction,
}

impl IteratorType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Parallel => "parallel",
            Self::Reduction => "reduction",
        }
    }

    pub fn from_str(value: &str) -> Option<Self> {
        match value {
            "parallel" => Some(Self::Parallel),
            "reduction" => Some(Self::Reduction),
            _ => None,
        }
    }

    pub fn get(context: &mut Context, value: IteratorType) -> Ref<Attribute> {
        let dialect = context.register_dialect(LinalgDialect);
        context.intern_attr(dialect, value)
    }
}

impl AttrData for IteratorType {
    fn display(&self) -> String {
        format!("#linalg.iterator_type<{}>", self.as_str())
    }

    fn eq(&self, other: &dyn AttrData) -> bool {
        (other as &dyn Any).downcast_ref::<Self>().is_some_and(|other| self == other)
    }
}

// ====================================================================================== //
//               Error
// ====================================================================================== //

#[derive(Debug, thiserror::Error)]
pub enum LinalgDialectError {
    #[error("expected operation `{expected}`, but got `{actual}`")]
    UnexpectedOperation { expected: String, actual: String },

    #[error("expected tensor type, but got {0}")]
    ExpectedTensorType(String),

    #[error("expected tensor or memref type, but got {0}")]
    ExpectedTensorOrMemRefType(String),

    #[error("linalg.generic outputs must be all tensors or all memrefs")]
    MixedOutputKinds,

    #[error("linalg.generic needs at least one output")]
    NoOutputs,

    #[error("memref-output linalg.generic must not have result tensors, got {actual}")]
    MemRefOutputRequiresNoResults { actual: usize },

    #[error("expected {expected} results, got {actual}")]
    ResultCountMismatch { expected: usize, actual: usize },

    #[error("result {index} type {actual} does not match output type {expected}")]
    ResultTypeMismatch { index: usize, expected: String, actual: String },

    #[error("output {index} does not have the same shape as output 0")]
    OutputShapeMismatch { index: usize },

    #[error("expected {expected} indexing maps, got {actual}")]
    IndexingMapCountMismatch { expected: usize, actual: usize },

    #[error("indexing map {index} has {actual} dims, expected {expected}")]
    IndexingMapDimMismatch { index: usize, expected: usize, actual: usize },

    #[error("indexing map {index} has {symbols} symbols; linalg.generic does not support symbol maps")]
    IndexingMapHasSymbols { index: usize, symbols: u32 },

    #[error("indexing map {index} has {actual} results, expected rank {expected}")]
    IndexingMapResultCountMismatch { index: usize, expected: usize, actual: usize },

    #[error("output indexing map {index} is not a projected permutation of parallel dimensions")]
    OutputMapNotProjectedPermutation { index: usize },

    #[error("matmul expects rank 2 tensors, but {operand} has rank {actual}")]
    MatmulRank { operand: &'static str, actual: usize },

    #[error("matmul element types must match: expected {expected}, got {actual}")]
    MatmulElementTypeMismatch { expected: String, actual: String },

    #[error("incompatible matmul shapes: {message}")]
    MatmulShapeMismatch { message: String },

    #[error("matmul does not support element type {0}")]
    UnsupportedMatmulElementType(String),
}

impl LinalgDialectError {
    fn to_mlir_err(self) -> MlirError {
        MlirError::Dialect("linalg", self.to_string())
    }
}

impl Into<MlirError> for LinalgDialectError {
    fn into(self) -> MlirError {
        self.to_mlir_err()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialects::arith::{self, ArithDialect};
    use crate::dialects::tensor::{self, TensorDialect};
    use crate::insertion_point;
    use crate::ir::{Context, Module, Op};

    #[test]
    fn iterator_types_are_linalg_attributes() {
        let mut context = Context::new();

        let parallel = IteratorType::get(&mut context, IteratorType::Parallel);
        assert_eq!(parallel.read().display(), "#linalg.iterator_type<parallel>");
        assert_eq!(parallel.read().dialect().read().namespace(), "linalg");

        let again = IteratorType::get(&mut context, IteratorType::Parallel);
        assert!(parallel == again);
    }

    #[test]
    fn builds_generic_op_with_body_and_yield() {
        let mut context = Context::new();
        context.register_dialect(TensorDialect);
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let f32_ty = context.type_f32();
        let tensor_ty = context.type_tensor(&f32_ty, [4]);
        let input = tensor::empty(&mut context, [4], &f32_ty).expect("input");
        let output = tensor::empty(&mut context, [4], &f32_ty).expect("output");
        let map = AffineMap::identity(1);

        let generic = <GenericOp as Op>::create(
            &mut context,
            (vec![tensor_ty], vec![input], vec![output], vec![map.clone(), map], vec![IteratorType::Parallel]),
            (),
        )
        .expect("generic");

        let arguments = generic.body.read().arguments.clone();
        assert_eq!(arguments.len(), 2);
        assert_eq!(arguments[0].read().ty.read().display(), "f32");
        assert_eq!(arguments[1].read().ty.read().display(), "f32");

        {
            insertion_point!(context, generic.body.clone());
            let lhs = arguments[0].clone();
            let rhs = arguments[1].clone();
            let sum = arith::addf(&mut context, &lhs, &rhs).expect("addf");
            yield_(&mut context, [&sum]).expect("yield");
        }

        let operations = generic.body.read().operations.clone();
        assert_eq!(operations.len(), 2);
        assert_eq!(operations[0].read().name, "arith.addf");
        assert_eq!(operations[1].read().name, "linalg.yield");
        assert_eq!(operations[1].read().operands.len(), 1);

        let yield_view = YieldOp::from_operation(operations[1].clone()).expect("yield view");
        assert_eq!(yield_view.values().len(), 1);
    }

    #[test]
    fn rejects_invalid_generic_ops() {
        let mut context = Context::new();
        context.register_dialect(TensorDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let f32_ty = context.type_f32();
        let tensor_ty = context.type_tensor(&f32_ty, [4]);
        let input = tensor::empty(&mut context, [4], &f32_ty).expect("input");
        let output = tensor::empty(&mut context, [4], &f32_ty).expect("output");
        let map = AffineMap::identity(1);

        let err = match <GenericOp as Op>::create(
            &mut context,
            (
                vec![tensor_ty.clone()],
                vec![input.clone()],
                vec![output.clone()],
                vec![map.clone()],
                vec![IteratorType::Parallel],
            ),
            (),
        ) {
            Ok(_) => panic!("expected map count mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("linalg", _)));

        let bad_output_map = AffineMap::parse("affine_map<(d0) -> (d0 + 1)>").expect("map");
        let err = match <GenericOp as Op>::create(
            &mut context,
            (
                vec![tensor_ty.clone()],
                vec![input],
                vec![output.clone()],
                vec![map.clone(), bad_output_map],
                vec![IteratorType::Parallel],
            ),
            (),
        ) {
            Ok(_) => panic!("expected bad output map"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("linalg", _)));

        let err = match <GenericOp as Op>::create(
            &mut context,
            (vec![f32_ty], vec![], vec![output], vec![map.clone(), map], vec![IteratorType::Parallel]),
            (),
        ) {
            Ok(_) => panic!("expected result type mismatch"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("linalg", _)));
    }

    #[test]
    fn builds_matmul_generic() {
        let mut context = Context::new();
        context.register_dialect(TensorDialect);
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let f32_ty = context.type_f32();
        let a = tensor::empty(&mut context, [2, 3], &f32_ty).expect("a");
        let b = tensor::empty(&mut context, [3, 4], &f32_ty).expect("b");
        let c = tensor::empty(&mut context, [2, 4], &f32_ty).expect("c");

        let op = <MatmulOp as Op>::create(&mut context, (a.clone(), b.clone(), c.clone()), ()).expect("matmul");
        assert_eq!(op.inner.indexing_maps.len(), 3);
        assert_eq!(
            op.inner.iterator_types,
            vec![IteratorType::Parallel, IteratorType::Parallel, IteratorType::Reduction]
        );
        assert_eq!(op.inner.indexing_maps[0].to_string(), "affine_map<(d0, d1, d2) -> (d0, d2)>");
        assert_eq!(op.inner.indexing_maps[1].to_string(), "affine_map<(d0, d1, d2) -> (d2, d1)>");
        assert_eq!(op.inner.indexing_maps[2].to_string(), "affine_map<(d0, d1, d2) -> (d0, d1)>");

        let results = op.results();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].read().ty.read().display(), "tensor<2x4xf32>");

        let arguments = op.inner.body.read().arguments.clone();
        assert_eq!(arguments.len(), 3);
        for argument in &arguments {
            assert_eq!(argument.read().ty.read().display(), "f32");
        }

        let operations = op.inner.body.read().operations.clone();
        assert_eq!(operations.len(), 3);
        assert_eq!(operations[0].read().name, "arith.mulf");
        assert_eq!(operations[1].read().name, "arith.addf");
        assert_eq!(operations[2].read().name, "linalg.yield");

        let value = matmul(&mut context, &a, &b, &c).expect("matmul value");
        assert_eq!(value.read().ty.read().display(), "tensor<2x4xf32>");
    }

    #[test]
    fn builds_integer_matmul_generic() {
        let mut context = Context::new();
        context.register_dialect(TensorDialect);
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        let a = tensor::empty(&mut context, [2, 3], &i32_ty).expect("a");
        let b = tensor::empty(&mut context, [3, 4], &i32_ty).expect("b");
        let c = tensor::empty(&mut context, [2, 4], &i32_ty).expect("c");

        let op = <MatmulOp as Op>::create(&mut context, (a.clone(), b.clone(), c.clone()), ()).expect("matmul");
        let operations = op.inner.body.read().operations.clone();
        assert_eq!(operations.len(), 3);
        assert_eq!(operations[0].read().name, "arith.muli");
        assert_eq!(operations[1].read().name, "arith.addi");
        assert_eq!(operations[2].read().name, "linalg.yield");
    }

    #[test]
    fn rejects_invalid_matmul_ops() {
        let mut context = Context::new();
        context.register_dialect(TensorDialect);
        context.register_dialect(ArithDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let f32_ty = context.type_f32();
        let i32_ty = context.type_i32();

        let a = tensor::empty(&mut context, [2, 3], &f32_ty).expect("a");
        let b = tensor::empty(&mut context, [3, 4], &f32_ty).expect("b");
        let c = tensor::empty(&mut context, [2, 4], &f32_ty).expect("c");

        let a_rank1 = tensor::empty(&mut context, [3], &f32_ty).expect("a rank1");
        let err = match matmul(&mut context, &a_rank1, &b, &c) {
            Ok(_) => panic!("expected rank error"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("linalg", _)));

        let b_bad = tensor::empty(&mut context, [5, 4], &f32_ty).expect("b bad");
        let err = match matmul(&mut context, &a, &b_bad, &c) {
            Ok(_) => panic!("expected K shape error"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("linalg", _)));

        let c_int = tensor::empty(&mut context, [2, 4], &i32_ty).expect("c int");
        let err = match matmul(&mut context, &a, &b, &c_int) {
            Ok(_) => panic!("expected element type error"),
            Err(err) => err,
        };
        assert!(matches!(err, MlirError::Dialect("linalg", _)));
    }

    #[test]
    fn builds_memref_output_generic_op() {
        use crate::dialects::memref::{self, MemRefDialect};

        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(MemRefDialect);

        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let f32_ty = context.type_f32();
        let a = memref::alloc(&mut context, [2, 3], f32_ty.clone()).expect("a");
        let b = memref::alloc(&mut context, [2, 3], f32_ty.clone()).expect("b");
        let out = memref::alloc(&mut context, [2, 3], f32_ty).expect("out");
        let identity = AffineMap::identity(2);

        let generic = generic_buffer(
            &mut context,
            [a, b],
            [out],
            [identity.clone(), identity.clone(), identity],
            [IteratorType::Parallel, IteratorType::Parallel],
        )
        .expect("generic_buffer");

        {
            insertion_point!(context, generic.body.clone());
            let arguments = generic.body.read().arguments.clone();
            let sum = arith::addf(&mut context, arguments[0].clone(), arguments[1].clone()).expect("addf");
            yield_(&mut context, [sum]).expect("yield");
        }

        assert!(generic.results().is_empty());
        let op = generic.operation.read();
        let segments = op.get_attr("operandSegmentSizes").expect("operandSegmentSizes");
        assert_eq!(segments.read().display(), "array<i32: 2, 1>");
        drop(op);
        assert_eq!(generic.body.read().operations.len(), 2);
    }
}
