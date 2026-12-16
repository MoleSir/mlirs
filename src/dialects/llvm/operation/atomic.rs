use crate::{
    IntoRef, MlirError, MlirResult, Ref,
    dialects::llvm::{AtomicBinOp, AtomicOrdering, LlvmDialectError, PointerType, StructType},
    ir::{Context, IntegerType, Op, Operation, OperationBuilderOptions, Type, Value},
};

// ====================================================================================== //
//               FenceOp
// ====================================================================================== //

pub struct FenceOp {
    pub operation: Ref<Operation>,
    pub ordering: AtomicOrdering,
}

impl FenceOp {
    pub const NAME: &'static str = "llvm.fence";
}

impl Op for FenceOp {
    type Args = AtomicOrdering;

    fn create_impl(context: &mut Context, ordering: AtomicOrdering, options: OperationBuilderOptions) -> MlirResult<Self> {
        validate_fence_ordering(Self::NAME, ordering)?;

        let ordering_attr = AtomicOrdering::get(context, ordering);
        let operation =
            context.operation_builder_with(Self::NAME, options).attribute("ordering", ordering_attr).build();
        Ok(Self { operation, ordering })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (operand_count, result_count) = {
            let op = operation.read();
            (op.operands.len(), op.results.len())
        };

        if operand_count != 0 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 0, actual: operand_count }.into());
        }
        if result_count != 0 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 0, actual: result_count }.into());
        }

        let ordering = read_ordering_attr(Self::NAME, &operation)?;
        validate_fence_ordering(Self::NAME, ordering)?;
        Ok(Self { operation, ordering })
    }
}

pub fn fence(context: &mut Context, ordering: AtomicOrdering) -> MlirResult<FenceOp> {
    <FenceOp as Op>::create(context, ordering, ())
}

// ====================================================================================== //
//               Atomicrmw Op
// ====================================================================================== //

pub struct AtomicrmwOp {
    pub operation: Ref<Operation>,
    pub pointer: Ref<Value>,
    pub value: Ref<Value>,
    pub binop: AtomicBinOp,
    pub ordering: AtomicOrdering,
    pub result: Ref<Value>,
}

impl AtomicrmwOp {
    pub const NAME: &'static str = "llvm.atomicrmw";
}

impl Op for AtomicrmwOp {
    type Args = (Ref<Value>, Ref<Value>, AtomicBinOp, AtomicOrdering);

    fn create_impl(
        context: &mut Context,
        (pointer, value, binop, ordering): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_pointer_operand(Self::NAME, &pointer)?;
        check_integer_operand(Self::NAME, &value)?;
        validate_rmw_ordering(Self::NAME, ordering)?;

        let value_ty = value.read().ty.clone();
        let binop_attr = AtomicBinOp::get(context, binop);
        let ordering_attr = AtomicOrdering::get(context, ordering);

        let operation = context
            .operation_builder_with(Self::NAME, options)
            .operand(pointer.clone())
            .operand(value.clone())
            .attribute("binop", binop_attr)
            .attribute("ordering", ordering_attr)
            .result_type(value_ty)
            .build();

        let result = operation.read().results[0].clone();

        Ok(Self { operation, pointer, value, binop, ordering, result })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (operand_count, result_count, operands, results) = {
            let op = operation.read();
            (op.operands.len(), op.results.len(), op.operands.clone(), op.results.clone())
        };

        if operand_count != 2 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 2, actual: operand_count }.into());
        }
        if result_count != 1 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 1, actual: result_count }.into());
        }

        let pointer = operands[0].clone();
        let value = operands[1].clone();
        let result = results[0].clone();

        check_pointer_operand(Self::NAME, &pointer)?;
        check_integer_operand(Self::NAME, &value)?;

        let value_ty = value.read().ty.clone();
        let result_ty = result.read().ty.clone();
        if !result_ty.read().eq(&value_ty.read()) {
            return Err(LlvmDialectError::ResultTypeMismatch {
                op: Self::NAME,
                expected: value_ty.read().display(),
                actual: result_ty.read().display(),
            }
            .into());
        }

        let binop = read_binop_attr(Self::NAME, &operation)?;
        let ordering = read_ordering_attr(Self::NAME, &operation)?;
        validate_rmw_ordering(Self::NAME, ordering)?;

        Ok(Self { operation, pointer, value, binop, ordering, result })
    }
}

pub fn atomicrmw(
    context: &mut Context,
    pointer: impl IntoRef<Value>,
    value: impl IntoRef<Value>,
    binop: AtomicBinOp,
    ordering: AtomicOrdering,
) -> MlirResult<AtomicrmwOp> {
    <AtomicrmwOp as Op>::create(context, (pointer.into_ref(), value.into_ref(), binop, ordering), ())
}

// ====================================================================================== //
//               Cmpxchg Op
// ====================================================================================== //

pub struct CmpxchgOp {
    pub operation: Ref<Operation>,
    pub pointer: Ref<Value>,
    pub expected: Ref<Value>,
    pub new_value: Ref<Value>,
    pub success_ordering: AtomicOrdering,
    pub failure_ordering: AtomicOrdering,
    pub result: Ref<Value>,
}

impl CmpxchgOp {
    pub const NAME: &'static str = "llvm.cmpxchg";
}

impl Op for CmpxchgOp {
    type Args = (Ref<Value>, Ref<Value>, Ref<Value>, AtomicOrdering, AtomicOrdering);

    fn create_impl(
        context: &mut Context,
        (pointer, expected, new_value, success_ordering, failure_ordering): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_pointer_operand(Self::NAME, &pointer)?;
        check_integer_operand(Self::NAME, &expected)?;
        check_integer_operand(Self::NAME, &new_value)?;

        let expected_ty = expected.read().ty.clone();
        let new_ty = new_value.read().ty.clone();
        if !expected_ty.read().eq(&new_ty.read()) {
            return Err(LlvmDialectError::OperandTypeMismatch {
                op: Self::NAME,
                lhs: expected_ty.read().display(),
                rhs: new_ty.read().display(),
            }
            .into());
        }

        validate_cmpxchg_orderings(Self::NAME, success_ordering, failure_ordering)?;

        let i1_ty = context.type_i1();
        let result_ty = StructType::get(context, [expected_ty, i1_ty], false);
        let success_attr = AtomicOrdering::get(context, success_ordering);
        let failure_attr = AtomicOrdering::get(context, failure_ordering);

        let operation = context
            .operation_builder_with(Self::NAME, options)
            .operands([pointer.clone(), expected.clone(), new_value.clone()])
            .attribute("success_ordering", success_attr)
            .attribute("failure_ordering", failure_attr)
            .result_type(result_ty)
            .build();

        let result = operation.read().results[0].clone();

        Ok(Self { operation, pointer, expected, new_value, success_ordering, failure_ordering, result })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (operand_count, result_count, operands, results) = {
            let op = operation.read();
            (op.operands.len(), op.results.len(), op.operands.clone(), op.results.clone())
        };

        if operand_count != 3 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 3, actual: operand_count }.into());
        }
        if result_count != 1 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 1, actual: result_count }.into());
        }

        let pointer = operands[0].clone();
        let expected = operands[1].clone();
        let new_value = operands[2].clone();
        let result = results[0].clone();

        check_pointer_operand(Self::NAME, &pointer)?;
        check_integer_operand(Self::NAME, &expected)?;
        check_integer_operand(Self::NAME, &new_value)?;

        let expected_ty = expected.read().ty.clone();
        let new_ty = new_value.read().ty.clone();
        if !expected_ty.read().eq(&new_ty.read()) {
            return Err(LlvmDialectError::OperandTypeMismatch {
                op: Self::NAME,
                lhs: expected_ty.read().display(),
                rhs: new_ty.read().display(),
            }
            .into());
        }

        let result_ty = result.read().ty.clone();
        check_cmpxchg_result(Self::NAME, &expected_ty, &result_ty)?;

        let success_ordering = read_named_ordering_attr(Self::NAME, &operation, "success_ordering")?;
        let failure_ordering = read_named_ordering_attr(Self::NAME, &operation, "failure_ordering")?;
        validate_cmpxchg_orderings(Self::NAME, success_ordering, failure_ordering)?;

        Ok(Self { operation, pointer, expected, new_value, success_ordering, failure_ordering, result })
    }
}

pub fn cmpxchg(
    context: &mut Context,
    pointer: impl IntoRef<Value>,
    expected: impl IntoRef<Value>,
    new_value: impl IntoRef<Value>,
    success_ordering: AtomicOrdering,
    failure_ordering: AtomicOrdering,
) -> MlirResult<CmpxchgOp> {
    <CmpxchgOp as Op>::create(
        context,
        (
            pointer.into_ref(),
            expected.into_ref(),
            new_value.into_ref(),
            success_ordering,
            failure_ordering,
        ),
        (),
    )
}

// ====================================================================================== //
//               Function
// ====================================================================================== //

/// 检查 operand 是否是 LLVM pointer
fn check_pointer_operand(op_name: &'static str, pointer: &Ref<Value>) -> MlirResult<()> {
    let ty = pointer.read().ty.clone();
    let guard = ty.read();
    if !guard.is_type::<PointerType>() {
        return Err(LlvmDialectError::ExpectedPointerType { op: op_name, actual: guard.display() }.into());
    }
    Ok(())
}

/// 检查 operand 是否是整数类型
fn check_integer_operand(op_name: &'static str, value: &Ref<Value>) -> MlirResult<()> {
    let ty = value.read().ty.clone();
    let guard = ty.read();
    if !guard.is_type::<IntegerType>() {
        return Err(LlvmDialectError::ExpectedIntegerType { op: op_name, actual: guard.display() }.into());
    }
    Ok(())
}

/// 检查 fence 的 ordering 是否合法
fn validate_fence_ordering(op_name: &'static str, ordering: AtomicOrdering) -> MlirResult<()> {
    if !matches!(
        ordering,
        AtomicOrdering::Acquire | AtomicOrdering::Release | AtomicOrdering::AcqRel | AtomicOrdering::SeqCst
    ) {
        return Err(LlvmDialectError::InvalidAtomicOrdering {
            op: op_name,
            ordering: ordering.as_str().to_string(),
        }
        .into());
    }
    Ok(())
}

/// 检查 atomicrmw 的 ordering 是否合法
fn validate_rmw_ordering(op_name: &'static str, ordering: AtomicOrdering) -> MlirResult<()> {
    if !matches!(
        ordering,
        AtomicOrdering::Monotonic
            | AtomicOrdering::Acquire
            | AtomicOrdering::Release
            | AtomicOrdering::AcqRel
            | AtomicOrdering::SeqCst
    ) {
        return Err(LlvmDialectError::InvalidAtomicOrdering {
            op: op_name,
            ordering: ordering.as_str().to_string(),
        }
        .into());
    }
    Ok(())
}

/// 读取指定名字的 ordering 属性并转成 AtomicOrdering
fn read_named_ordering_attr(
    op_name: &'static str,
    operation: &Ref<Operation>,
    attribute: &'static str,
) -> MlirResult<AtomicOrdering> {
    let attr = operation.read().get_attr(attribute)?;
    let guard = attr.read();
    match guard.data_ref::<AtomicOrdering>() {
        Some(ordering) => Ok(*ordering),
        None => Err(LlvmDialectError::InvalidAttribute { op: op_name, attribute }.into()),
    }
}

/// 读取 ordering 属性并转成 AtomicOrdering
fn read_ordering_attr(op_name: &'static str, operation: &Ref<Operation>) -> MlirResult<AtomicOrdering> {
    read_named_ordering_attr(op_name, operation, "ordering")
}

/// 原子序强度，用于比较 failure ordering 是否强于 success ordering
fn ordering_strength(ordering: AtomicOrdering) -> u8 {
    match ordering {
        AtomicOrdering::Unordered => 0,
        AtomicOrdering::Monotonic => 1,
        AtomicOrdering::Acquire => 2,
        AtomicOrdering::Release => 3,
        AtomicOrdering::AcqRel => 4,
        AtomicOrdering::SeqCst => 5,
    }
}

/// 检查 cmpxchg 的 success/failure ordering 是否合法
fn validate_cmpxchg_orderings(
    op_name: &'static str,
    success: AtomicOrdering,
    failure: AtomicOrdering,
) -> MlirResult<()> {
    let invalid = |success: AtomicOrdering, failure: AtomicOrdering| -> MlirError {
        LlvmDialectError::InvalidCmpxchgOrdering {
            op: op_name,
            success: success.as_str().to_string(),
            failure: failure.as_str().to_string(),
        }
        .into()
    };

    if success == AtomicOrdering::Unordered {
        return Err(invalid(success, failure));
    }
    if !matches!(failure, AtomicOrdering::Monotonic | AtomicOrdering::Acquire | AtomicOrdering::SeqCst) {
        return Err(invalid(success, failure));
    }
    if ordering_strength(failure) > ordering_strength(success) {
        return Err(invalid(success, failure));
    }
    Ok(())
}

/// 检查 cmpxchg 的 result 类型是否是 !llvm.struct<(expected_ty, i1)>
fn check_cmpxchg_result(op_name: &'static str, expected_ty: &Ref<Type>, result_ty: &Ref<Type>) -> MlirResult<()> {
    let expected = format!("!llvm.struct<({}, i1)>", expected_ty.read().display());
    let guard = result_ty.read();
    let valid = guard.data_ref::<StructType>().is_some_and(|struct_ty| {
        !struct_ty.packed
            && struct_ty.fields.len() == 2
            && struct_ty.fields[0].read().eq(&expected_ty.read())
            && struct_ty.fields[1].read().data_ref::<IntegerType>().is_some_and(|ty| ty.bits == 1)
    });
    if !valid {
        return Err(LlvmDialectError::ExpectedCmpxchgResult {
            op: op_name,
            expected,
            actual: guard.display(),
        }
        .into());
    }
    Ok(())
}

/// 读取 binop 属性并转成 AtomicBinOp
fn read_binop_attr(op_name: &'static str, operation: &Ref<Operation>) -> MlirResult<AtomicBinOp> {
    let attr = operation.read().get_attr("binop")?;
    let guard = attr.read();
    match guard.data_ref::<AtomicBinOp>() {
        Some(binop) => Ok(*binop),
        None => Err(LlvmDialectError::InvalidAttribute { op: op_name, attribute: "binop" }.into()),
    }
}

// ====================================================================================== //
//               Tests
// ====================================================================================== //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MlirError, insertion_point,
        ir::{Context, Module, Type},
    };

    fn dummy_value(context: &mut Context, ty: &Ref<Type>) -> Ref<Value> {
        let operation = context.operation_builder("test.value").result_type(ty.clone()).build();
        operation.read().results[0].clone()
    }

    #[test]
    fn builds_fence() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let op = fence(&mut context, AtomicOrdering::SeqCst).expect("fence");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 1);
        {
            let raw = ops[0].read();
            assert_eq!(raw.name, "llvm.fence");
            assert!(raw.operands.is_empty());
            assert!(raw.results.is_empty());
            assert_eq!(raw.attributes["ordering"].read().display(), "#llvm.ordering<seq_cst>");
        }

        let view = FenceOp::from_operation(ops[0].clone()).expect("fence view");
        assert_eq!(view.ordering, AtomicOrdering::SeqCst);
        assert!(op.operation == ops[0]);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.fence\""));
        assert!(rendered.contains("#llvm.ordering<seq_cst>"));
    }

    #[test]
    fn fence_rejects_invalid_ordering_and_shape() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        insertion_point!(context, module.body.clone());

        let err = fence(&mut context, AtomicOrdering::Monotonic).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("ordering")));

        let value = dummy_value(&mut context, &i32_ty);
        let ordering_attr = AtomicOrdering::get(&mut context, AtomicOrdering::SeqCst);
        let operation =
            context.operation_builder("llvm.fence").operand(value).attribute("ordering", ordering_attr).build();
        let err = FenceOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("expects 0 operands")));

        let bad_attr = context.attr_string("seq_cst");
        let operation = context.operation_builder("llvm.fence").attribute("ordering", bad_attr).build();
        let err = FenceOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("ordering")));
    }

    #[test]
    fn builds_atomicrmw() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let ptr_ty = PointerType::get(&mut context, 1);
        let pointer = dummy_value(&mut context, &ptr_ty);
        let value = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let op = atomicrmw(&mut context, &pointer, &value, AtomicBinOp::Add, AtomicOrdering::SeqCst)
            .expect("atomicrmw");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 1);
        {
            let raw = ops[0].read();
            assert_eq!(raw.name, "llvm.atomicrmw");
            assert_eq!(raw.operands.len(), 2);
            assert_eq!(raw.results.len(), 1);
            assert_eq!(raw.attributes["binop"].read().display(), "#llvm.atomic_binop<add>");
            assert_eq!(raw.attributes["ordering"].read().display(), "#llvm.ordering<seq_cst>");
            assert_eq!(raw.results[0].read().ty.read().display(), "i32");
        }

        let view = AtomicrmwOp::from_operation(ops[0].clone()).expect("atomicrmw view");
        assert!(view.pointer == pointer);
        assert!(view.value == value);
        assert_eq!(view.binop, AtomicBinOp::Add);
        assert_eq!(view.ordering, AtomicOrdering::SeqCst);
        assert_eq!(view.result.read().ty.read().display(), "i32");
        assert!(op.operation == ops[0]);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.atomicrmw\""));
        assert!(rendered.contains("#llvm.atomic_binop<add>"));
    }

    #[test]
    fn atomicrmw_rejects_bad_operands_and_attributes() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let ptr_ty = PointerType::get(&mut context, 0);
        let pointer = dummy_value(&mut context, &ptr_ty);
        let not_pointer = dummy_value(&mut context, &i32_ty);
        let value = dummy_value(&mut context, &i32_ty);
        let float_value = dummy_value(&mut context, &f32_ty);
        insertion_point!(context, module.body.clone());

        let err = atomicrmw(&mut context, &not_pointer, &value, AtomicBinOp::Add, AtomicOrdering::SeqCst)
            .err()
            .expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer")));

        let err = atomicrmw(&mut context, &pointer, &float_value, AtomicBinOp::Add, AtomicOrdering::SeqCst)
            .err()
            .expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("integer")));

        let err = atomicrmw(&mut context, &pointer, &value, AtomicBinOp::Add, AtomicOrdering::Unordered)
            .err()
            .expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("ordering")));

        let binop_attr = context.attr_string("add");
        let ordering_attr = AtomicOrdering::get(&mut context, AtomicOrdering::SeqCst);
        let operation = context
            .operation_builder("llvm.atomicrmw")
            .operands([pointer, value])
            .attribute("binop", binop_attr)
            .attribute("ordering", ordering_attr)
            .result_type(i32_ty)
            .build();
        let err = AtomicrmwOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("binop")));
    }

    #[test]
    fn builds_cmpxchg() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let ptr_ty = PointerType::get(&mut context, 0);
        let pointer = dummy_value(&mut context, &ptr_ty);
        let expected = dummy_value(&mut context, &i32_ty);
        let new_value = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let op = cmpxchg(
            &mut context,
            &pointer,
            &expected,
            &new_value,
            AtomicOrdering::SeqCst,
            AtomicOrdering::Acquire,
        )
        .expect("cmpxchg");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 1);
        {
            let raw = ops[0].read();
            assert_eq!(raw.name, "llvm.cmpxchg");
            assert_eq!(raw.operands.len(), 3);
            assert_eq!(raw.results.len(), 1);
            assert_eq!(raw.attributes["success_ordering"].read().display(), "#llvm.ordering<seq_cst>");
            assert_eq!(raw.attributes["failure_ordering"].read().display(), "#llvm.ordering<acquire>");
            assert_eq!(raw.results[0].read().ty.read().display(), "!llvm.struct<(i32, i1)>");
        }

        let view = CmpxchgOp::from_operation(ops[0].clone()).expect("cmpxchg view");
        assert!(view.pointer == pointer);
        assert!(view.expected == expected);
        assert!(view.new_value == new_value);
        assert_eq!(view.success_ordering, AtomicOrdering::SeqCst);
        assert_eq!(view.failure_ordering, AtomicOrdering::Acquire);
        assert_eq!(view.result.read().ty.read().display(), "!llvm.struct<(i32, i1)>");
        assert!(op.operation == ops[0]);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.cmpxchg\""));
        assert!(rendered.contains("success_ordering"));
        assert!(rendered.contains("!llvm.struct<(i32, i1)>"));
    }

    #[test]
    fn cmpxchg_rejects_bad_operands_and_orderings() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let i64_ty = context.type_i64();
        let f32_ty = context.type_f32();
        let ptr_ty = PointerType::get(&mut context, 0);
        let pointer = dummy_value(&mut context, &ptr_ty);
        let not_pointer = dummy_value(&mut context, &i32_ty);
        let expected = dummy_value(&mut context, &i32_ty);
        let other_value = dummy_value(&mut context, &i32_ty);
        let wide_value = dummy_value(&mut context, &i64_ty);
        let float_value = dummy_value(&mut context, &f32_ty);
        insertion_point!(context, module.body.clone());

        let err = cmpxchg(
            &mut context,
            &not_pointer,
            &expected,
            &other_value,
            AtomicOrdering::SeqCst,
            AtomicOrdering::Acquire,
        )
        .err()
        .expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer")));

        let err = cmpxchg(
            &mut context,
            &pointer,
            &float_value,
            &other_value,
            AtomicOrdering::SeqCst,
            AtomicOrdering::Acquire,
        )
        .err()
        .expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("integer")));

        let err = cmpxchg(
            &mut context,
            &pointer,
            &expected,
            &wide_value,
            AtomicOrdering::SeqCst,
            AtomicOrdering::Acquire,
        )
        .err()
        .expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("same type")));

        let err = cmpxchg(
            &mut context,
            &pointer,
            &expected,
            &other_value,
            AtomicOrdering::Release,
            AtomicOrdering::Acquire,
        )
        .err();
        assert!(err.is_none());

        let err = cmpxchg(
            &mut context,
            &pointer,
            &expected,
            &other_value,
            AtomicOrdering::Monotonic,
            AtomicOrdering::SeqCst,
        )
        .err()
        .expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("ordering")));

        let err = cmpxchg(
            &mut context,
            &pointer,
            &expected,
            &other_value,
            AtomicOrdering::SeqCst,
            AtomicOrdering::Release,
        )
        .err()
        .expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("ordering")));
    }

    #[test]
    fn cmpxchg_from_operation_validates_result_and_orderings() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let ptr_ty = PointerType::get(&mut context, 0);
        let pointer = dummy_value(&mut context, &ptr_ty);
        let expected = dummy_value(&mut context, &i32_ty);
        let new_value = dummy_value(&mut context, &i32_ty);
        let success_attr = AtomicOrdering::get(&mut context, AtomicOrdering::SeqCst);
        let failure_attr = AtomicOrdering::get(&mut context, AtomicOrdering::Acquire);
        let i1_ty = context.type_i1();
        let struct_ty = StructType::get(&mut context, [i32_ty.clone(), i1_ty], false);

        let operation = context
            .operation_builder("llvm.cmpxchg")
            .operands([pointer.clone(), expected.clone(), new_value.clone()])
            .attribute("success_ordering", success_attr)
            .attribute("failure_ordering", failure_attr.clone())
            .result_type(i32_ty)
            .build();
        let err = CmpxchgOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("struct")));

        let bad_success = context.attr_string("seq_cst");
        let operation = context
            .operation_builder("llvm.cmpxchg")
            .operands([pointer, expected, new_value])
            .attribute("success_ordering", bad_success)
            .attribute("failure_ordering", failure_attr)
            .result_type(struct_ty)
            .build();
        let err = CmpxchgOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("success_ordering")));
    }
}
