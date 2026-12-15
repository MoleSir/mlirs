use crate::{
    IntoRef, MlirResult, Ref,
    dialects::llvm::LlvmDialectError,
    ir::{Block, Context, IntegerType, Op, Operation, OperationBuilderOptions, Value},
};

// ====================================================================================== //
//               Select Op
// ====================================================================================== //

pub struct SelectOp {
    pub operation: Ref<Operation>,
}

impl SelectOp {
    pub const NAME: &'static str = "llvm.select";

    pub fn condition(&self) -> Ref<Value> {
        self.operation.read().operands[0].clone()
    }

    pub fn true_value(&self) -> Ref<Value> {
        self.operation.read().operands[1].clone()
    }

    pub fn false_value(&self) -> Ref<Value> {
        self.operation.read().operands[2].clone()
    }

    pub fn result(&self) -> Ref<Value> {
        self.operation.read().results[0].clone()
    }
}

impl Op for SelectOp {
    type Args = (Ref<Value>, Ref<Value>, Ref<Value>);

    fn create_impl(
        context: &mut Context,
        (condition, true_value, false_value): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_i1_condition(Self::NAME, &condition)?;

        let true_ty = true_value.read().ty.clone();
        let false_ty = false_value.read().ty.clone();
        if !true_ty.read().eq(&false_ty.read()) {
            return Err(LlvmDialectError::OperandTypeMismatch {
                op: Self::NAME,
                lhs: true_ty.read().display(),
                rhs: false_ty.read().display(),
            }
            .into());
        }

        let operation = context
            .operation_builder_with(Self::NAME, options)
            .operands([condition, true_value, false_value])
            .result_type(true_ty)
            .build();

        Ok(Self { operation })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        check_operation_name(&operation, Self::NAME)?;

        let (operand_count, result_count, condition, true_value, false_value, result_ty) = {
            let op = operation.read();
            (
                op.operands.len(),
                op.results.len(),
                op.operands.first().cloned(),
                op.operands.get(1).cloned(),
                op.operands.get(2).cloned(),
                op.results.first().map(|value| value.read().ty.clone()),
            )
        };

        if operand_count != 3 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 3, actual: operand_count }.into());
        }
        if result_count != 1 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 1, actual: result_count }.into());
        }

        let condition = condition.expect("operand count checked");
        check_i1_condition(Self::NAME, &condition)?;

        let true_value = true_value.expect("operand count checked");
        let false_value = false_value.expect("operand count checked");
        let true_ty = true_value.read().ty.clone();
        let false_ty = false_value.read().ty.clone();
        if !true_ty.read().eq(&false_ty.read()) {
            return Err(LlvmDialectError::OperandTypeMismatch {
                op: Self::NAME,
                lhs: true_ty.read().display(),
                rhs: false_ty.read().display(),
            }
            .into());
        }

        let result_ty = result_ty.expect("result count checked");
        if !result_ty.read().eq(&true_ty.read()) {
            return Err(LlvmDialectError::ResultTypeMismatch {
                op: Self::NAME,
                expected: true_ty.read().display(),
                actual: result_ty.read().display(),
            }
            .into());
        }

        Ok(Self { operation })
    }
}

pub fn select(
    context: &mut Context,
    condition: impl IntoRef<Value>,
    true_value: impl IntoRef<Value>,
    false_value: impl IntoRef<Value>,
) -> MlirResult<Ref<Value>> {
    let condition = condition.into_ref();
    let true_value = true_value.into_ref();
    let false_value = false_value.into_ref();
    Ok(<SelectOp as Op>::create(context, (condition, true_value, false_value), ())?.result())
}

// ====================================================================================== //
//               Br Op
// ====================================================================================== //

pub struct BrOp {
    pub operation: Ref<Operation>,
}

impl BrOp {
    pub const NAME: &'static str = "llvm.br";

    pub fn dest(&self) -> Ref<Block> {
        self.operation.read().successors[0].clone()
    }

    pub fn operands(&self) -> Vec<Ref<Value>> {
        self.operation.read().operands.clone()
    }
}

impl Op for BrOp {
    type Args = (Ref<Block>, Vec<Ref<Value>>);

    fn create_impl(
        context: &mut Context,
        (dest, operands): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        Self::check_block_operands(Self::NAME, &dest, &operands)?;

        let operation = context.operation_builder_with(Self::NAME, options).operands(operands).successor(dest).build();

        Ok(Self { operation })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        check_operation_name(&operation, Self::NAME)?;

        let (successor_count, result_count, successors, operands) = {
            let op = operation.read();
            (op.successors.len(), op.results.len(), op.successors.clone(), op.operands.clone())
        };

        if successor_count != 1 {
            return Err(
                LlvmDialectError::SuccessorCount { op: Self::NAME, expected: 1, actual: successor_count }.into()
            );
        }
        if result_count != 0 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 0, actual: result_count }.into());
        }

        let dest = successors.into_iter().next().expect("successor count checked");
        Self::check_block_operands(Self::NAME, &dest, &operands)?;

        Ok(Self { operation })
    }
}

pub fn br<I>(context: &mut Context, dest: impl IntoRef<Block>, operands: I) -> MlirResult<BrOp>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let operands = operands.into_iter().map(|value| value.into_ref()).collect();
    <BrOp as Op>::create(context, (dest.into_ref(), operands), ())
}

impl BrOp {
    /// 检查 branch 传入的 operands 数量和类型是否匹配目标 block 的参数
    fn check_block_operands(op_name: &'static str, dest: &Ref<Block>, operands: &[Ref<Value>]) -> MlirResult<()> {
        let arguments = dest.read().arguments.clone();
        if operands.len() != arguments.len() {
            return Err(LlvmDialectError::BlockOperandCount {
                op: op_name,
                expected: arguments.len(),
                actual: operands.len(),
            }
            .into());
        }

        for (index, (operand, argument)) in operands.iter().zip(arguments.iter()).enumerate() {
            let operand_ty = operand.read().ty.clone();
            let argument_ty = argument.read().ty.clone();
            if !operand_ty.read().eq(&argument_ty.read()) {
                return Err(LlvmDialectError::BlockOperandTypeMismatch {
                    op: op_name,
                    index,
                    expected: argument_ty.read().display(),
                    actual: operand_ty.read().display(),
                }
                .into());
            }
        }
        Ok(())
    }
}

// ====================================================================================== //
//               Cond Br Op
// ====================================================================================== //

pub struct CondBrOp {
    pub operation: Ref<Operation>,
}

impl CondBrOp {
    pub const NAME: &'static str = "llvm.cond_br";

    pub fn condition(&self) -> Ref<Value> {
        self.operation.read().operands[0].clone()
    }

    pub fn true_dest(&self) -> Ref<Block> {
        self.operation.read().successors[0].clone()
    }

    pub fn false_dest(&self) -> Ref<Block> {
        self.operation.read().successors[1].clone()
    }
}

impl Op for CondBrOp {
    type Args = (Ref<Value>, Ref<Block>, Ref<Block>);

    fn create_impl(
        context: &mut Context,
        (condition, true_dest, false_dest): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_i1_condition(Self::NAME, &condition)?;

        let operation = context
            .operation_builder_with(Self::NAME, options)
            .operand(condition)
            .successors([true_dest, false_dest])
            .build();

        Ok(Self { operation })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        check_operation_name(&operation, Self::NAME)?;

        let (operand_count, result_count, successor_count, condition) = {
            let op = operation.read();
            (op.operands.len(), op.results.len(), op.successors.len(), op.operands.first().cloned())
        };

        if operand_count != 1 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 1, actual: operand_count }.into());
        }
        if result_count != 0 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 0, actual: result_count }.into());
        }
        if successor_count != 2 {
            return Err(
                LlvmDialectError::SuccessorCount { op: Self::NAME, expected: 2, actual: successor_count }.into()
            );
        }

        let condition = condition.expect("operand count checked");
        check_i1_condition(Self::NAME, &condition)?;

        Ok(Self { operation })
    }
}

pub fn cond_br(
    context: &mut Context,
    condition: impl IntoRef<Value>,
    true_dest: impl IntoRef<Block>,
    false_dest: impl IntoRef<Block>,
) -> MlirResult<CondBrOp> {
    <CondBrOp as Op>::create(context, (condition.into_ref(), true_dest.into_ref(), false_dest.into_ref()), ())
}

// ====================================================================================== //
//               Functions
// ====================================================================================== //

/// 检查 operation 的 name
fn check_operation_name(operation: &Ref<Operation>, expected: &'static str) -> MlirResult<()> {
    let actual = operation.read().name.clone();
    if actual != expected {
        return Err(LlvmDialectError::UnexpectedOperation { expected: expected.to_string(), actual }.into());
    }
    Ok(())
}

/// 检查条件值的类型是否是 i1
fn check_i1_condition(op_name: &'static str, condition: &Ref<Value>) -> MlirResult<()> {
    let ty = condition.read().ty.clone();
    let guard = ty.read();
    if !guard.data_ref::<IntegerType>().is_some_and(|ty| ty.bits == 1) {
        return Err(LlvmDialectError::ExpectedI1Condition { op: op_name, actual: guard.display() }.into());
    }
    Ok(())
}

// ====================================================================================== //
//               Tests
// ====================================================================================== //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MlirError, insertion_point,
        ir::{Context, Module, RegionKind, Type},
    };

    fn dummy_value(context: &mut Context, ty: &Ref<Type>) -> Ref<Value> {
        let operation = context.operation_builder("test.value").result_type(ty.clone()).build();
        operation.read().results[0].clone()
    }

    fn make_blocks(context: &mut Context, count: usize) -> Vec<Ref<Block>> {
        let mut builder = context.operation_builder("test.region");
        let region = builder.add_region(RegionKind::SSAConfig);
        let blocks = (0..count).map(|_| builder.add_block(region.clone())).collect();
        let _ = builder.build();
        blocks
    }

    fn make_block_with_arg(context: &mut Context, ty: &Ref<Type>) -> Ref<Block> {
        let mut builder = context.operation_builder("test.region");
        let region = builder.add_region(RegionKind::SSAConfig);
        let block = builder.add_block(region);
        builder.add_block_argument(block.clone(), ty.clone());
        let _ = builder.build();
        block
    }

    #[test]
    fn builds_select() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i1_ty = context.type_i1();
        let i32_ty = context.type_i32();
        let condition = dummy_value(&mut context, &i1_ty);
        let true_value = dummy_value(&mut context, &i32_ty);
        let false_value = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let result = select(&mut context, &condition, &true_value, &false_value).expect("select");
        assert_eq!(result.read().ty.read().display(), "i32");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 1);
        {
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.select");
            assert_eq!(op.operands.len(), 3);
            assert_eq!(op.results.len(), 1);
        }

        let view = SelectOp::from_operation(ops[0].clone()).expect("select view");
        assert!(view.condition() == condition);
        assert!(view.true_value() == true_value);
        assert!(view.false_value() == false_value);
        assert!(view.result() == result);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.select\""));
    }

    #[test]
    fn select_rejects_bad_types() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let bad_condition = dummy_value(&mut context, &i32_ty);
        let true_value = dummy_value(&mut context, &i32_ty);
        let false_value = dummy_value(&mut context, &f32_ty);
        insertion_point!(context, module.body.clone());

        let err = select(&mut context, &bad_condition, &true_value, &true_value).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("i1")));

        let i1_ty = context.type_i1();
        let condition = dummy_value(&mut context, &i1_ty);
        let err = select(&mut context, &condition, &true_value, &false_value).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("same type")));
    }

    #[test]
    fn builds_br_with_block_operand() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let target = make_block_with_arg(&mut context, &i32_ty);
        let value = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let branch = br(&mut context, &target, [&value]).expect("br");

        assert!(branch.dest() == target);
        assert_eq!(branch.operands().len(), 1);
        assert!(branch.operands()[0] == value);

        let ops = module.body.read().operations.clone();
        {
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.br");
            assert_eq!(op.operands.len(), 1);
            assert_eq!(op.successors.len(), 1);
            assert!(op.successors[0] == target);
            assert!(op.results.is_empty());
        }

        let view = BrOp::from_operation(ops[0].clone()).expect("br view");
        assert!(view.dest() == target);
        assert!(view.operands()[0] == value);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.br\""));
    }

    #[test]
    fn br_validates_block_operands() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let target = make_block_with_arg(&mut context, &i32_ty);
        let bad_value = dummy_value(&mut context, &f32_ty);
        insertion_point!(context, module.body.clone());

        let err = br(&mut context, &target, Vec::<Ref<Value>>::new()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("block operands")));

        let err = br(&mut context, &target, [&bad_value]).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("type mismatch")));
    }

    #[test]
    fn builds_cond_br() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i1_ty = context.type_i1();
        let condition = dummy_value(&mut context, &i1_ty);
        let blocks = make_blocks(&mut context, 2);
        let true_dest = blocks[0].clone();
        let false_dest = blocks[1].clone();
        insertion_point!(context, module.body.clone());

        let branch = cond_br(&mut context, &condition, &true_dest, &false_dest).expect("cond_br");

        let ops = module.body.read().operations.clone();
        {
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.cond_br");
            assert_eq!(op.operands.len(), 1);
            assert_eq!(op.successors.len(), 2);
            assert!(op.successors[0] == true_dest);
            assert!(op.successors[1] == false_dest);
            assert!(op.results.is_empty());
        }

        let view = CondBrOp::from_operation(ops[0].clone()).expect("cond_br view");
        assert!(view.condition() == condition);
        assert!(view.true_dest() == true_dest);
        assert!(view.false_dest() == false_dest);
        assert!(branch.operation == ops[0]);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.cond_br\""));
    }

    #[test]
    fn cond_br_validates_condition_and_successors() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let bad_condition = dummy_value(&mut context, &i32_ty);
        let blocks = make_blocks(&mut context, 2);
        insertion_point!(context, module.body.clone());

        let err = cond_br(&mut context, &bad_condition, &blocks[0], &blocks[1]).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("i1")));

        let i1_ty = context.type_i1();
        let condition = dummy_value(&mut context, &i1_ty);
        let operation =
            context.operation_builder("llvm.cond_br").operand(condition).successor(blocks[0].clone()).build();
        let err = CondBrOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("2 successors")));
    }
}
