use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
};

use crate::{
    MlirError, MlirResult, Ref, ir::{Block, Context, Op, Operation, Value, ValueOwner},
};

use super::{PatternBenefit, PatternResult};

// ============================================================================ //
//             LoweringTarget
// ============================================================================ //

pub trait LoweringTarget {
    fn is_legal(&self, operation: Ref<Operation>) -> bool;
}

// ============================================================================ //
//             OpAdaptor
// ============================================================================ //

#[derive(Clone)]
pub struct OpAdaptor {
    operands: Vec<Ref<Value>>,
}

impl OpAdaptor {
    pub fn new(operands: Vec<Ref<Value>>) -> Self {
        Self { operands }
    }

    pub fn operands(&self) -> &[Ref<Value>] {
        &self.operands
    }

    pub fn operand(&self, index: usize) -> Option<Ref<Value>> {
        self.operands.get(index).cloned()
    }

    pub fn len(&self) -> usize {
        self.operands.len()
    }

    pub fn is_empty(&self) -> bool {
        self.operands.is_empty()
    }
}

// ============================================================================ //
//             LoweringPattern
// ============================================================================ //

pub trait LoweringPattern {
    fn benefit(&self) -> PatternBenefit {
        PatternBenefit::default()
    }

    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        adaptor: &OpAdaptor,
        rewriter: &mut LoweringPatternRewriter<'_>,
    ) -> MlirResult<PatternResult>;
}

pub trait OpLoweringPattern {
    type Op: Op;

    fn benefit(&self) -> PatternBenefit {
        PatternBenefit::default()
    }

    fn match_and_rewrite_op(
        &self,
        operation: Self::Op,
        adaptor: &OpAdaptor,
        rewriter: &mut LoweringPatternRewriter<'_>,
    ) -> MlirResult<PatternResult>;
}

impl<T: OpLoweringPattern> LoweringPattern for T {
    fn benefit(&self) -> PatternBenefit {
        OpLoweringPattern::benefit(self)
    }

    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        adaptor: &OpAdaptor,
        rewriter: &mut LoweringPatternRewriter<'_>,
    ) -> MlirResult<PatternResult> {
        let operation = match <T::Op as Op>::from_operation(operation) {
            Ok(operation) => operation,
            Err(_) => return Ok(PatternResult::NoMatch),
        };
        OpLoweringPattern:: match_and_rewrite_op(self, operation, adaptor, rewriter)
    }
}

// ============================================================================ //
//             LoweringPatternRewriter
// ============================================================================ //

struct InsertionState {
    point: Option<Ref<Block>>,
    anchor: Option<Ref<Operation>>,
}

pub struct LoweringPatternRewriter<'a> {
    context: &'a mut Context,
    value_map: HashMap<Ref<Value>, Ref<Value>>,
    replaced_ops: Vec<Ref<Operation>>,
}

impl<'a> LoweringPatternRewriter<'a> {
    pub fn new(context: &'a mut Context) -> Self {
        Self { context, value_map: HashMap::new(), replaced_ops: Vec::new() }
    }

    pub fn context(&mut self) -> &mut Context {
        self.context
    }

    pub fn resolve_value(&self, value: &Ref<Value>) -> Ref<Value> {
        let mut current = value.clone();
        let mut seen = HashSet::new();
        // 找 current = value_map[current]，直到 current 重复，或者找不到 next
        while seen.insert(current.clone()) {
            match self.value_map.get(&current) {
                Some(next) => current = next.clone(),
                None => break,
            }
        }
        current
    }

    pub fn is_mapped(&self, value: &Ref<Value>) -> bool {
        self.value_map.contains_key(value)
    }

    /// 对 operation 的每个 operand 调用 resolve_value
    pub fn adaptor(&self, operation: &Ref<Operation>) -> OpAdaptor {
        let operands = operation.read().operands.iter().map(|operand| self.resolve_value(operand)).collect();
        OpAdaptor::new(operands)
    }

    pub fn set_operands(&mut self, operation: Ref<Operation>, operands: Vec<Ref<Value>>) -> MlirResult<()> {
        // 交换 operation 的 operands 和 operands
        // 结束后，operation.operands 是输入的 operands，old_operands 是原来的 operands
        let old_operands = {
            let mut guard = operation.write();
            std::mem::replace(&mut guard.operands, operands.clone())
        };

        // 删除之前 operand 来自的 operation
        for operand in old_operands {
            operand.write().remove_used_operation(&operation);
        }
        // 增加新 operands 的 used operation
        for operand in operands {
            operand.write().add_used_operation(operation.clone());
        }

        Ok(())
    }

    /// 将 operation 的 results 中的 value 替换为 new_values
    /// 但 operation 的 results / operands 没有真的修改，只是记录下替换关系
    pub fn replace_op(&mut self, operation: Ref<Operation>, new_values: Vec<Ref<Value>>) -> MlirResult<()> {
        self.check_not_replaced(&operation)?;

        let old_values = operation.read().results.clone();
        if old_values.len() != new_values.len() {
            return Err(MlirError::Pass(format!(
                "cannot replace `{}`: expected {} values, got {}",
                operation.read().name,
                old_values.len(),
                new_values.len()
            )));
        }

        // 记录 old -> new
        for (old, new) in old_values.into_iter().zip(new_values) {
            self.value_map.insert(old, new);
        }
        // 断开 operation 对 operands 和 parent block 的连接
        Self::detach_operation(&operation);
        // 记录下这个 operation 被替换了，用不了咯！
        self.replaced_ops.push(operation);
        Ok(())
    }

    pub fn erase_op(&mut self, operation: Ref<Operation>) -> MlirResult<()> {
        self.check_not_replaced(&operation)?;

        {
            let guard = operation.read();
            for result in &guard.results {
                if !result.read().used_operations.is_empty() {
                    return Err(MlirError::Pass(format!(
                        "cannot erase `{}` because its results are still used",
                        guard.name
                    )));
                }
            }
        }

        Self::detach_operation(&operation);
        self.replaced_ops.push(operation);
        Ok(())
    }

    /// replaced_ops 是否包含 operation
    fn check_not_replaced(&self, operation: &Ref<Operation>) -> MlirResult<()> {
        if self.replaced_ops.iter().any(|replaced| replaced == operation) {
            return Err(MlirError::Pass(format!("cannot rewrite `{}` more than once", operation.read().name)));
        }
        Ok(())
    }

    fn begin_insertion_before(&mut self, operation: Ref<Operation>) -> InsertionState {
        let state = InsertionState {
            point: self.context.insertion_point.clone(),
            anchor: self.context.insertion_anchor.clone(),
        };
        self.context.set_insertion_before(operation);
        state
    }

    fn restore_insertion_point(&mut self, state: InsertionState) {
        self.context.insertion_point = state.point;
        self.context.insertion_anchor = state.anchor;
    }

    fn replace_all_uses_with(&mut self, old: Ref<Value>, new: Ref<Value>) {
        if old == new {
            return;
        }

        let users = old.read().used_operations.clone();
        for user in users {
            let replaced = {
                let mut user_guard = user.write();
                let mut replaced = false;
                for operand in &mut user_guard.operands {
                    if *operand == old {
                        *operand = new.clone();
                        replaced = true;
                    }
                }
                replaced
            };

            if replaced {
                new.write().add_used_operation(user);
            }
        }

        old.write().used_operations.clear();
    }

    /// 将记录起来的替换关系，真的调用替换
    fn finalize(&mut self) -> MlirResult<()> {
        let replacements: Vec<(Ref<Value>, Ref<Value>)> = self
            .value_map
            .keys()
            .cloned()
            .map(|old| {
                let new = self.resolve_value(&old);
                (old, new)
            })
            .collect();

        for (old, new) in replacements {
            self.replace_all_uses_with(old, new);
        }

        for operation in std::mem::take(&mut self.replaced_ops) {
            let guard = operation.read();
            for result in &guard.results {
                if !result.read().used_operations.is_empty() {
                    return Err(MlirError::Pass(format!(
                        "cannot erase `{}` because its results are still used",
                        guard.name
                    )));
                }
            }
        }

        Ok(())
    }

    /// 将 operation 对象和其 operands value 和 parent block 断开连接
    fn detach_operation(operation: &Ref<Operation>) {
        // 找到 operation 的所有 operands 以及 parent block
        let (parent, operands) = {
            let guard = operation.read();
            (guard.parent.clone(), guard.operands.clone())
        };

        // 删除所有 operand 的属于 operation 的记录
        for operand in operands {
            operand.write().remove_used_operation(operation);
        }
        if let Some(parent) = parent {
            // 删除 parent block 对 operation 的记录
            parent.write().operations.retain(|candidate| candidate != operation);
        }
        operation.write().parent = None;
    }
}

// ============================================================================ //
//             apply_partial_lowering
// ============================================================================ //

pub fn apply_partial_lowering(
    context: &mut Context,
    root: Ref<Operation>,
    target: Box<dyn LoweringTarget>,
    patterns: Vec<Box<dyn LoweringPattern>>,
) -> MlirResult<()> {
    let mut pattern_refs: Vec<&dyn LoweringPattern> = patterns
        .iter()
        .map(|pattern| pattern.as_ref())
        .filter(|pattern| !pattern.benefit().is_impossible_to_match())
        .collect();
    pattern_refs.sort_by_key(|pattern| Reverse(pattern.benefit()));

    let mut rewriter = LoweringPatternRewriter::new(context);
    const MAX_REWRITES: usize = 1024;
    let mut rewrites = 0usize;

    loop {
        let mut changed = false;

        // 对 root 内部的所有子 Operation（Operation -> regions -> blocks -> operations）
        for operation in collect_operations(root.clone()) {
            if target.is_legal(operation.clone()) {
                continue;
            }
            // operation 的所有 operands 都需要先被处理
            if !operands_ready(&operation, &*target, &rewriter) {
                continue;
            }

            // 得到这个 operation 的 adaptor（新的 values）
            let adaptor = rewriter.adaptor(&operation);
            // 插入位置更新到 这个 operation 前
            let insertion_state = rewriter.begin_insertion_before(operation.clone());
            let mut pattern_result = Ok(PatternResult::NoMatch);

            // 对所有的 pattern 调用 match_and_rewrite
            for pattern in &pattern_refs {
                match pattern.match_and_rewrite(operation.clone(), &adaptor, &mut rewriter) {
                    Ok(PatternResult::NoMatch) => continue,
                    Ok(PatternResult::Changed) => {
                        pattern_result = Ok(PatternResult::Changed);
                        break;
                    }
                    Err(err) => {
                        pattern_result = Err(err);
                        break;
                    }
                }
            }

            // 恢复插入位置
            rewriter.restore_insertion_point(insertion_state);

            if pattern_result?.is_changed() {
                changed = true;
                break;
            }
        }

        if !changed {
            break;
        }

        rewrites += 1;
        if rewrites >= MAX_REWRITES {
            return Err(MlirError::Pass(format!("lowering did not converge after {MAX_REWRITES} rewrites")));
        }
    }

    rewriter.finalize()?;

    if let Some(operation) = collect_operations(root).into_iter().find(|operation| !target.is_legal(operation.clone()))
    {
        return Err(MlirError::Pass(format!("failed to legalize operation `{}`", operation.read().name)));
    }

    Ok(())
}

// ============================================================================ //
//             Functions
// ============================================================================ //

fn collect_operations(root: Ref<Operation>) -> Vec<Ref<Operation>> {
    fn collect_block(block: Ref<Block>, operations: &mut Vec<Ref<Operation>>) {
        for operation in block.read().operations.clone() {
            let regions = operation.read().regions.clone();
            operations.push(operation);
            for region in regions {
                for block in region.read().blocks.clone() {
                    collect_block(block, &mut *operations);
                }
            }
        }
    }

    let mut operations = Vec::new();
    for region in root.read().regions.clone() {
        for block in region.read().blocks.clone() {
            collect_block(block, &mut operations);
        }
    }
    operations
}

fn operands_ready(
    operation: &Ref<Operation>,
    target: &dyn LoweringTarget,
    rewriter: &LoweringPatternRewriter<'_>,
) -> bool {
    for operand in operation.read().operands.clone() {
        let owner = operand.read().owner.clone();
        if let ValueOwner::OperationResult(producer) = owner {
            if !rewriter.is_mapped(&operand) && !target.is_legal(producer) {
                return false;
            }
        }
    }
    true
}

// ============================================================================ //
//             test
// ============================================================================ //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        dialects::{
            arith::{self, AddIOp, ArithDialect},
            memref::{self, LoadOp, MemRefDialect},
            tensor::{self, EmptyOp, ExtractOp, TensorDialect},
        },
        insertion_point,
        ir::{Module, Op, TensorType},
    };

    struct TensorToMemRefTarget;

    impl LoweringTarget for TensorToMemRefTarget {
        fn is_legal(&self, operation: Ref<Operation>) -> bool {
            let guard = operation.read();
            if guard.name.starts_with("tensor.") {
                return false;
            }
            if guard.name == "test.print" {
                return guard.operands.iter().all(|operand| !operand.read().is_type::<TensorType>());
            }
            true
        }
    }
    
    struct TensorEmptyToMemRefAlloc;

    impl OpLoweringPattern for TensorEmptyToMemRefAlloc {
        type Op = EmptyOp;

        fn match_and_rewrite_op(
            &self,
            empty: Self::Op,
            _adaptor: &OpAdaptor,
            rewriter: &mut LoweringPatternRewriter<'_>,
        ) -> MlirResult<PatternResult>
        {
            // 获取 tensor 类型
            let result_ty = empty.result.read().ty();
            let tensor_ty = result_ty.read().data_ref::<TensorType>().unwrap().clone();
            let TensorType { element: element_ty, shape } = tensor_ty;

            let allocation = memref::alloc(rewriter.context(), shape, element_ty)?;
            // TODO: 给 Op 实现 operation 函数，这样这个 replace_op 就可以用 Into<Ref<Operation>> 的接口做了
            rewriter.replace_op(empty.operation, vec![allocation])?;
            Ok(PatternResult::Changed)
        }   
    }

    struct TensorExtractToMemRefLoad;

    impl OpLoweringPattern for TensorExtractToMemRefLoad {
        type Op = ExtractOp;

        fn match_and_rewrite_op(
            &self,
            extract: ExtractOp,
            adaptor: &OpAdaptor,
            rewriter: &mut LoweringPatternRewriter<'_>,
        ) -> MlirResult<PatternResult> {
            let memref =
                adaptor.operand(0)
                .ok_or_else(|| MlirError::Pass("missing adapted memref operand".to_string()))?;
            let indices = adaptor.operands()[1..].to_vec();
            let loaded = memref::load(rewriter.context(), memref, indices)?;
            rewriter.replace_op(extract.operation, vec![loaded])?;
            Ok(PatternResult::Changed)
        }
    }

    struct TestPrintLowering;

    impl LoweringPattern for TestPrintLowering {
        fn match_and_rewrite(
            &self,
            operation: Ref<Operation>,
            adaptor: &OpAdaptor,
            rewriter: &mut LoweringPatternRewriter<'_>,
        ) -> MlirResult<PatternResult> {
            if operation.read().name != "test.print" {
                return Ok(PatternResult::NoMatch);
            }
            if adaptor.operands().iter().all(|operand| !operand.read().is_type::<TensorType>()) {
                return Ok(PatternResult::NoMatch);
            }

            rewriter.set_operands(operation, adaptor.operands().to_vec())?;
            Ok(PatternResult::Changed)
        }
    }

    struct FailingPattern;

    impl LoweringPattern for FailingPattern {
        fn match_and_rewrite(
            &self,
            _operation: Ref<Operation>,
            _adaptor: &OpAdaptor,
            _rewriter: &mut LoweringPatternRewriter<'_>,
        ) -> MlirResult<PatternResult> {
            Err(MlirError::Pass("pattern failure".to_string()))
        }
    }

    fn operation_of(value: &Ref<Value>) -> Ref<Operation> {
        match value.read().owner.clone() {
            ValueOwner::OperationResult(operation) => operation,
            ValueOwner::BlockArgument(_) => panic!("expected operation result"),
        }
    }

    fn lowering_patterns() -> Vec<Box<dyn LoweringPattern>> {
        vec![Box::new(TensorEmptyToMemRefAlloc), Box::new(TensorExtractToMemRefLoad), Box::new(TestPrintLowering)]
    }

    #[test]
    fn lowers_tensor_ops_to_memref_with_adaptor() -> MlirResult<()> {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(TensorDialect);
        context.register_dialect(MemRefDialect);

        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let index_ty = context.type_index();

        let (empty_value, empty_op, i, j, extracted, extract_op, add_op, print_op) = {
            insertion_point!(context, module.body.clone());

            let empty_value = tensor::empty(&mut context, [2, 3], i32_ty)?;
            let empty_op = operation_of(&empty_value);

            let i = arith::constant(&mut context, index_ty.clone(), 0i64)?;
            let j = arith::constant(&mut context, index_ty, 1i64)?;

            let extracted = tensor::extract(&mut context, &empty_value, [&i, &j])?;
            let extract_op = operation_of(&extracted);

            let sum = arith::addi(&mut context, &extracted, &extracted)?;
            let add_op = operation_of(&sum);

            let print_op = context
                .operation_builder("test.print")
                .insert_into(module.body.clone())
                .operand(&empty_value)
                .build();

            (empty_value, empty_op, i, j, extracted, extract_op, add_op, print_op)
        };

        apply_partial_lowering(
            &mut context,
            module.operation.clone(),
            Box::new(TensorToMemRefTarget),
            lowering_patterns(),
        )?;

        let operations = module.body.read().operations.clone();
        let names: Vec<String> = operations.iter().map(|operation| operation.read().name.clone()).collect();
        assert_eq!(
            names,
            vec!["memref.alloc", "arith.constant", "arith.constant", "memref.load", "arith.addi", "test.print"]
        );

        let alloc_op = operations[0].clone();
        let load_op = operations[3].clone();
        let addi_op = operations[4].clone();
        let print_op_after = operations[5].clone();

        let load = LoadOp::from_operation(load_op.clone())?;
        assert_eq!(load.memref.read().ty.read().display(), "memref<2x3xi32>");
        assert_eq!(load.indices.len(), 2);
        assert!(load.indices[0] == i);
        assert!(load.indices[1] == j);

        let addi = AddIOp::from_operation(addi_op.clone())?;
        assert!(addi.lhs() == load.result);
        assert!(addi.rhs() == load.result);

        assert!(print_op_after.read().operands[0] == load.memref);
        assert!(print_op_after.read().operands[0] == alloc_op.read().results[0]);
        assert_eq!(alloc_op.read().results[0].read().ty.read().display(), "memref<2x3xi32>");

        assert!(empty_op.read().parent.is_none());
        assert!(extract_op.read().parent.is_none());
        assert!(add_op.read().parent.is_some());
        assert!(print_op.read().parent.is_some());
        assert!(empty_value.read().used_operations.is_empty());
        assert!(extracted.read().used_operations.is_empty());
        assert_eq!(load.result.read().used_operations.len(), 1);
        assert!(load.result.read().used_operations[0] == addi_op);
        assert_eq!(alloc_op.read().results[0].read().used_operations.len(), 2);
        assert!(alloc_op.read().results[0].read().used_operations.contains(&load_op));
        assert!(alloc_op.read().results[0].read().used_operations.contains(&print_op_after));

        Ok(())
    }

    #[test]
    fn reports_unlegalized_operations() -> MlirResult<()> {
        let mut context = Context::new();
        context.register_dialect(TensorDialect);
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        {
            insertion_point!(context, module.body.clone());
            tensor::empty(&mut context, [2], i32_ty)?;
        }

        let err = apply_partial_lowering(
            &mut context,
            module.operation.clone(),
            Box::new(TensorToMemRefTarget),
            Vec::new(),
        )
        .expect_err("expected unlegalized op error");
        assert!(matches!(err, MlirError::Pass(message) if message.contains("tensor.empty")));
        assert!(context.insertion_point().is_none());

        Ok(())
    }

    #[test]
    fn propagates_pattern_errors_and_restores_insertion_point() -> MlirResult<()> {
        let mut context = Context::new();
        context.register_dialect(TensorDialect);
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        {
            insertion_point!(context, module.body.clone());
            tensor::empty(&mut context, [2], i32_ty)?;
        }

        let patterns: Vec<Box<dyn LoweringPattern>> = vec![Box::new(FailingPattern)];
        let err = apply_partial_lowering(
            &mut context,
            module.operation.clone(),
            Box::new(TensorToMemRefTarget),
            patterns,
        )
        .expect_err("expected pattern error");
        assert!(matches!(err, MlirError::Pass(message) if message == "pattern failure"));
        assert!(context.insertion_point().is_none());

        Ok(())
    }
}
