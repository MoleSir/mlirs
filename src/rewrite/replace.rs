use std::{cmp::Reverse, sync::RwLock};
use crate::{
    MlirError, MlirResult, Ref, ir::{Block, Context, Op, Operation, Value},
};

use super::{PatternBenefit, PatternResult};

// ============================================================================ //
//             ReplacePattern
// ============================================================================ //

pub trait ReplacePattern {
    fn benefit(&self) -> PatternBenefit {
        PatternBenefit::default()
    }

    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut ReplacePatternRewriter<'_>,
    ) -> MlirResult<PatternResult>;
}

pub trait OpReplacePattern {
    type Op: Op;

    fn benefit(&self) -> PatternBenefit {
        PatternBenefit::default()
    }

    fn  match_and_rewrite_op(
        &self,
        operation: Self::Op,
        rewriter: &mut ReplacePatternRewriter<'_>,
    ) -> MlirResult<PatternResult>;
}

impl<T: OpReplacePattern> ReplacePattern for T {
    fn benefit(&self) -> PatternBenefit {
        OpReplacePattern::benefit(self)
    }

    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut ReplacePatternRewriter<'_>,
    ) -> MlirResult<PatternResult> {
        let operation = match <T::Op as Op>::from_operation(operation) {
            Ok(operation) => operation,
            Err(_) => return Ok(PatternResult::NoMatch),
        };
        OpReplacePattern:: match_and_rewrite_op(self, operation, rewriter)
    }
}

// ============================================================================ //
//             ReplaceFuncPattern
// ============================================================================ //

pub struct ReplaceFuncPattern(
    RwLock<Box<dyn FnMut(Ref<Operation>, &mut ReplacePatternRewriter<'_>) -> MlirResult<PatternResult>>>,
);

impl ReplaceFuncPattern {
    pub fn new<F>(f: F) -> Self
    where
        F: FnMut(Ref<Operation>, &mut ReplacePatternRewriter<'_>) -> MlirResult<PatternResult> + 'static,
    {
        Self(RwLock::new(Box::new(f)))
    }
}

impl ReplacePattern for ReplaceFuncPattern {
    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut ReplacePatternRewriter<'_>,
    ) -> MlirResult<PatternResult> {
        (self.0.write().expect("func used"))(operation, rewriter)
    }
}

// ============================================================================ //
//             ReplacePatternRewriter
// ============================================================================ //

struct InsertionState {
    point: Option<Ref<Block>>,
    anchor: Option<Ref<Operation>>,
}

pub struct ReplacePatternRewriter<'a> {
    context: &'a mut Context,
}

impl<'a> ReplacePatternRewriter<'a> {
    pub fn new(context: &'a mut Context) -> Self {
        Self { context }
    }

    pub fn context(&mut self) -> &mut Context {
        self.context
    }

    pub fn replace_all_uses_with(&mut self, old: Ref<Value>, new: Ref<Value>) {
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

    pub fn erase_op(&mut self, operation: Ref<Operation>) -> MlirResult<()> {
        {
            let operation_guard = operation.read();
            for result in &operation_guard.results {
                if !result.read().used_operations.is_empty() {
                    return Err(MlirError::Pass(format!(
                        "cannot erase `{}` because its results are still used",
                        operation_guard.name
                    )));
                }
            }
        }

        let operands = operation.read().operands.clone();
        for operand in operands {
            operand.write().remove_used_operation(&operation);
        }

        if let Some(parent) = operation.read().parent.clone() {
            parent.write().operations.retain(|candidate| candidate != &operation);
        }
        operation.write().parent = None;

        Ok(())
    }

    pub fn replace_op(&mut self, operation: Ref<Operation>, new_values: Vec<Ref<Value>>) -> MlirResult<()> {
        let old_values = operation.read().results.clone();
        if old_values.len() != new_values.len() {
            return Err(MlirError::Pass(format!(
                "cannot replace `{}`: expected {} values, got {}",
                operation.read().name,
                old_values.len(),
                new_values.len()
            )));
        }

        for (old, new) in old_values.into_iter().zip(new_values) {
            self.replace_all_uses_with(old, new);
        }

        self.erase_op(operation)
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
}

// ============================================================================ //
//             apply_replace_patterns
// ============================================================================ //

pub fn apply_replace_patterns(
    context: &mut Context,
    root: Ref<Operation>,
    patterns: &[Box<dyn ReplacePattern>],
    max_rewrites: usize,
) -> MlirResult<()> {
    let mut pattern_refs: Vec<&dyn ReplacePattern> = patterns
        .iter()
        .map(|pattern| pattern.as_ref())
        .filter(|pattern| !pattern.benefit().is_impossible_to_match())
        .collect();
    pattern_refs.sort_by_key(|pattern| Reverse(pattern.benefit()));

    if pattern_refs.is_empty() {
        return Ok(());
    }

    for _ in 0..max_rewrites {
        let operations = collect_operations(root.clone());
        let mut changed = false;

        {
            let mut rewriter = ReplacePatternRewriter::new(context);
            'operations: for operation in &operations {
                for pattern in &pattern_refs {
                    let insertion_state = rewriter.begin_insertion_before(operation.clone());
                    let result = pattern.match_and_rewrite(operation.clone(), &mut rewriter);
                    rewriter.restore_insertion_point(insertion_state);
                    if result?.is_changed() {
                        changed = true;
                        break 'operations;
                    }
                }
            }
        }

        if !changed {
            return Ok(());
        }
    }

    Err(MlirError::Pass(format!(
        "pattern application did not converge after {max_rewrites} rewrites"
    )))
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

// ============================================================================ //
//             test
// ============================================================================ //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MlirResult,
        dialects::arith::{self, AddFOp, ConstantOp, MulFOp},
        insertion_point,
        ir::{Context, F32Type, FloatAttr, Module, Op, Operation, ValueOwner},
        pass::{PassManager, ReplacePass},
    };

    struct FoldAddZero;

    impl OpReplacePattern for FoldAddZero {
        type Op = AddFOp;

        fn  match_and_rewrite_op(
            &self,
            add: AddFOp,
            rewriter: &mut ReplacePatternRewriter<'_>,
        ) -> MlirResult<PatternResult> {
            let lhs = add.lhs();
            let rhs = add.rhs();
            let rhs_operation = match rhs.read().owner.clone() {
                ValueOwner::OperationResult(operation) => operation,
                ValueOwner::BlockArgument(_) => return Ok(PatternResult::NoMatch),
            };
            let constant = match ConstantOp::from_operation(rhs_operation) {
                Ok(constant) => constant,
                Err(_) => return Ok(PatternResult::NoMatch),
            };

            let value = constant.operation.read().get_attr("value")?;
            let is_zero = value.read().data_ref::<FloatAttr>().is_some_and(|value| value.value == 0.0);
            if !is_zero {
                return Ok(PatternResult::NoMatch);
            }

            rewriter.replace_op(add.operation.clone(), vec![lhs])?;
            Ok(PatternResult::Changed)
        }
    }

    struct BuildConstant;

    impl ReplacePattern for BuildConstant {
        fn match_and_rewrite(
            &self,
            operation: Ref<Operation>,
            rewriter: &mut ReplacePatternRewriter<'_>,
        ) -> MlirResult<PatternResult> {
            if operation.read().name != "test.replace" {
                return Ok(PatternResult::NoMatch);
            }

            let f32_ty = F32Type::get(rewriter.context());
            let value = arith::constant(rewriter.context(), &f32_ty, 1.5)?;
            rewriter.replace_op(operation, vec![value])?;
            Ok(PatternResult::Changed)
        }
    }

    fn operation_of(value: &Ref<Value>) -> Ref<Operation> {
        match value.read().owner.clone() {
            ValueOwner::OperationResult(operation) => operation,
            ValueOwner::BlockArgument(_) => panic!("expected operation result"),
        }
    }

    #[test]
    fn folds_add_zero_and_maintains_use_lists() -> MlirResult<()> {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let f32_ty = F32Type::get(&mut context);

        let (zero, a, add, add_operation) = {
            insertion_point!(context, module.body.clone());

            let zero = arith::constant(&mut context, &f32_ty, 0.0)?;
            let a = arith::constant(&mut context, &f32_ty, 2.5)?;
            let add = arith::addf(&mut context, &a, &zero)?;
            let _mul = arith::mulf(&mut context, &add, &a)?;
            let add_operation = match add.read().owner.clone() {
                ValueOwner::OperationResult(operation) => operation,
                ValueOwner::BlockArgument(_) => panic!("expected operation result"),
            };

            (zero, a, add, add_operation)
        };

        let patterns: Vec<Box<dyn ReplacePattern>> = vec![Box::new(FoldAddZero)];
        let replace_pass = ReplacePass::new(patterns, 1024);

        let mut manager = PassManager::new();
        manager.add_pass(replace_pass);
        manager.run(&mut context, module.operation.clone())?;

        let operations = module.body.read().operations.clone();
        assert_eq!(operations.len(), 3);
        assert_eq!(operations[0].read().name, "arith.constant");
        assert_eq!(operations[1].read().name, "arith.constant");
        assert_eq!(operations[2].read().name, "arith.mulf");

        let mul = MulFOp::from_operation(operations[2].clone()).expect("mul");
        assert!(mul.lhs() == a);
        assert!(mul.rhs() == a);

        assert!(add_operation.read().parent.is_none());
        assert!(add.read().used_operations.is_empty());
        assert!(zero.read().used_operations.is_empty());
        assert_eq!(a.read().used_operations.len(), 1);
        assert!(a.read().used_operations[0] == operations[2]);

        Ok(())
    }

    #[test]
    fn inserts_new_op_before_matched_op() -> MlirResult<()> {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let f32_ty = F32Type::get(&mut context);

        let (replaced_op, trailing) = {
            insertion_point!(context, module.body.clone());

            let replaced_op = context
                .operation_builder("test.replace")
                .insert_into(module.body.clone())
                .result_type(f32_ty.clone())
                .build();
            let trailing = arith::constant(&mut context, &f32_ty, 2.0)?;

            (replaced_op, trailing)
        };

        let patterns: Vec<Box<dyn ReplacePattern>> = vec![Box::new(BuildConstant)];
        apply_replace_patterns(&mut context, module.operation.clone(), &patterns, 16)?;

        let operations = module.body.read().operations.clone();
        assert_eq!(operations.len(), 2);
        assert_eq!(operations[0].read().name, "arith.constant");
        assert_eq!(operations[0].read().results[0].read().ty.read().display(), "f32");
        assert!(operations[1] == operation_of(&trailing));
        assert!(replaced_op.read().parent.is_none());

        Ok(())
    }
}
