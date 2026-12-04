use crate::{
    MlirError, MlirResult, Ref,
    ir::{Block, Context, Operation, Value},
    pass::Pass,
};
use std::{cmp::Reverse, sync::RwLock};

// ============================================================================ //
//             RewritePattern
// ============================================================================ //

pub trait RewritePattern {
    fn benefit(&self) -> PatternBenefit {
        PatternBenefit::default()
    }

    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut PatternRewriter<'_>,
    ) -> MlirResult<PatternResult>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatternResult {
    NoMatch,
    Changed,
}

impl PatternResult {
    pub fn is_changed(self) -> bool {
        matches!(self, Self::Changed)
    }
}

// ============================================================================ //
//             RewritePass
// ============================================================================ //

pub struct RewritePass {
    pub patterns: Vec<Box<dyn RewritePattern>>,
    pub max_rewrites: usize,
}

impl Pass for RewritePass {
    fn run(&self, context: &mut Context, operation: Ref<Operation>) -> MlirResult<()> {
        self.apply_patterns(context, operation)
    }
}

impl RewritePass {
    pub fn new(patterns: impl Into<Vec<Box<dyn RewritePattern>>>, max_rewrites: usize) -> Self {
        Self { patterns: patterns.into(), max_rewrites }
    }

    pub fn add_pattern(&mut self, pattern: impl RewritePattern + 'static) {
        self.patterns.push(Box::new(pattern));
    }

    pub fn apply_patterns(&self, context: &mut Context, operation: Ref<Operation>) -> MlirResult<()> {
        let mut patterns: Vec<&dyn RewritePattern> = self
            .patterns
            .iter()
            .map(|pattern| pattern.as_ref())
            .filter(|pattern| !pattern.benefit().is_impossible_to_match())
            .collect();
        patterns.sort_by_key(|pattern| Reverse(pattern.benefit()));

        if patterns.is_empty() {
            return Ok(());
        }

        for _ in 0..self.max_rewrites {
            let operations = Self::collect_operations(operation.clone());
            let mut changed = false;

            {
                let mut rewriter = PatternRewriter::new(context);
                'operations: for operation in &operations {
                    for pattern in &patterns {
                        if pattern.match_and_rewrite(operation.clone(), &mut rewriter)?.is_changed() {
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
            "pattern application did not converge after {} rewrites",
            self.max_rewrites
        )))
    }

    fn collect_operations(operation: Ref<Operation>) -> Vec<Ref<Operation>> {
        fn collect_block(block: Ref<Block>, operations: &mut Vec<Ref<Operation>>) {
            for operation in block.read().operations.clone() {
                let regions = operation.read().regions.clone();
                operations.push(operation);
                for region in regions {
                    for block in region.read().blocks.clone() {
                        collect_block(block, operations);
                    }
                }
            }
        }

        let mut operations = Vec::new();
        for region in operation.read().regions.iter().cloned() {
            for block in region.read().blocks.iter().cloned() {
                collect_block(block, &mut operations);
            }
        }
        operations
    }
}

// ============================================================================ //
//             warp func rewrite
// ============================================================================ //

pub struct FuncRewritePattern(
    RwLock<Box<dyn FnMut(Ref<Operation>, &mut PatternRewriter<'_>) -> MlirResult<PatternResult>>>,
);

impl FuncRewritePattern {
    pub fn new<F>(f: F) -> Self
    where
        F: FnMut(Ref<Operation>, &mut PatternRewriter<'_>) -> MlirResult<PatternResult> + 'static,
    {
        Self(RwLock::new(Box::new(f)))
    }
}

impl RewritePattern for FuncRewritePattern {
    fn match_and_rewrite(
        &self,
        operation: Ref<Operation>,
        rewriter: &mut PatternRewriter<'_>,
    ) -> MlirResult<PatternResult> {
        (self.0.write().expect("func used"))(operation, rewriter)
    }
}

// ============================================================================ //
//             PatternBenefit
// ============================================================================ //

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PatternBenefit {
    representation: u16,
}

impl PatternBenefit {
    pub fn new(benefit: u16) -> Self {
        Self { representation: benefit }
    }

    pub fn impossible_to_match() -> Self {
        Self::new(u16::MAX)
    }

    pub fn benefit(&self) -> u16 {
        self.representation
    }

    pub fn is_impossible_to_match(&self) -> bool {
        self.representation == u16::MAX
    }
}

impl Default for PatternBenefit {
    fn default() -> Self {
        Self::new(1)
    }
}

// ============================================================================ //
//             PatternRewriter
// ============================================================================ //

pub struct PatternRewriter<'a> {
    context: &'a mut Context,
}

impl<'a> PatternRewriter<'a> {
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
            operand.write().used_operations.retain(|user| user != &operation);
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
    };

    struct FoldAddZero;

    impl RewritePattern for FoldAddZero {
        fn match_and_rewrite(
            &self,
            operation: Ref<Operation>,
            rewriter: &mut PatternRewriter<'_>,
        ) -> MlirResult<PatternResult> {
            let add = match AddFOp::from_operation(operation.clone()) {
                Ok(add) => add,
                Err(_) => return Ok(PatternResult::NoMatch),
            };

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

            rewriter.replace_op(operation.clone(), vec![lhs])?;
            Ok(PatternResult::Changed)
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

        let patterns: Vec<Box<dyn RewritePattern>> = vec![Box::new(FoldAddZero)];
        let rewrite_pass = RewritePass::new(patterns, 1024);

        let mut manager = crate::pass::PassManager::new();
        manager.add_pass(rewrite_pass);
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
}
