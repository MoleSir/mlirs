use crate::{
    MlirResult, Ref,
    ir::{Context, Operation},
    rewrite::{
        PatternResult, ReplaceFuncPattern, ReplacePattern, ReplacePatternRewriter, apply_replace_patterns,
    },
};
pub mod canonicalize;
pub use canonicalize::Canonicalizer;

pub trait Pass {
    fn run(&self, context: &mut Context, operation: Ref<Operation>) -> MlirResult<()>;
}

// ============================================================================ //
//             ReplacePass
// ============================================================================ //

pub struct ReplacePass {
    pub patterns: Vec<Box<dyn ReplacePattern>>,
    pub max_rewrites: usize,
}

impl Pass for ReplacePass {
    fn run(&self, context: &mut Context, operation: Ref<Operation>) -> MlirResult<()> {
        self.apply_patterns(context, operation)
    }
}

impl ReplacePass {
    pub fn new(patterns: impl Into<Vec<Box<dyn ReplacePattern>>>, max_rewrites: usize) -> Self {
        Self { patterns: patterns.into(), max_rewrites }
    }

    pub fn add_pattern(&mut self, pattern: impl ReplacePattern + 'static) {
        self.patterns.push(Box::new(pattern));
    }

    pub fn apply_patterns(&self, context: &mut Context, operation: Ref<Operation>) -> MlirResult<()> {
        apply_replace_patterns(context, operation, &self.patterns, self.max_rewrites)
    }
}

// ============================================================================ //
//             PassManager
// ============================================================================ //

#[derive(Default)]
pub struct PassManager {
    passes: Vec<Box<dyn Pass>>,
}

impl PassManager {
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    pub fn add_pass(&mut self, pass: impl Pass + 'static) -> &mut Self {
        self.passes.push(Box::new(pass));
        self
    }

    pub fn add_replace_pattern(
        &mut self,
        pattern: impl ReplacePattern + 'static,
        max_rewrites: usize,
    ) -> &mut Self {
        let mut pass = ReplacePass::new(vec![], max_rewrites);
        pass.add_pattern(pattern);
        self.add_pass(pass)
    }

    pub fn add_replace_fn<F>(&mut self, f: F, max_rewrites: usize) -> &mut Self
    where
        F: FnMut(Ref<Operation>, &mut ReplacePatternRewriter<'_>) -> MlirResult<PatternResult> + 'static,
    {
        let pattern = ReplaceFuncPattern::new(f);
        self.add_replace_pattern(pattern, max_rewrites)
    }

    pub fn num_pass(&self) -> usize {
        self.passes.len()
    }

    pub fn run(&self, context: &mut Context, operation: Ref<Operation>) -> MlirResult<()> {
        for pass in &self.passes {
            pass.run(context, operation.clone())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Context;
    use std::sync::{Arc, Mutex};

    struct RecordPass {
        name: &'static str,
        order: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Pass for RecordPass {
        fn run(&self, _context: &mut Context, _operation: Ref<Operation>) -> MlirResult<()> {
            self.order.lock().expect("order lock").push(self.name);
            Ok(())
        }
    }

    #[test]
    fn pass_manager_runs_passes_in_order() -> MlirResult<()> {
        let mut context = Context::new();
        let operation = context.operation_builder("test.op").build();
        let order = Arc::new(Mutex::new(Vec::new()));

        let mut manager = PassManager::new();
        manager.add_pass(RecordPass { name: "first", order: order.clone() });
        manager.add_pass(RecordPass { name: "second", order: order.clone() });
        manager.run(&mut context, operation)?;

        assert_eq!(*order.lock().expect("order lock"), vec!["first", "second"]);
        Ok(())
    }
}
