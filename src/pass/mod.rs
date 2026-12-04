use crate::{
    MlirResult, Ref,
    ir::{Context, Operation},
    pass::rewriter::{FuncRewritePattern, PatternResult, PatternRewriter, RewritePass, RewritePattern},
};
pub mod canonicalize;
pub mod rewriter;
pub use canonicalize::Canonicalizer;

pub trait Pass {
    fn run(&self, context: &mut Context, operation: Ref<Operation>) -> MlirResult<()>;
}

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

    pub fn add_rewrite(&mut self, pattern: impl RewritePattern + 'static, max_rewrites: usize) -> &mut Self {
        let mut pass = RewritePass::new(vec![], max_rewrites);
        pass.add_pattern(pattern);
        self.add_pass(pass)
    }

    pub fn add_rewrite_fn<F>(&mut self, f: F, max_rewrites: usize) -> &mut Self
    where
        F: FnMut(Ref<Operation>, &mut PatternRewriter<'_>) -> MlirResult<PatternResult> + 'static,
    {
        let pattern = FuncRewritePattern::new(f);
        self.add_rewrite(pattern, max_rewrites)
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
