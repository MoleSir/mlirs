use mlirs::dialects::func;
use mlirs::insertion_point;
use mlirs::ir::{Context, Module, Value};
use mlirs::{MlirResult, Ref};

#[mlirs::func_op(ctx, [i32], [i32])]
fn identity(x: Ref<Value>) -> MlirResult<Ref<Value>> {
    func::return_(&mut ctx, [x.clone()])?;
    Ok(x)
}

#[test]
fn attribute_macro_builds_func() {
    let mut ctx = Context::new();
    ctx.register_dialect(func::FuncDialect);

    let module = Module::create(&mut ctx);
    insertion_point!(ctx, module.body.clone());

    let result = identity(&mut ctx).expect("identity");
    assert_eq!(result.read().ty.read().display(), "i32");

    let operations = module.body.read().operations.clone();
    assert_eq!(operations.len(), 1);
    assert_eq!(operations[0].read().name, "func.func");
    assert_eq!(operations[0].read().attributes["sym_name"].read().display(), "\"identity\"");
}
