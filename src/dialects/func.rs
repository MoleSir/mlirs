use crate::{
    IntoRef, MlirError, MlirResult, Ref,
    ir::{
        Block, Context, Dialect, DialectDefine, FunctionType, Op, Operation, OperationBuilderOptions, RegionKind, Type,
        Value,
    },
};

// ====================================================================================== //
//               FuncDialect
// ====================================================================================== //

pub struct FuncDialect;

impl DialectDefine for FuncDialect {
    fn namespace(&self) -> &'static str {
        "func"
    }

    fn initialize_types(&self, _dialect: Ref<Dialect>, _context: &mut Context) {}
}

// ====================================================================================== //
//               FuncOp
// ====================================================================================== //

pub struct FuncOp {
    pub name: String,
    pub ftype: Ref<Type>,
    pub body: Ref<Block>,
    pub operation: Ref<Operation>,
}

impl Op for FuncOp {
    type Args = (String, Ref<Type>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let name = operation.read().get_attr_str("sym_name")?;
        let ftype = operation.read().get_attr_type("function_type")?;
        let body = operation.read().get_region(0)?.read().get_block(0)?;
        Ok(Self { name, ftype, body, operation })
    }

    fn create_impl(
        context: &mut Context,
        (name, ftype): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let (inputs, _outputs) = {
            let ftype_guard = ftype.read();
            let f = ftype_guard
                .data_ref::<FunctionType>()
                .ok_or_else(|| FuncDialectError::ExpectFunctionType(ftype_guard.display()))
                .map_err(|e| e.to_mlir_err())?;
            (f.inputs.clone(), f.outputs.clone())
        };

        let sym_name = context.attr_string(name.clone());
        let function_type = context.attr_type(ftype.clone());
        let mut builder = context
            .operation_builder("func.func")
            .insert_into(options.block)
            .location(options.location)
            .attribute("sym_name", sym_name)
            .attribute("function_type", function_type);

        let region = builder.add_region(RegionKind::SSAConfig);
        let body = builder.add_block(region);

        for input_ty in inputs {
            builder.add_block_argument(body.clone(), input_ty);
        }

        Ok(Self { operation: builder.build(), name, ftype, body })
    }
}

impl FuncOp {
    pub fn argument(&self, index: usize) -> MlirResult<Ref<Value>> {
        let total_len = self.body.read().arguments.len();
        self.body
            .read()
            .arguments
            .get(index)
            .cloned()
            .ok_or_else(|| FuncDialectError::ArgumentIndexOutOfRange(index, total_len))
            .map_err(|e| e.to_mlir_err())
    }
}

// ====================================================================================== //
//               ReturnOp
// ====================================================================================== //

pub struct ReturnOp {
    pub results: Vec<Ref<Value>>,
    pub operation: Ref<Operation>,
}

impl Op for ReturnOp {
    type Args = Vec<Ref<Value>>;

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let results = operation.read().results.clone();
        Ok(Self { results, operation })
    }

    fn create_impl(context: &mut Context, results: Self::Args, options: OperationBuilderOptions) -> MlirResult<Self> {
        let ret_op = context
            .operation_builder("func.return")
            .insert_into(options.block)
            .location(options.location)
            .operands(results.clone())
            .build();
        Ok(Self { operation: ret_op, results })
    }
}

// ====================================================================================== //
//               CallOp
// ====================================================================================== //

pub struct CallOp {
    pub operation: Ref<Operation>,
    pub callee: String,
    pub operands: Vec<Ref<Value>>,
    pub results: Vec<Ref<Value>>,
}

impl CallOp {
    pub const NAME: &'static str = "func.call";

    pub fn result(&self, index: usize) -> Option<Ref<Value>> {
        self.results.get(index).cloned()
    }

    pub fn results(&self) -> Vec<Ref<Value>> {
        self.results.clone()
    }
}

impl Op for CallOp {
    type Args = (String, Vec<Ref<Value>>, Vec<Ref<Type>>);

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(
                FuncDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.to_mlir_err()
            );
        }

        let callee = operation.read().get_attr_symbol_ref("callee")?;

        let (operands, results) = {
            let operation = operation.read();
            (operation.operands.clone(), operation.results.clone())
        };

        Ok(Self { operation, callee, operands, results })
    }

    fn create_impl(
        context: &mut Context,
        (callee, operands, result_types): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let callee_attr = context.attr_flat_symbol_ref(callee.clone());
        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands(operands.clone())
            .attribute("callee", callee_attr)
            .result_types(result_types)
            .build();
        let results = operation.read().results.clone();

        Ok(Self { operation, callee, operands, results })
    }
}

pub fn func_op(context: &mut Context, name: impl Into<String>, ftype: impl IntoRef<Type>) -> MlirResult<FuncOp> {
    <FuncOp as Op>::create(context, (name.into(), ftype.into_ref()), ())
}

pub fn return_<I>(context: &mut Context, results: I) -> MlirResult<ReturnOp>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let results = results.into_iter().map(|value| value.into_ref()).collect();
    <ReturnOp as Op>::create(context, results, ())
}

pub fn call<O, R>(context: &mut Context, callee: impl Into<String>, operands: O, result_types: R) -> MlirResult<CallOp>
where
    O: IntoIterator,
    O::Item: IntoRef<Value>,
    R: IntoIterator,
    R::Item: IntoRef<Type>,
{
    let operands = operands.into_iter().map(|value| value.into_ref()).collect();
    let result_types = result_types.into_iter().map(|ty| ty.into_ref()).collect();
    <CallOp as Op>::create(context, (callee.into(), operands, result_types), ())
}

// ====================================================================================== //
//               Error
// ====================================================================================== //

#[derive(Debug, thiserror::Error)]
pub enum FuncDialectError {
    #[error("expected operation `{expected}`, but got `{actual}`")]
    UnexpectedOperation { expected: String, actual: String },

    #[error("expect function type, but got {0}")]
    ExpectFunctionType(String),

    #[error("func arguments out of range {0} >= {1}")]
    ArgumentIndexOutOfRange(usize, usize),
}

impl FuncDialectError {
    fn to_mlir_err(self) -> MlirError {
        MlirError::Dialect("func", self.to_string())
    }
}

impl Into<MlirError> for FuncDialectError {
    fn into(self) -> MlirError {
        MlirError::Dialect("func", self.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialects::arith::{self, ArithDialect};
    use crate::insertion_point;
    use crate::ir::{F32Type, Module};

    #[test]
    fn builds_function_and_return() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(FuncDialect);

        let module = Module::create(&mut context);
        let f32_ty = F32Type::get(&mut context);
        let ftype = FunctionType::get(&mut context, [f32_ty.clone(), f32_ty.clone()], [f32_ty]);

        let function;
        {
            insertion_point!(context, module.body.clone());
            function = func_op(&mut context, "f", ftype).expect("func");

            let body = function.body.clone();
            let args = body.read().arguments.clone();

            {
                insertion_point!(context, body.clone());
                let x = arith::addf(&mut context, args[0].clone(), args[1].clone()).expect("addf");
                let y = arith::subf(&mut context, args[0].clone(), args[1].clone()).expect("subf");
                let z = arith::mulf(&mut context, x, y).expect("mulf");
                return_(&mut context, [z.clone()]).expect("ret");

                let ops = body.read().operations.clone();
                assert_eq!(ops.len(), 4);
                let ret_op = ops[3].read();
                assert_eq!(ret_op.name, "func.return");
                assert_eq!(ret_op.operands.len(), 1);
                assert!(ret_op.operands[0] == z);
            }
        }

        assert_eq!(function.name, "f");

        let body = function.body.clone();
        let body_guard = body.read();
        assert_eq!(body_guard.arguments.len(), 2);
        assert_eq!(body_guard.arguments[0].read().ty.read().display(), "f32");
        assert_eq!(body_guard.arguments[1].read().ty.read().display(), "f32");
        drop(body_guard);

        let module_ops = module.body.read().operations.clone();
        assert_eq!(module_ops.len(), 1);
        let fop = module_ops[0].read();
        assert_eq!(fop.name, "func.func");
        assert_eq!(fop.regions.len(), 1);
        let region = fop.regions[0].clone();
        drop(fop);

        let region_guard = region.read();
        assert_eq!(region_guard.blocks.len(), 1);
        assert!(region_guard.blocks[0] == body);
        assert!(region_guard.owner == module_ops[0]);
    }

    #[test]
    fn builds_function_call() {
        let mut context = Context::new();
        context.register_dialect(ArithDialect);
        context.register_dialect(FuncDialect);

        let module = Module::create(&mut context);
        let f32_ty = F32Type::get(&mut context);
        let ftype = FunctionType::get(&mut context, [f32_ty.clone()], [f32_ty.clone()]);

        let call_op;
        {
            insertion_point!(context, module.body.clone());
            let function = func_op(&mut context, "callee", ftype).expect("func");

            {
                insertion_point!(context, function.body.clone());
                let arg = function.argument(0).expect("arg");
                call_op = call(&mut context, "callee", [arg.clone()], [f32_ty.clone()]).expect("call");

                assert_eq!(call_op.callee, "callee");
                assert!(call_op.operands[0] == arg);
                assert_eq!(call_op.results.len(), 1);
                assert_eq!(call_op.results[0].read().ty.read().display(), "f32");

                let operation = call_op.operation.read();
                assert_eq!(operation.name, "func.call");
                assert_eq!(operation.attributes["callee"].read().display(), "@callee");
                assert!(operation.operands[0] == arg);
                drop(operation);

                let view = CallOp::from_operation(call_op.operation.clone()).expect("call view");
                assert_eq!(view.callee, "callee");
                assert!(view.operands[0] == arg);
                assert!(view.results[0] == call_op.results[0]);
            }

            let text = module.dump();
            assert!(text.contains("callee = @callee"));
        }
    }

    #[test]
    fn parses_call_from_generic_form() {
        let src = r#""builtin.module"() ({
  ^bb0(%arg0: f32):
    %0 = "func.call"(%arg0) {callee = @callee} : (f32) -> f32
}) : () -> ()
"#;

        let mut context = Context::new();
        let module = Module::parse(&mut context, src).expect("parse module");
        assert_eq!(module.dump(), src);

        let operations = module.body.read().operations.clone();
        let view = CallOp::from_operation(operations[0].clone()).expect("call view");
        assert_eq!(view.callee, "callee");
        assert_eq!(view.operands.len(), 1);
        assert_eq!(view.results.len(), 1);
    }
}
