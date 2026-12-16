use crate::{
    IntoRef, MlirResult, Ref,
    dialects::llvm::{FunctionType as LlvmFunctionType, LlvmDialectError},
    ir::{Block, Context, Op, Operation, OperationBuilderOptions, RegionKind, Type, Value},
};

// ====================================================================================== //
//               FuncOp
// ====================================================================================== //

pub struct FuncOp {
    pub operation: Ref<Operation>,
    pub name: String,
    pub ftype: Ref<Type>,
    pub body: Ref<Block>,
}

impl FuncOp {
    pub const NAME: &'static str = "llvm.func";

    pub fn argument(&self, index: usize) -> MlirResult<Ref<Value>> {
        let total_len = self.body.read().arguments.len();
        match self.body.read().arguments.get(index).cloned() {
            Some(argument) => Ok(argument),
            None => Err(LlvmDialectError::ArgumentIndexOutOfRange(index, total_len).into()),
        }
    }

    /// 在函数体的 region 末尾追加一个新的空 block
    pub fn add_block(&self, context: &mut Context) -> Ref<Block> {
        let region = self.operation.read().get_region(0).expect("llvm.func always has region");
        let block = context.alloc_block(region.clone());
        region.write().blocks.push(block.clone());
        block
    }
}

impl Op for FuncOp {
    type Args = (String, Ref<Type>);

    fn create_impl(
        context: &mut Context,
        (name, ftype): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let params = function_params(&ftype)?;
        let sym_name = context.attr_string(name.clone());
        let function_type = context.attr_type(ftype.clone());

        let mut builder = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .attribute("sym_name", sym_name)
            .attribute("function_type", function_type);

        let region = builder.add_region(RegionKind::SSAConfig);
        let body = builder.add_block(region);

        for param in params {
            builder.add_block_argument(body.clone(), param);
        }

        Ok(Self { operation: builder.build(), name, ftype, body })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (name, ftype, operand_count, result_count) = {
            let op = operation.read();
            (
                op.get_attr_str("sym_name")?,
                op.get_attr_type("function_type")?,
                op.operands.len(),
                op.results.len(),
            )
        };

        if operand_count != 0 {
            return Err(LlvmDialectError::FunctionOperandCount(operand_count).into());
        }
        if result_count != 0 {
            return Err(LlvmDialectError::FunctionResultCount(result_count).into());
        }

        let params = function_params(&ftype)?;
        let body = operation.read().get_region(0)?.read().get_block(0)?;
        let arguments = body.read().arguments.clone();

        if arguments.len() != params.len() {
            return Err(
                LlvmDialectError::FunctionArgumentCount { expected: params.len(), actual: arguments.len() }.into()
            );
        }

        for (index, (argument, param)) in arguments.iter().zip(params.iter()).enumerate() {
            let argument_ty = argument.read().ty.clone();
            if !argument_ty.read().eq(&param.read()) {
                return Err(LlvmDialectError::FunctionArgumentTypeMismatch {
                    index,
                    expected: param.read().display(),
                    actual: argument_ty.read().display(),
                }
                .into());
            }
        }

        Ok(Self { operation, name, ftype, body })
    }
}

// ====================================================================================== //
//               Return Op
// ====================================================================================== //

pub struct ReturnOp {
    pub operation: Ref<Operation>,
    pub operands: Vec<Ref<Value>>,
}

impl ReturnOp {
    pub const NAME: &'static str = "llvm.return";
}

impl Op for ReturnOp {
    type Args = Vec<Ref<Value>>;

    fn create_impl(context: &mut Context, operands: Self::Args, options: OperationBuilderOptions) -> MlirResult<Self> {
        if operands.len() > 1 {
            return Err(LlvmDialectError::ReturnOperandCount(operands.len()).into());
        }

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands(operands.clone())
            .build();

        Ok(Self { operation, operands })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (operands, result_count) = {
            let op = operation.read();
            (op.operands.clone(), op.results.len())
        };

        if result_count != 0 {
            return Err(LlvmDialectError::ReturnResultCount(result_count).into());
        }
        if operands.len() > 1 {
            return Err(LlvmDialectError::ReturnOperandCount(operands.len()).into());
        }

        Ok(Self { operation, operands })
    }
}

// ====================================================================================== //
//               Call Op
// ====================================================================================== //

pub struct CallOp {
    pub operation: Ref<Operation>,
    pub callee: String,
    pub operands: Vec<Ref<Value>>,
    pub results: Vec<Ref<Value>>,
}

impl CallOp {
    pub const NAME: &'static str = "llvm.call";

    pub fn result(&self, index: usize) -> Option<Ref<Value>> {
        self.results.get(index).cloned()
    }

    pub fn results(&self) -> Vec<Ref<Value>> {
        self.results.clone()
    }
}

impl Op for CallOp {
    type Args = (String, Vec<Ref<Value>>, Vec<Ref<Type>>);

    fn create_impl(
        context: &mut Context,
        (callee, operands, result_types): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        if result_types.len() > 1 {
            return Err(LlvmDialectError::CallResultCount(result_types.len()).into());
        }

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

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let callee = operation.read().get_attr_symbol_ref("callee")?;
        let (operands, results) = {
            let op = operation.read();
            (op.operands.clone(), op.results.clone())
        };

        if results.len() > 1 {
            return Err(LlvmDialectError::CallResultCount(results.len()).into());
        }

        Ok(Self { operation, callee, operands, results })
    }
}

// ====================================================================================== //
//               util func
// ====================================================================================== //

pub fn func_op(context: &mut Context, name: impl Into<String>, ftype: impl IntoRef<Type>) -> MlirResult<FuncOp> {
    <FuncOp as Op>::create(context, (name.into(), ftype.into_ref()), ())
}

pub fn return_<I>(context: &mut Context, operands: I) -> MlirResult<ReturnOp>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let operands = operands.into_iter().map(|value| value.into_ref()).collect();
    <ReturnOp as Op>::create(context, operands, ())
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

fn function_params(ftype: &Ref<Type>) -> MlirResult<Vec<Ref<Type>>> {
    let guard = ftype.read();
    let function_type = guard
        .data_ref::<LlvmFunctionType>()
        .ok_or_else(|| LlvmDialectError::ExpectFunctionType(guard.display()))?;
    Ok(function_type.params.clone())
}

// ====================================================================================== //
//              test
// ====================================================================================== //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MlirError,
        dialects::llvm::VoidType,
        insertion_point,
        ir::{Context, Module, RegionKind},
    };

    fn llvm_function_type(
        context: &mut Context,
        result: &Ref<Type>,
        params: &[Ref<Type>],
        variadic: bool,
    ) -> Ref<Type> {
        LlvmFunctionType::get(context, result, params.to_vec(), variadic)
    }

    #[test]
    fn builds_llvm_function_and_return() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let ftype = llvm_function_type(&mut context, &i32_ty, &[i32_ty.clone(), i32_ty.clone()], false);

        insertion_point!(context, module.body.clone());
        let function = func_op(&mut context, "add", ftype.clone()).expect("func");

        {
            insertion_point!(context, function.body.clone());
            let args = function.body.read().arguments.clone();
            let ret = return_(&mut context, [args[0].clone()]).expect("return");
            assert!(ret.operands[0] == args[0]);

            let ops = function.body.read().operations.clone();
            assert_eq!(ops.len(), 1);
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.return");
            assert_eq!(op.operands.len(), 1);
            assert!(op.results.is_empty());
        }

        assert_eq!(function.name, "add");
        assert_eq!(function.argument(0).expect("arg").read().ty.read().display(), "i32");
        assert_eq!(function.argument(1).expect("arg").read().ty.read().display(), "i32");
        assert!(function.argument(2).is_err());

        let module_ops = module.body.read().operations.clone();
        assert_eq!(module_ops.len(), 1);

        {
            let op = module_ops[0].read();
            assert_eq!(op.name, "llvm.func");
            assert_eq!(op.attributes["sym_name"].read().display(), "\"add\"");
            assert_eq!(op.attributes["function_type"].read().display(), "!llvm.func<(i32, i32) -> i32>");
            assert!(op.results.is_empty());
        }

        let view = FuncOp::from_operation(module_ops[0].clone()).expect("func view");
        assert_eq!(view.name, "add");
        assert!(view.body == function.body);
    }

    #[test]
    fn builds_void_and_variadic_llvm_functions() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let void_ty = VoidType::get(&mut context);
        let void_ftype = llvm_function_type(&mut context, &void_ty, &[], false);
        let variadic_ftype = llvm_function_type(&mut context, &void_ty, &[i32_ty], true);

        insertion_point!(context, module.body.clone());

        let void_function = func_op(&mut context, "noop", void_ftype).expect("void func");
        assert!(void_function.body.read().arguments.is_empty());
        assert_eq!(void_function.ftype.read().display(), "!llvm.func<() -> !llvm.void>");

        {
            insertion_point!(context, void_function.body.clone());
            return_(&mut context, Vec::<Ref<Value>>::new()).expect("return");

            let ops = void_function.body.read().operations.clone();
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.return");
            assert!(op.operands.is_empty());
        }

        let variadic_function = func_op(&mut context, "variadic", variadic_ftype).expect("variadic func");
        assert_eq!(variadic_function.body.read().arguments.len(), 1);
        assert_eq!(variadic_function.ftype.read().display(), "!llvm.func<(i32, ...) -> !llvm.void>");
    }

    #[test]
    fn builds_llvm_call() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let ftype = llvm_function_type(&mut context, &i32_ty, &[i32_ty.clone()], false);

        insertion_point!(context, module.body.clone());
        let function = func_op(&mut context, "caller", ftype).expect("func");

        {
            insertion_point!(context, function.body.clone());
            let arg = function.argument(0).expect("arg");
            let call_op = call(&mut context, "callee", [arg.clone()], [i32_ty.clone()]).expect("call");

            assert_eq!(call_op.callee, "callee");
            assert!(call_op.operands[0] == arg);
            assert_eq!(call_op.results.len(), 1);
            assert_eq!(call_op.results[0].read().ty.read().display(), "i32");
            assert_eq!(call_op.operation.read().attributes["callee"].read().display(), "@callee");
        }

        let ops = function.body.read().operations.clone();
        let view = CallOp::from_operation(ops[0].clone()).expect("call view");
        assert_eq!(view.callee, "callee");
        assert_eq!(view.operands.len(), 1);
        assert_eq!(view.results().len(), 1);
    }

    #[test]
    fn parses_generic_llvm_call() {
        let src = r#""builtin.module"() ({
  ^bb0(%arg0: i32):
    %0 = "llvm.call"(%arg0) {callee = @callee} : (i32) -> i32
}) : () -> ()
"#;

        let mut context = Context::new();
        let module = Module::parse(&mut context, src).expect("parse module");
        let operation = module.body.read().operations[0].clone();
        let view = CallOp::from_operation(operation).expect("call view");

        assert_eq!(view.callee, "callee");
        assert_eq!(view.operands.len(), 1);
        assert_eq!(view.results.len(), 1);
    }

    #[test]
    fn func_op_requires_llvm_function_type() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        let err = func_op(&mut context, "bad", i32_ty).err().expect("should reject");

        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("function type")));
    }

    #[test]
    fn func_from_operation_validates_block_arguments() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let ftype = llvm_function_type(&mut context, &i32_ty, &[i32_ty.clone(), i32_ty.clone()], false);
        let sym_name = context.attr_string("bad");
        let function_type = context.attr_type(ftype);

        let mut builder = context
            .operation_builder("llvm.func")
            .attribute("sym_name", sym_name)
            .attribute("function_type", function_type);
        let region = builder.add_region(RegionKind::SSAConfig);
        let body = builder.add_block(region);
        builder.add_block_argument(body.clone(), i32_ty);
        builder.add_block_argument(body, f32_ty);
        let operation = builder.build();

        let err = FuncOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("type mismatch")));
    }

    #[test]
    fn return_op_rejects_multiple_operands() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();

        let first = context.operation_builder("test.value").result_type(i32_ty.clone()).build();
        let first_value = first.read().results[0].clone();
        let second = context.operation_builder("test.value").result_type(i32_ty).build();
        let second_value = second.read().results[0].clone();

        let operation = context.operation_builder("llvm.return").operands([first_value, second_value]).build();

        let err = ReturnOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("zero or one operand")));
    }
}
