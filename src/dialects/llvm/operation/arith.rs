use crate::{
    IntoRef, MlirResult, Ref,
    dialects::llvm::{
        ArrayType, FCmpPredicate, FastMathFlags, FunctionType as LlvmFunctionType, ICmpPredicate, LlvmDialectError,
        OverflowFlags, PointerType, StructType, VoidType,
    },
    ir::{
        Attribute, Context, F32Type, F64Type, FloatAttr, IntegerAttr, IntegerType, Op, Operation,
        OperationBuilderOptions, StringAttr, Type, UnitAttr, Value,
    },
};

// ====================================================================================== //
//              Constant Op
// ====================================================================================== //

pub struct ConstantOp {
    pub operation: Ref<Operation>,
}

impl ConstantOp {
    pub const NAME: &'static str = "llvm.mlir.constant";

    pub fn result(&self) -> Ref<Value> {
        self.operation.read().results[0].clone()
    }

    pub fn value(&self) -> Ref<Attribute> {
        self.operation.read().get_attr("value").expect("llvm.mlir.constant always has value")
    }

    /// 检查常量属性必须是整数或浮点，并取出它带有的类型
    fn constant_type(value: &Ref<Attribute>) -> MlirResult<Ref<Type>> {
        let attr = value.read();
        if attr.data_ref::<IntegerAttr>().is_none() && attr.data_ref::<FloatAttr>().is_none() {
            return Err(LlvmDialectError::ConstantRequiresNumericValue.into());
        }
        match attr.ty() {
            Some(ty) => Ok(ty),
            None => Err(LlvmDialectError::ConstantRequiresTypedValue.into()),
        }
    }
}

impl Op for ConstantOp {
    type Args = Ref<Attribute>;

    fn create_impl(context: &mut Context, value: Ref<Attribute>, options: OperationBuilderOptions) -> MlirResult<Self> {
        let ty = Self::constant_type(&value)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .attribute("value", value)
            .result_type(ty)
            .build();

        Ok(Self { operation })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (value, operand_count, result_count, result_ty) = {
            let op = operation.read();
            let value = op.get_attr("value")?;
            let result_ty = if op.results.len() == 1 { Some(op.results[0].read().ty.clone()) } else { None };
            (value, op.operands.len(), op.results.len(), result_ty)
        };

        if operand_count != 0 {
            return Err(LlvmDialectError::ConstantOperandCount(operand_count).into());
        }
        if result_count != 1 {
            return Err(LlvmDialectError::ConstantResultCount(result_count).into());
        }

        let value_ty = Self::constant_type(&value)?;
        if !result_ty.expect("result count checked").read().eq(&value_ty.read()) {
            return Err(LlvmDialectError::ConstantResultTypeMismatch.into());
        }

        Ok(Self { operation })
    }
}

pub fn constant_attr(context: &mut Context, value: impl IntoRef<Attribute>) -> MlirResult<Ref<Value>> {
    Ok(<ConstantOp as Op>::create(context, value.into_ref(), ())?.result())
}

pub fn constant_i64(context: &mut Context, ty: impl IntoRef<Type>, value: i64) -> MlirResult<Ref<Value>> {
    let attr = context.attr_integer(value, ty);
    constant_attr(context, attr)
}

pub fn constant_f64(context: &mut Context, ty: impl IntoRef<Type>, value: f64) -> MlirResult<Ref<Value>> {
    let attr = context.attr_float(value, ty);
    constant_attr(context, attr)
}

// ====================================================================================== //
//              Special Value Ops
// ====================================================================================== //

/// 检查 undef/poison 的结果类型不能是 void 或函数类型
fn validate_value_result(op_name: &'static str, result_ty: &Ref<Type>) -> MlirResult<()> {
    let guard = result_ty.read();
    if guard.is_type::<VoidType>() || guard.is_type::<LlvmFunctionType>() {
        return Err(LlvmDialectError::InvalidResultType { op: op_name, actual: guard.display() }.into());
    }
    Ok(())
}

/// 检查 null 的结果类型必须是 pointer
fn validate_null_result(op_name: &'static str, result_ty: &Ref<Type>) -> MlirResult<()> {
    let guard = result_ty.read();
    if !guard.is_type::<PointerType>() {
        return Err(LlvmDialectError::ExpectedPointerResult { op: op_name, actual: guard.display() }.into());
    }
    Ok(())
}

/// 检查 zero 的结果类型必须是 struct 或 array
fn validate_zero_result(op_name: &'static str, result_ty: &Ref<Type>) -> MlirResult<()> {
    let guard = result_ty.read();
    if !guard.is_type::<StructType>() && !guard.is_type::<ArrayType>() {
        return Err(LlvmDialectError::ExpectedAggregateResult { op: op_name, actual: guard.display() }.into());
    }
    Ok(())
}

macro_rules! define_special_value_op {
    ($struct_name:ident, $name:literal, $fn_name:ident, $validate:ident) => {
        pub struct $struct_name {
            pub operation: Ref<Operation>,
        }

        impl $struct_name {
            pub const NAME: &'static str = $name;

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }
        }

        impl Op for $struct_name {
            type Args = Ref<Type>;

            fn create_impl(
                context: &mut Context,
                result_ty: Self::Args,
                options: OperationBuilderOptions,
            ) -> MlirResult<Self> {
                $validate(Self::NAME, &result_ty)?;

                let operation = context
                    .operation_builder_with(Self::NAME, options)
                    .result_type(result_ty)
                    .build();

                Ok(Self { operation })
            }

            fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
                let actual = operation.read().name.clone();
                if actual != Self::NAME {
                    return Err(
                        LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into()
                    );
                }

                let (operand_count, result_count, result_ty) = {
                    let op = operation.read();
                    (
                        op.operands.len(),
                        op.results.len(),
                        op.results.first().map(|value| value.read().ty.clone()),
                    )
                };

                if operand_count != 0 {
                    return Err(
                        LlvmDialectError::OperandCount { op: Self::NAME, expected: 0, actual: operand_count }.into()
                    );
                }
                if result_count != 1 {
                    return Err(
                        LlvmDialectError::ResultCount { op: Self::NAME, expected: 1, actual: result_count }.into()
                    );
                }

                let result_ty = result_ty.expect("result count checked");
                $validate(Self::NAME, &result_ty)?;

                Ok(Self { operation })
            }
        }

        pub fn $fn_name(context: &mut Context, result_ty: impl IntoRef<Type>) -> MlirResult<Ref<Value>> {
            Ok(<$struct_name as Op>::create(context, result_ty.into_ref(), ())?.result())
        }
    };
}

define_special_value_op!(UndefOp, "llvm.mlir.undef", undef, validate_value_result);
define_special_value_op!(PoisonOp, "llvm.mlir.poison", poison, validate_value_result);
define_special_value_op!(NullOp, "llvm.mlir.null", null, validate_null_result);
define_special_value_op!(ZeroOp, "llvm.mlir.zero", zero, validate_zero_result);

// ====================================================================================== //
//               Arithmetic Helpers
// ====================================================================================== //

#[derive(Clone, Copy)]
enum ArithKind {
    Integer,
    Float,
}

/// 检查 operation 的 name
fn check_operation_name(operation: &Ref<Operation>, expected: &'static str) -> MlirResult<()> {
    let actual = operation.read().name.clone();
    if actual != expected {
        return Err(LlvmDialectError::UnexpectedOperation { expected: expected.to_string(), actual }.into());
    }
    Ok(())
}

/// 某个 op 要求 ty 是指定类别（Integer 或 Float）
fn check_operand_kind(op_name: &'static str, ty: &Ref<Type>, kind: ArithKind) -> MlirResult<()> {
    let guard = ty.read();
    match kind {
        ArithKind::Integer => {
            if guard.data_ref::<IntegerType>().is_none() {
                return Err(LlvmDialectError::ExpectedIntegerType { op: op_name, actual: guard.display() }.into());
            }
        }
        ArithKind::Float => {
            if guard.data_ref::<F32Type>().is_none() && guard.data_ref::<F64Type>().is_none() {
                return Err(LlvmDialectError::ExpectedFloatType { op: op_name, actual: guard.display() }.into());
            }
        }
    }
    Ok(())
}

/// 检查 binary 操作的类型，先用 check_operand_kind 检查 lhs，再匹配 rhs
fn check_binary_operand_types(
    op_name: &'static str,
    lhs_ty: &Ref<Type>,
    rhs_ty: &Ref<Type>,
    kind: ArithKind,
) -> MlirResult<()> {
    check_operand_kind(op_name, lhs_ty, kind)?;
    if !lhs_ty.read().eq(&rhs_ty.read()) {
        return Err(LlvmDialectError::OperandTypeMismatch {
            op: op_name,
            lhs: lhs_ty.read().display(),
            rhs: rhs_ty.read().display(),
        }
        .into());
    }
    Ok(())
}

/// 调用 check_binary_operand_types 检查，成功返回 lhs
fn binary_operand_type(
    op_name: &'static str,
    lhs: &Ref<Value>,
    rhs: &Ref<Value>,
    kind: ArithKind,
) -> MlirResult<Ref<Type>> {
    let lhs_ty = lhs.read().ty.clone();
    let rhs_ty = rhs.read().ty.clone();
    check_binary_operand_types(op_name, &lhs_ty, &rhs_ty, kind)?;
    Ok(lhs_ty)
}

/// 检查 operation 名和二元形状（2 operands / 1 result），返回它们的类型
fn operation_binary_types(
    operation: &Ref<Operation>,
    op_name: &'static str,
) -> MlirResult<(Ref<Type>, Ref<Type>, Ref<Type>)> {
    check_operation_name(operation, op_name)?;

    let (operand_count, result_count, lhs_ty, rhs_ty, result_ty) = {
        let op = operation.read();
        (
            op.operands.len(),
            op.results.len(),
            op.operands.first().map(|value| value.read().ty.clone()),
            op.operands.get(1).map(|value| value.read().ty.clone()),
            op.results.first().map(|value| value.read().ty.clone()),
        )
    };

    if operand_count != 2 {
        return Err(LlvmDialectError::OperandCount { op: op_name, expected: 2, actual: operand_count }.into());
    }
    if result_count != 1 {
        return Err(LlvmDialectError::ResultCount { op: op_name, expected: 1, actual: result_count }.into());
    }

    Ok((
        lhs_ty.expect("operand count checked"),
        rhs_ty.expect("operand count checked"),
        result_ty.expect("result count checked"),
    ))
}

/// 校验二元算术 op：两个操作数类型一致，result 类型与操作数一致
fn validate_binary_operation(operation: &Ref<Operation>, op_name: &'static str, kind: ArithKind) -> MlirResult<()> {
    let (lhs_ty, rhs_ty, result_ty) = operation_binary_types(operation, op_name)?;
    check_binary_operand_types(op_name, &lhs_ty, &rhs_ty, kind)?;
    if !lhs_ty.read().eq(&result_ty.read()) {
        return Err(LlvmDialectError::ResultTypeMismatch {
            op: op_name,
            expected: lhs_ty.read().display(),
            actual: result_ty.read().display(),
        }
        .into());
    }
    Ok(())
}

/// 校验比较 op：两个操作数类型一致，result 类型必须是 i1
fn validate_compare_operation(operation: &Ref<Operation>, op_name: &'static str, kind: ArithKind) -> MlirResult<()> {
    let (lhs_ty, rhs_ty, result_ty) = operation_binary_types(operation, op_name)?;
    check_binary_operand_types(op_name, &lhs_ty, &rhs_ty, kind)?;

    let result_guard = result_ty.read();
    if !result_guard.data_ref::<IntegerType>().is_some_and(|ty| ty.bits == 1) {
        return Err(LlvmDialectError::ResultTypeMismatch {
            op: op_name,
            expected: "i1".to_string(),
            actual: result_guard.display(),
        }
        .into());
    }
    Ok(())
}

/// 检查一元 op 的 operand 类型并返回该类型
fn unary_operand_type(op_name: &'static str, operand: &Ref<Value>, kind: ArithKind) -> MlirResult<Ref<Type>> {
    let ty = operand.read().ty.clone();
    check_operand_kind(op_name, &ty, kind)?;
    Ok(ty)
}

/// 校验一元 op：1 operand / 1 result，类型合法且 result 类型与 operand 一致
fn validate_unary_operation(operation: &Ref<Operation>, op_name: &'static str, kind: ArithKind) -> MlirResult<()> {
    check_operation_name(operation, op_name)?;

    let (operand_count, result_count, operand_ty, result_ty) = {
        let op = operation.read();
        (
            op.operands.len(),
            op.results.len(),
            op.operands.first().map(|value| value.read().ty.clone()),
            op.results.first().map(|value| value.read().ty.clone()),
        )
    };

    if operand_count != 1 {
        return Err(LlvmDialectError::OperandCount { op: op_name, expected: 1, actual: operand_count }.into());
    }
    if result_count != 1 {
        return Err(LlvmDialectError::ResultCount { op: op_name, expected: 1, actual: result_count }.into());
    }

    let operand_ty = operand_ty.expect("operand count checked");
    let result_ty = result_ty.expect("result count checked");
    check_operand_kind(op_name, &operand_ty, kind)?;
    if !operand_ty.read().eq(&result_ty.read()) {
        return Err(LlvmDialectError::ResultTypeMismatch {
            op: op_name,
            expected: operand_ty.read().display(),
            actual: result_ty.read().display(),
        }
        .into());
    }
    Ok(())
}

/// 读取 operation 的可选属性，不存在返回 None
fn operation_attribute(operation: &Ref<Operation>, name: &str) -> Option<Ref<Attribute>> {
    operation.read().attributes.get(name).cloned()
}

/// 检查 overflowFlags 属性存在时必须是 OverflowFlags 类型
fn validate_overflow_flags(operation: &Ref<Operation>, op_name: &'static str) -> MlirResult<()> {
    let Some(attr) = operation_attribute(operation, "overflowFlags") else {
        return Ok(());
    };
    let guard = attr.read();
    if guard.data_ref::<OverflowFlags>().is_none() {
        return Err(LlvmDialectError::InvalidAttribute { op: op_name, attribute: "overflowFlags" }.into());
    }
    Ok(())
}

/// 读取 overflowFlags，不存在时返回 NONE
fn read_overflow_flags(operation: &Ref<Operation>) -> OverflowFlags {
    let Some(attr) = operation_attribute(operation, "overflowFlags") else {
        return OverflowFlags::NONE;
    };
    let guard = attr.read();
    guard.data_ref::<OverflowFlags>().copied().expect("validated overflowFlags")
}

/// 检查 fastmathFlags 属性存在时必须是 FastMathFlags 类型
fn validate_fastmath_flags(operation: &Ref<Operation>, op_name: &'static str) -> MlirResult<()> {
    let Some(attr) = operation_attribute(operation, "fastmathFlags") else {
        return Ok(());
    };
    let guard = attr.read();
    if guard.data_ref::<FastMathFlags>().is_none() {
        return Err(LlvmDialectError::InvalidAttribute { op: op_name, attribute: "fastmathFlags" }.into());
    }
    Ok(())
}

/// 读取 fastmathFlags，不存在时返回 NONE
fn read_fastmath_flags(operation: &Ref<Operation>) -> FastMathFlags {
    let Some(attr) = operation_attribute(operation, "fastmathFlags") else {
        return FastMathFlags::NONE;
    };
    let guard = attr.read();
    guard.data_ref::<FastMathFlags>().copied().expect("validated fastmathFlags")
}

/// 检查 exact 属性存在时必须是 unit 属性
fn validate_exact(operation: &Ref<Operation>, op_name: &'static str) -> MlirResult<()> {
    let Some(attr) = operation_attribute(operation, "exact") else {
        return Ok(());
    };
    let guard = attr.read();
    if guard.data_ref::<UnitAttr>().is_none() {
        return Err(LlvmDialectError::InvalidAttribute { op: op_name, attribute: "exact" }.into());
    }
    Ok(())
}

/// 读取 exact 标志，不存在时返回 false
fn read_exact(operation: &Ref<Operation>) -> bool {
    let Some(attr) = operation_attribute(operation, "exact") else {
        return false;
    };
    let guard = attr.read();
    guard.data_ref::<UnitAttr>().is_some()
}

/// 读取字符串类型的 predicate 属性
fn predicate_string(operation: &Ref<Operation>, op_name: &'static str) -> MlirResult<String> {
    let attr = operation.read().get_attr("predicate")?;
    let guard = attr.read();
    match guard.data_ref::<StringAttr>() {
        Some(attr) => Ok(attr.value.clone()),
        None => Err(LlvmDialectError::InvalidAttribute { op: op_name, attribute: "predicate" }.into()),
    }
}

// ====================================================================================== //
//               Arithmetic Op Macros
// ====================================================================================== //

/// 生成无额外标志的整数二元 op
macro_rules! define_integer_binary_op {
    ($view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("llvm.", $mnemonic);

            pub fn lhs(&self) -> Ref<Value> {
                self.operation.read().operands[0].clone()
            }

            pub fn rhs(&self) -> Ref<Value> {
                self.operation.read().operands[1].clone()
            }

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }
        }

        impl Op for $view {
            type Args = (Ref<Value>, Ref<Value>);

            fn create_impl(
                context: &mut Context,
                (lhs, rhs): Self::Args,
                options: OperationBuilderOptions,
            ) -> MlirResult<Self> {
                let result_ty = binary_operand_type(Self::NAME, &lhs, &rhs, ArithKind::Integer)?;
                let operation = context
                    .operation_builder(Self::NAME)
                    .insert_into(options.block)
                    .location(options.location)
                    .operands([lhs, rhs])
                    .result_type(result_ty)
                    .build();
                Ok(Self { operation })
            }

            fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
                validate_binary_operation(&operation, Self::NAME, ArithKind::Integer)?;
                Ok(Self { operation })
            }
        }

        pub fn $fn(
            context: &mut Context,
            lhs: impl IntoRef<Value>,
            rhs: impl IntoRef<Value>,
        ) -> MlirResult<Ref<Value>> {
            Ok(<$view as Op>::create(context, (lhs.into_ref(), rhs.into_ref()), ())?.result())
        }
    };
}

/// 生成带 overflowFlags 的整数二元 op
macro_rules! define_overflow_binary_op {
    ($view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("llvm.", $mnemonic);

            pub fn lhs(&self) -> Ref<Value> {
                self.operation.read().operands[0].clone()
            }

            pub fn rhs(&self) -> Ref<Value> {
                self.operation.read().operands[1].clone()
            }

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }

            pub fn overflow_flags(&self) -> OverflowFlags {
                read_overflow_flags(&self.operation)
            }
        }

        impl Op for $view {
            type Args = (Ref<Value>, Ref<Value>, OverflowFlags);

            fn create_impl(
                context: &mut Context,
                (lhs, rhs, flags): Self::Args,
                options: OperationBuilderOptions,
            ) -> MlirResult<Self> {
                let result_ty = binary_operand_type(Self::NAME, &lhs, &rhs, ArithKind::Integer)?;
                let flags_attr: Option<Ref<Attribute>> =
                    if flags.is_none() { None } else { Some(OverflowFlags::get(context, flags)) };
                let mut builder = context
                    .operation_builder(Self::NAME)
                    .insert_into(options.block)
                    .location(options.location)
                    .operands([lhs, rhs])
                    .result_type(result_ty);
                if let Some(attr) = flags_attr {
                    builder = builder.attribute("overflowFlags", attr);
                }
                Ok(Self { operation: builder.build() })
            }

            fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
                validate_binary_operation(&operation, Self::NAME, ArithKind::Integer)?;
                validate_overflow_flags(&operation, Self::NAME)?;
                Ok(Self { operation })
            }
        }

        pub fn $fn(
            context: &mut Context,
            lhs: impl IntoRef<Value>,
            rhs: impl IntoRef<Value>,
            flags: OverflowFlags,
        ) -> MlirResult<Ref<Value>> {
            Ok(<$view as Op>::create(context, (lhs.into_ref(), rhs.into_ref(), flags), ())?.result())
        }
    };
}

/// 生成带 exact 标志的整数二元 op
macro_rules! define_exact_binary_op {
    ($view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("llvm.", $mnemonic);

            pub fn lhs(&self) -> Ref<Value> {
                self.operation.read().operands[0].clone()
            }

            pub fn rhs(&self) -> Ref<Value> {
                self.operation.read().operands[1].clone()
            }

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }

            pub fn exact(&self) -> bool {
                read_exact(&self.operation)
            }
        }

        impl Op for $view {
            type Args = (Ref<Value>, Ref<Value>, bool);

            fn create_impl(
                context: &mut Context,
                (lhs, rhs, exact): Self::Args,
                options: OperationBuilderOptions,
            ) -> MlirResult<Self> {
                let result_ty = binary_operand_type(Self::NAME, &lhs, &rhs, ArithKind::Integer)?;
                let exact_attr: Option<Ref<Attribute>> = if exact { Some(context.attr_unit()) } else { None };
                let mut builder = context
                    .operation_builder(Self::NAME)
                    .insert_into(options.block)
                    .location(options.location)
                    .operands([lhs, rhs])
                    .result_type(result_ty);
                if let Some(attr) = exact_attr {
                    builder = builder.attribute("exact", attr);
                }
                Ok(Self { operation: builder.build() })
            }

            fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
                validate_binary_operation(&operation, Self::NAME, ArithKind::Integer)?;
                validate_exact(&operation, Self::NAME)?;
                Ok(Self { operation })
            }
        }

        pub fn $fn(
            context: &mut Context,
            lhs: impl IntoRef<Value>,
            rhs: impl IntoRef<Value>,
            exact: bool,
        ) -> MlirResult<Ref<Value>> {
            Ok(<$view as Op>::create(context, (lhs.into_ref(), rhs.into_ref(), exact), ())?.result())
        }
    };
}

/// 生成带 fastmathFlags 的浮点二元 op
macro_rules! define_float_binary_op {
    ($view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("llvm.", $mnemonic);

            pub fn lhs(&self) -> Ref<Value> {
                self.operation.read().operands[0].clone()
            }

            pub fn rhs(&self) -> Ref<Value> {
                self.operation.read().operands[1].clone()
            }

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }

            pub fn fastmath_flags(&self) -> FastMathFlags {
                read_fastmath_flags(&self.operation)
            }
        }

        impl Op for $view {
            type Args = (Ref<Value>, Ref<Value>, FastMathFlags);

            fn create_impl(
                context: &mut Context,
                (lhs, rhs, flags): Self::Args,
                options: OperationBuilderOptions,
            ) -> MlirResult<Self> {
                let result_ty = binary_operand_type(Self::NAME, &lhs, &rhs, ArithKind::Float)?;
                let flags_attr: Option<Ref<Attribute>> =
                    if flags.is_none() { None } else { Some(FastMathFlags::get(context, flags)) };
                let mut builder = context
                    .operation_builder(Self::NAME)
                    .insert_into(options.block)
                    .location(options.location)
                    .operands([lhs, rhs])
                    .result_type(result_ty);
                if let Some(attr) = flags_attr {
                    builder = builder.attribute("fastmathFlags", attr);
                }
                Ok(Self { operation: builder.build() })
            }

            fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
                validate_binary_operation(&operation, Self::NAME, ArithKind::Float)?;
                validate_fastmath_flags(&operation, Self::NAME)?;
                Ok(Self { operation })
            }
        }

        pub fn $fn(
            context: &mut Context,
            lhs: impl IntoRef<Value>,
            rhs: impl IntoRef<Value>,
            flags: FastMathFlags,
        ) -> MlirResult<Ref<Value>> {
            Ok(<$view as Op>::create(context, (lhs.into_ref(), rhs.into_ref(), flags), ())?.result())
        }
    };
}

/// 生成带 fastmathFlags 的浮点一元 op
macro_rules! define_float_unary_op {
    ($view:ident, $mnemonic:literal, $fn:ident) => {
        pub struct $view {
            pub operation: Ref<Operation>,
        }

        impl $view {
            pub const NAME: &'static str = concat!("llvm.", $mnemonic);

            pub fn operand(&self) -> Ref<Value> {
                self.operation.read().operands[0].clone()
            }

            pub fn result(&self) -> Ref<Value> {
                self.operation.read().results[0].clone()
            }

            pub fn fastmath_flags(&self) -> FastMathFlags {
                read_fastmath_flags(&self.operation)
            }
        }

        impl Op for $view {
            type Args = (Ref<Value>, FastMathFlags);

            fn create_impl(
                context: &mut Context,
                (operand, flags): Self::Args,
                options: OperationBuilderOptions,
            ) -> MlirResult<Self> {
                let result_ty = unary_operand_type(Self::NAME, &operand, ArithKind::Float)?;
                let flags_attr: Option<Ref<Attribute>> =
                    if flags.is_none() { None } else { Some(FastMathFlags::get(context, flags)) };
                let mut builder = context
                    .operation_builder(Self::NAME)
                    .insert_into(options.block)
                    .location(options.location)
                    .operand(operand)
                    .result_type(result_ty);
                if let Some(attr) = flags_attr {
                    builder = builder.attribute("fastmathFlags", attr);
                }
                Ok(Self { operation: builder.build() })
            }

            fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
                validate_unary_operation(&operation, Self::NAME, ArithKind::Float)?;
                validate_fastmath_flags(&operation, Self::NAME)?;
                Ok(Self { operation })
            }
        }

        pub fn $fn(
            context: &mut Context,
            operand: impl IntoRef<Value>,
            flags: FastMathFlags,
        ) -> MlirResult<Ref<Value>> {
            Ok(<$view as Op>::create(context, (operand.into_ref(), flags), ())?.result())
        }
    };
}

// ====================================================================================== //
//               Integer Arithmetic Ops
// ====================================================================================== //

define_overflow_binary_op!(AddOp, "add", add);
define_overflow_binary_op!(SubOp, "sub", sub);
define_overflow_binary_op!(MulOp, "mul", mul);
define_exact_binary_op!(UDivOp, "udiv", udiv);
define_exact_binary_op!(SDivOp, "sdiv", sdiv);
define_integer_binary_op!(URemOp, "urem", urem);
define_integer_binary_op!(SRemOp, "srem", srem);
define_overflow_binary_op!(ShlOp, "shl", shl);
define_exact_binary_op!(LShrOp, "lshr", lshr);
define_exact_binary_op!(AShrOp, "ashr", ashr);
define_integer_binary_op!(AndOp, "and", and);
define_integer_binary_op!(OrOp, "or", or);
define_integer_binary_op!(XorOp, "xor", xor);

// ====================================================================================== //
//               Float Arithmetic Ops
// ====================================================================================== //

define_float_binary_op!(FAddOp, "fadd", fadd);
define_float_binary_op!(FSubOp, "fsub", fsub);
define_float_binary_op!(FMulOp, "fmul", fmul);
define_float_binary_op!(FDivOp, "fdiv", fdiv);
define_float_binary_op!(FRemOp, "frem", frem);
define_float_unary_op!(FNegOp, "fneg", fneg);

// ====================================================================================== //
//               Comparisons
// ====================================================================================== //

pub struct ICmpOp {
    pub operation: Ref<Operation>,
}

impl ICmpOp {
    pub const NAME: &'static str = "llvm.icmp";

    pub fn predicate(&self) -> ICmpPredicate {
        let value = predicate_string(&self.operation, Self::NAME).expect("validated predicate");
        ICmpPredicate::from_str(&value).expect("validated predicate")
    }

    pub fn lhs(&self) -> Ref<Value> {
        self.operation.read().operands[0].clone()
    }

    pub fn rhs(&self) -> Ref<Value> {
        self.operation.read().operands[1].clone()
    }

    pub fn result(&self) -> Ref<Value> {
        self.operation.read().results[0].clone()
    }
}

impl Op for ICmpOp {
    type Args = (ICmpPredicate, Ref<Value>, Ref<Value>);

    fn create_impl(
        context: &mut Context,
        (predicate, lhs, rhs): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let _ = binary_operand_type(Self::NAME, &lhs, &rhs, ArithKind::Integer)?;
        let predicate_attr = context.attr_string(predicate.as_str());
        let i1_ty = context.type_i1();
        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([lhs, rhs])
            .attribute("predicate", predicate_attr)
            .result_type(i1_ty)
            .build();
        Ok(Self { operation })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        validate_compare_operation(&operation, Self::NAME, ArithKind::Integer)?;
        let predicate = predicate_string(&operation, Self::NAME)?;
        if ICmpPredicate::from_str(&predicate).is_none() {
            return Err(LlvmDialectError::InvalidPredicate { op: Self::NAME, predicate }.into());
        }
        Ok(Self { operation })
    }
}

pub fn icmp(
    context: &mut Context,
    predicate: ICmpPredicate,
    lhs: impl IntoRef<Value>,
    rhs: impl IntoRef<Value>,
) -> MlirResult<Ref<Value>> {
    Ok(<ICmpOp as Op>::create(context, (predicate, lhs.into_ref(), rhs.into_ref()), ())?.result())
}

pub struct FCmpOp {
    pub operation: Ref<Operation>,
}

impl FCmpOp {
    pub const NAME: &'static str = "llvm.fcmp";

    pub fn predicate(&self) -> FCmpPredicate {
        let value = predicate_string(&self.operation, Self::NAME).expect("validated predicate");
        FCmpPredicate::from_str(&value).expect("validated predicate")
    }

    pub fn lhs(&self) -> Ref<Value> {
        self.operation.read().operands[0].clone()
    }

    pub fn rhs(&self) -> Ref<Value> {
        self.operation.read().operands[1].clone()
    }

    pub fn result(&self) -> Ref<Value> {
        self.operation.read().results[0].clone()
    }
}

impl Op for FCmpOp {
    type Args = (FCmpPredicate, Ref<Value>, Ref<Value>);

    fn create_impl(
        context: &mut Context,
        (predicate, lhs, rhs): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        let _ = binary_operand_type(Self::NAME, &lhs, &rhs, ArithKind::Float)?;
        let predicate_attr = context.attr_string(predicate.as_str());
        let i1_ty = context.type_i1();
        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operands([lhs, rhs])
            .attribute("predicate", predicate_attr)
            .result_type(i1_ty)
            .build();
        Ok(Self { operation })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        validate_compare_operation(&operation, Self::NAME, ArithKind::Float)?;
        let predicate = predicate_string(&operation, Self::NAME)?;
        if FCmpPredicate::from_str(&predicate).is_none() {
            return Err(LlvmDialectError::InvalidPredicate { op: Self::NAME, predicate }.into());
        }
        Ok(Self { operation })
    }
}

pub fn fcmp(
    context: &mut Context,
    predicate: FCmpPredicate,
    lhs: impl IntoRef<Value>,
    rhs: impl IntoRef<Value>,
) -> MlirResult<Ref<Value>> {
    Ok(<FCmpOp as Op>::create(context, (predicate, lhs.into_ref(), rhs.into_ref()), ())?.result())
}

// ====================================================================================== //
//               Tests
// ====================================================================================== //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MlirError, insertion_point,
        ir::{Context, Module},
    };

    #[test]
    fn builds_llvm_integer_constant() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        let value = constant_i64(&mut context, i32_ty, 42).expect("constant");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 1);

        {
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.mlir.constant");
            assert!(op.operands.is_empty());
            assert_eq!(op.results.len(), 1);
            assert!(op.results[0] == value);
            assert_eq!(op.attributes["value"].read().display(), "42 : i32");
            assert_eq!(value.read().ty.read().display(), "i32");
        }

        let constant = ConstantOp::from_operation(ops[0].clone()).expect("from_operation");
        assert!(constant.result() == value);
        assert_eq!(constant.value().read().display(), "42 : i32");
    }

    #[test]
    fn builds_llvm_float_constant_from_attribute() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let f32_ty = context.type_f32();
        let attr = context.attr_float(1.5, f32_ty);
        let value = constant_attr(&mut context, &attr).expect("constant");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 1);

        let op = ops[0].read();
        assert_eq!(op.name, "llvm.mlir.constant");
        assert_eq!(op.attributes["value"].read().display(), "1.5 : f32");
        assert_eq!(value.read().ty.read().display(), "f32");
    }

    #[test]
    fn prints_generic_constant_form() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let i32_ty = context.type_i32();
        constant_i64(&mut context, i32_ty, 42).expect("constant");

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.mlir.constant\"() {value = 42 : i32} : () -> i32"));
    }

    #[test]
    fn parses_generic_constant_form() {
        let mut context = Context::new();
        let module = context
            .parse_module(
                r#""builtin.module"() ({
                  ^bb0:
                    %0 = "llvm.mlir.constant"() {value = 42 : i32} : () -> i32
                }) : () -> ()"#,
            )
            .expect("parse module");

        let operation = module.body.read().operations[0].clone();
        let constant = ConstantOp::from_operation(operation).expect("from_operation");
        assert_eq!(constant.value().read().display(), "42 : i32");
        assert_eq!(constant.result().read().ty.read().display(), "i32");
    }

    #[test]
    fn rejects_non_numeric_constant() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        insertion_point!(context, module.body.clone());

        let attr = context.attr_string("not a number");
        let err = constant_attr(&mut context, attr).err().expect("should reject");

        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("integer or float")));
    }

    #[test]
    fn from_operation_rejects_other_operation() {
        let mut context = Context::new();
        let operation = context.operation_builder("test.op").build();
        let err = ConstantOp::from_operation(operation).err().expect("should reject");

        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("llvm.mlir.constant")));
    }

    #[test]
    fn from_operation_requires_value_attribute() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let operation = context.operation_builder("llvm.mlir.constant").result_type(i32_ty).build();
        let err = ConstantOp::from_operation(operation).err().expect("should reject");

        assert!(matches!(err, MlirError::AttrNotFound(name) if name == "value"));
    }

    #[test]
    fn from_operation_rejects_non_numeric_value() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let attr = context.attr_string("not a number");
        let operation =
            context.operation_builder("llvm.mlir.constant").attribute("value", attr).result_type(i32_ty).build();
        let err = ConstantOp::from_operation(operation).err().expect("should reject");

        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("integer or float")));
    }

    #[test]
    fn from_operation_checks_result_and_operand_shape() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let attr = context.attr_integer(1, i32_ty.clone());

        let no_result = context.operation_builder("llvm.mlir.constant").attribute("value", attr).build();
        let err = ConstantOp::from_operation(no_result).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("exactly one result")));

        let operand_op = context.operation_builder("test.value").result_type(i32_ty.clone()).build();
        let operand_value = operand_op.read().results[0].clone();
        let i32_ty = context.type_i32();
        let attr = context.attr_integer(1, i32_ty.clone());
        let with_operand = context
            .operation_builder("llvm.mlir.constant")
            .attribute("value", attr)
            .operand(operand_value)
            .result_type(i32_ty)
            .build();
        let err = ConstantOp::from_operation(with_operand).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("no operands")));
    }

    #[test]
    fn from_operation_rejects_result_type_mismatch() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let attr = context.attr_integer(1, i32_ty);
        let operation =
            context.operation_builder("llvm.mlir.constant").attribute("value", attr).result_type(f32_ty).build();
        let err = ConstantOp::from_operation(operation).err().expect("should reject");

        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("does not match")));
    }
}

#[cfg(test)]
mod arithmetic_tests {
    use super::*;
    use crate::{
        MlirError, insertion_point,
        ir::{Context, Module},
    };

    /// 构造一个只用于测试的、不属于任何 block 的 value
    fn dummy_value(context: &mut Context, ty: &Ref<Type>) -> Ref<Value> {
        let operation = context.operation_builder("test.value").result_type(ty.clone()).build();
        operation.read().results[0].clone()
    }

    #[test]
    fn builds_integer_arithmetic_with_overflow_flags() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let lhs = dummy_value(&mut context, &i32_ty);
        let rhs = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let sum = add(&mut context, &lhs, &rhs, OverflowFlags::NUW | OverflowFlags::NSW).expect("add");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 1);
        {
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.add");
            assert_eq!(op.attributes["overflowFlags"].read().display(), "#llvm.overflow<nuw, nsw>");
        }
        assert_eq!(sum.read().ty.read().display(), "i32");

        let view = AddOp::from_operation(ops[0].clone()).expect("add view");
        assert_eq!(view.overflow_flags(), OverflowFlags::NUW | OverflowFlags::NSW);
        assert!(view.result() == sum);
    }

    #[test]
    fn omits_empty_overflow_flags() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let lhs = dummy_value(&mut context, &i32_ty);
        let rhs = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let _ = add(&mut context, &lhs, &rhs, OverflowFlags::NONE).expect("add");

        let ops = module.body.read().operations.clone();
        let op = ops[0].read();
        assert!(!op.attributes.contains_key("overflowFlags"));
        drop(op);

        let view = AddOp::from_operation(ops[0].clone()).expect("add view");
        assert_eq!(view.overflow_flags(), OverflowFlags::NONE);
    }

    #[test]
    fn builds_exact_integer_ops() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let lhs = dummy_value(&mut context, &i32_ty);
        let rhs = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let quotient = udiv(&mut context, &lhs, &rhs, true).expect("udiv");

        let ops = module.body.read().operations.clone();
        {
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.udiv");
            assert_eq!(op.attributes["exact"].read().display(), "unit");
        }
        assert_eq!(quotient.read().ty.read().display(), "i32");

        let view = UDivOp::from_operation(ops[0].clone()).expect("udiv view");
        assert!(view.exact());
    }

    #[test]
    fn builds_shift_and_bitwise_ops() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let lhs = dummy_value(&mut context, &i32_ty);
        let rhs = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        shl(&mut context, &lhs, &rhs, OverflowFlags::NUW).expect("shl");
        lshr(&mut context, &lhs, &rhs, true).expect("lshr");
        ashr(&mut context, &lhs, &rhs, false).expect("ashr");
        and(&mut context, &lhs, &rhs).expect("and");
        or(&mut context, &lhs, &rhs).expect("or");
        xor(&mut context, &lhs, &rhs).expect("xor");

        let ops = module.body.read().operations.clone();
        let names: Vec<String> = ops.iter().map(|op| op.read().name.clone()).collect();
        assert_eq!(names, ["llvm.shl", "llvm.lshr", "llvm.ashr", "llvm.and", "llvm.or", "llvm.xor"]);

        let shl_view = ShlOp::from_operation(ops[0].clone()).expect("shl view");
        assert_eq!(shl_view.overflow_flags(), OverflowFlags::NUW);
        let lshr_view = LShrOp::from_operation(ops[1].clone()).expect("lshr view");
        assert!(lshr_view.exact());
        let ashr_view = AShrOp::from_operation(ops[2].clone()).expect("ashr view");
        assert!(!ashr_view.exact());
    }

    #[test]
    fn builds_float_ops_with_fastmath_flags() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let f32_ty = context.type_f32();
        let lhs = dummy_value(&mut context, &f32_ty);
        let rhs = dummy_value(&mut context, &f32_ty);
        insertion_point!(context, module.body.clone());

        let sum = fadd(&mut context, &lhs, &rhs, FastMathFlags::NNAN | FastMathFlags::NSZ).expect("fadd");
        let neg = fneg(&mut context, &sum, FastMathFlags::FAST).expect("fneg");

        let ops = module.body.read().operations.clone();
        {
            let fadd_op = ops[0].read();
            assert_eq!(fadd_op.name, "llvm.fadd");
            assert_eq!(fadd_op.attributes["fastmathFlags"].read().display(), "#llvm.fastmath<nnan, nsz>");
        }
        {
            let fneg_op = ops[1].read();
            assert_eq!(fneg_op.name, "llvm.fneg");
            assert_eq!(fneg_op.attributes["fastmathFlags"].read().display(), "#llvm.fastmath<fast>");
        }

        let fadd_view = FAddOp::from_operation(ops[0].clone()).expect("fadd view");
        assert_eq!(fadd_view.fastmath_flags(), FastMathFlags::NNAN | FastMathFlags::NSZ);
        let fneg_view = FNegOp::from_operation(ops[1].clone()).expect("fneg view");
        assert_eq!(fneg_view.fastmath_flags(), FastMathFlags::FAST);
        assert!(neg.read().ty.read().eq(&f32_ty.read()));
    }

    #[test]
    fn builds_integer_and_float_comparisons() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let a = dummy_value(&mut context, &i32_ty);
        let b = dummy_value(&mut context, &i32_ty);
        let x = dummy_value(&mut context, &f32_ty);
        let y = dummy_value(&mut context, &f32_ty);
        insertion_point!(context, module.body.clone());

        let icmp_result = icmp(&mut context, ICmpPredicate::Slt, &a, &b).expect("icmp");
        let fcmp_result = fcmp(&mut context, FCmpPredicate::Olt, &x, &y).expect("fcmp");

        assert_eq!(icmp_result.read().ty.read().display(), "i1");
        assert_eq!(fcmp_result.read().ty.read().display(), "i1");

        let ops = module.body.read().operations.clone();
        {
            let icmp_op = ops[0].read();
            assert_eq!(icmp_op.name, "llvm.icmp");
            assert_eq!(icmp_op.attributes["predicate"].read().display(), "\"slt\"");
        }
        {
            let fcmp_op = ops[1].read();
            assert_eq!(fcmp_op.name, "llvm.fcmp");
            assert_eq!(fcmp_op.attributes["predicate"].read().display(), "\"olt\"");
        }

        let icmp_view = ICmpOp::from_operation(ops[0].clone()).expect("icmp view");
        assert_eq!(icmp_view.predicate(), ICmpPredicate::Slt);
        let fcmp_view = FCmpOp::from_operation(ops[1].clone()).expect("fcmp view");
        assert_eq!(fcmp_view.predicate(), FCmpPredicate::Olt);
    }

    #[test]
    fn parses_generic_arithmetic_and_icmp() {
        let src = r#""builtin.module"() ({
  ^bb0(%a: i32, %b: i32):
    %0 = "llvm.add"(%a, %b) : (i32, i32) -> i32
    %1 = "llvm.icmp"(%a, %b) {predicate = "slt"} : (i32, i32) -> i1
}) : () -> ()
"#;

        let mut context = Context::new();
        let module = Module::parse(&mut context, src).expect("parse");
        let ops = module.body.read().operations.clone();

        let add_view = AddOp::from_operation(ops[0].clone()).expect("add view");
        assert_eq!(add_view.overflow_flags(), OverflowFlags::NONE);
        let icmp_view = ICmpOp::from_operation(ops[1].clone()).expect("icmp view");
        assert_eq!(icmp_view.predicate(), ICmpPredicate::Slt);
    }

    #[test]
    fn rejects_invalid_operand_types() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let f32_ty = context.type_f32();
        let lhs = dummy_value(&mut context, &f32_ty);
        let rhs = dummy_value(&mut context, &f32_ty);
        insertion_point!(context, module.body.clone());

        let err = add(&mut context, &lhs, &rhs, OverflowFlags::NONE).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("integer")));

        let i32_ty = context.type_i32();
        let a = dummy_value(&mut context, &i32_ty);
        let b = dummy_value(&mut context, &i32_ty);
        let err = fadd(&mut context, &a, &b, FastMathFlags::NONE).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("float")));
    }

    #[test]
    fn from_operation_rejects_invalid_flags_and_predicate() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let lhs = dummy_value(&mut context, &i32_ty);
        let rhs = dummy_value(&mut context, &i32_ty);
        let bad_flags = context.attr_string("not flags");
        let operation = context
            .operation_builder("llvm.add")
            .operands([lhs.clone(), rhs.clone()])
            .attribute("overflowFlags", bad_flags)
            .result_type(i32_ty.clone())
            .build();
        let err = AddOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("overflowFlags")));

        let bad_predicate = context.attr_string("bad");
        let i1_ty = context.type_i1();
        let operation = context
            .operation_builder("llvm.icmp")
            .operands([lhs, rhs])
            .attribute("predicate", bad_predicate)
            .result_type(i1_ty)
            .build();
        let err = ICmpOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("bad")));
    }
}

#[cfg(test)]
mod special_value_tests {
    use super::*;
    use crate::{
        MlirError, insertion_point,
        dialects::llvm::{ArrayType, PointerType, StructType, VoidType},
        ir::{Context, Module},
    };

    #[test]
    fn builds_special_value_ops() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let ptr_ty = PointerType::get(&mut context, 3);
        let struct_ty = StructType::get(&mut context, [&i32_ty, &f32_ty], false);
        let array_ty = ArrayType::get(&mut context, i32_ty.clone(), 4);
        insertion_point!(context, module.body.clone());

        let undef_value = undef(&mut context, i32_ty.clone()).expect("undef");
        let poison_value = poison(&mut context, f32_ty).expect("poison");
        let null_value = null(&mut context, ptr_ty).expect("null");
        let zero_value = zero(&mut context, struct_ty).expect("zero struct");
        let zero_array = zero(&mut context, array_ty).expect("zero array");

        assert_eq!(undef_value.read().ty.read().display(), "i32");
        assert_eq!(poison_value.read().ty.read().display(), "f32");
        assert_eq!(null_value.read().ty.read().display(), "!llvm.ptr<3>");
        assert_eq!(zero_value.read().ty.read().display(), "!llvm.struct<(i32, f32)>");
        assert_eq!(zero_array.read().ty.read().display(), "!llvm.array<4 x i32>");

        let ops = module.body.read().operations.clone();
        let names: Vec<String> = ops.iter().map(|op| op.read().name.clone()).collect();
        assert_eq!(
            names,
            ["llvm.mlir.undef", "llvm.mlir.poison", "llvm.mlir.null", "llvm.mlir.zero", "llvm.mlir.zero"]
        );

        let undef_view = UndefOp::from_operation(ops[0].clone()).expect("undef view");
        assert!(undef_view.result() == undef_value);
        let poison_view = PoisonOp::from_operation(ops[1].clone()).expect("poison view");
        assert!(poison_view.result() == poison_value);
        let null_view = NullOp::from_operation(ops[2].clone()).expect("null view");
        assert!(null_view.result() == null_value);
        let zero_view = ZeroOp::from_operation(ops[3].clone()).expect("zero view");
        assert!(zero_view.result() == zero_value);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.mlir.undef\""));
        assert!(rendered.contains("\"llvm.mlir.poison\""));
        assert!(rendered.contains("\"llvm.mlir.null\""));
        assert!(rendered.contains("\"llvm.mlir.zero\""));
    }

    #[test]
    fn special_value_ops_validate_shape_and_result_type() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let void_ty = VoidType::get(&mut context);
        insertion_point!(context, module.body.clone());

        let err = undef(&mut context, void_ty).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("void")));

        let err = null(&mut context, i32_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer result")));

        let err = zero(&mut context, i32_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("aggregate")));

        let value_op = context.operation_builder("test.value").result_type(i32_ty.clone()).build();
        let value = value_op.read().results[0].clone();
        let with_operand = context.operation_builder("llvm.mlir.undef").operand(value).result_type(i32_ty).build();
        let err = UndefOp::from_operation(with_operand).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("expects 0 operands")));

        let no_result = context.operation_builder("llvm.mlir.null").build();
        let err = NullOp::from_operation(no_result).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("expects 1 results")));
    }

    #[test]
    fn parses_generic_undef_and_poison() {
        let src = r#""builtin.module"() ({
  ^bb0:
    %0 = "llvm.mlir.undef"() : () -> i32
    %1 = "llvm.mlir.poison"() : () -> i32
}) : () -> ()
"#;

        let mut context = Context::new();
        let module = Module::parse(&mut context, src).expect("parse");
        let ops = module.body.read().operations.clone();

        let undef_view = UndefOp::from_operation(ops[0].clone()).expect("undef view");
        assert_eq!(undef_view.result().read().ty.read().display(), "i32");
        let poison_view = PoisonOp::from_operation(ops[1].clone()).expect("poison view");
        assert_eq!(poison_view.result().read().ty.read().display(), "i32");
    }
}
