use crate::{
    IntoRef, MlirResult, Ref,
    dialects::llvm::{LlvmDialectError, PointerType},
    ir::{Attribute, Context, IntegerAttr, IntegerType, Op, Operation, OperationBuilderOptions, Type, UnitAttr, Value},
};

// ====================================================================================== //
//              Load Op
// ====================================================================================== //

pub struct LoadOp {
    pub operation: Ref<Operation>,
}

impl LoadOp {
    pub const NAME: &'static str = "llvm.load";

    pub fn pointer(&self) -> Ref<Value> {
        self.operation.read().operands[0].clone()
    }

    pub fn result(&self) -> Ref<Value> {
        self.operation.read().results[0].clone()
    }
}

impl Op for LoadOp {
    type Args = (Ref<Value>, Ref<Type>);

    fn create_impl(
        context: &mut Context,
        (pointer, result_ty): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_pointer_operand(Self::NAME, &pointer)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operand(pointer)
            .result_type(result_ty)
            .build();

        Ok(Self { operation })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (operand_count, result_count, pointer) = {
            let op = operation.read();
            (op.operands.len(), op.results.len(), op.operands.first().cloned())
        };

        if operand_count != 1 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 1, actual: operand_count }.into());
        }
        if result_count != 1 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 1, actual: result_count }.into());
        }

        check_pointer_operand(Self::NAME, &pointer.expect("operand count checked"))?;
        Ok(Self { operation })
    }
}

pub fn load(
    context: &mut Context,
    pointer: impl IntoRef<Value>,
    result_ty: impl IntoRef<Type>,
) -> MlirResult<Ref<Value>> {
    Ok(<LoadOp as Op>::create(context, (pointer.into_ref(), result_ty.into_ref()), ())?.result())
}

// ====================================================================================== //
//              Store Op
// ====================================================================================== //

pub struct StoreOp {
    pub operation: Ref<Operation>,
}

impl StoreOp {
    pub const NAME: &'static str = "llvm.store";

    pub fn value(&self) -> Ref<Value> {
        self.operation.read().operands[0].clone()
    }

    pub fn pointer(&self) -> Ref<Value> {
        self.operation.read().operands[1].clone()
    }
}

impl Op for StoreOp {
    type Args = (Ref<Value>, Ref<Value>);

    fn create_impl(
        context: &mut Context,
        (value, pointer): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_pointer_operand(Self::NAME, &pointer)?;

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .operand(value)
            .operand(pointer)
            .build();

        Ok(Self { operation })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (operand_count, result_count, pointer) = {
            let op = operation.read();
            (op.operands.len(), op.results.len(), op.operands.get(1).cloned())
        };

        if operand_count != 2 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 2, actual: operand_count }.into());
        }
        if result_count != 0 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 0, actual: result_count }.into());
        }

        check_pointer_operand(Self::NAME, &pointer.expect("operand count checked"))?;
        Ok(Self { operation })
    }
}

pub fn store(context: &mut Context, value: impl IntoRef<Value>, pointer: impl IntoRef<Value>) -> MlirResult<StoreOp> {
    <StoreOp as Op>::create(context, (value.into_ref(), pointer.into_ref()), ())
}

// ====================================================================================== //
//              Global Op
// ====================================================================================== //

/// 定义全局变量本身
pub struct GlobalOp {
    pub operation: Ref<Operation>,
}

impl GlobalOp {
    pub const NAME: &'static str = "llvm.mlir.global";

    pub fn name(&self) -> String {
        self.operation.read().get_attr_str("sym_name").expect("validated sym_name")
    }

    pub fn global_type(&self) -> Ref<Type> {
        self.operation.read().get_attr_type("global_type").expect("validated global_type")
    }

    pub fn initializer(&self) -> Option<Ref<Attribute>> {
        self.operation.read().attributes.get("initializer").cloned()
    }

    pub fn is_constant(&self) -> bool {
        match self.operation.read().attributes.get("constant").cloned() {
            // 获取 'constant' 属性，并且判断是不是 UnitAttr
            Some(attr) => attr.read().data_ref::<UnitAttr>().is_some(),
            None => false,
        }
    }

    pub fn address_space(&self) -> u32 {
        Self::read_global_addr_space(&self.operation, Self::NAME).expect("validated addr_space")
    }

    pub fn addressof(&self, context: &mut Context) -> MlirResult<Ref<Value>> {
        let ptr_ty = PointerType::get(context, self.address_space());
        addressof(context, self.name(), ptr_ty)
    }
}

impl Op for GlobalOp {
    type Args = (String, Ref<Type>, Option<Ref<Attribute>>, bool, u32);

    fn create_impl(
        context: &mut Context,
        (name, global_type, initializer, constant, addr_space): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        Self::validate_global_initializer(&global_type, initializer.as_ref())?;

        // 构造 name 和 type 的属性
        let sym_name = context.attr_string(name);
        let type_attr = context.attr_type(global_type);
        // 如果是 constant，给 attr 插入一个 Uint
        let constant_attr: Option<Ref<Attribute>> = if constant { Some(context.attr_unit()) } else { None };
        // 根据 addr space 插入 int 属性或者 None
        let addr_space_attr: Option<Ref<Attribute>> = if addr_space == 0 {
            None
        } else {
            let i32_ty = context.type_i32();
            Some(context.attr_integer(addr_space as i64, i32_ty))
        };

        let mut builder = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .attribute("sym_name", sym_name)
            .attribute("global_type", type_attr);

        // 插入 initializer、constant 和 addr_space 的属性
        if let Some(initializer) = initializer {
            builder = builder.attribute("initializer", initializer);
        }
        if let Some(attr) = constant_attr {
            builder = builder.attribute("constant", attr);
        }
        if let Some(attr) = addr_space_attr {
            builder = builder.attribute("addr_space", attr);
        }

        Ok(Self { operation: builder.build() })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (operand_count, result_count, global_type, initializer) = {
            let op = operation.read();
            let _name = op.get_attr_str("sym_name")?;
            let global_type = op.get_attr_type("global_type")?;
            let initializer = op.attributes.get("initializer").cloned();
            (op.operands.len(), op.results.len(), global_type, initializer)
        };

        if operand_count != 0 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 0, actual: operand_count }.into());
        }
        if result_count != 0 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 0, actual: result_count }.into());
        }

        Self::validate_global_initializer(&global_type, initializer.as_ref())?;
        Self::validate_global_constant(&operation, Self::NAME)?;
        let _ = Self::read_global_addr_space(&operation, Self::NAME)?;

        Ok(Self { operation })
    }
}

/// 定义全局变量本身
///
/// ## Args
/// - `name`: 全局变量的名字
/// - `global_type`: 变量的类型
/// - `initializer`: 是否有初始值，提供初始值，并且 attr 的类型必须和 global_type 一致
/// - `constant`: 是否为常量
/// - `addr_space`: 属于的地址空间
pub fn global(
    context: &mut Context,
    name: impl Into<String>,
    global_type: impl IntoRef<Type>,
    initializer: Option<Ref<Attribute>>,
    constant: bool,
    addr_space: u32,
) -> MlirResult<GlobalOp> {
    <GlobalOp as Op>::create(context, (name.into(), global_type.into_ref(), initializer, constant, addr_space), ())
}

impl GlobalOp {
    /// 检查 addr_space 属性合法并返回地址空间编号，不存在时返回 0
    fn read_global_addr_space(operation: &Ref<Operation>, op_name: &'static str) -> MlirResult<u32> {
        match operation.read().attributes.get("addr_space").cloned() {
            Some(attr) => {
                let guard = attr.read();
                let value = guard
                    .data_ref::<IntegerAttr>()
                    .map(|attr| attr.value)
                    .ok_or_else(|| LlvmDialectError::InvalidAttribute { op: op_name, attribute: "addr_space" })?;
                u32::try_from(value)
                    .map_err(|_| LlvmDialectError::InvalidAttribute { op: op_name, attribute: "addr_space" }.into())
            }
            None => Ok(0),
        }
    }

    /// 检查 global 的 initializer 是否存在且有类型，并且类型和 global_type 一致
    fn validate_global_initializer(global_type: &Ref<Type>, initializer: Option<&Ref<Attribute>>) -> MlirResult<()> {
        let Some(initializer) = initializer else {
            return Ok(());
        };
        let guard = initializer.read();
        let initializer_ty = guard.ty().ok_or(LlvmDialectError::GlobalInitializerRequiresType)?;
        if !initializer_ty.read().eq(&global_type.read()) {
            return Err(LlvmDialectError::GlobalInitializerTypeMismatch {
                expected: global_type.read().display(),
                actual: initializer_ty.read().display(),
            }
            .into());
        }
        Ok(())
    }

    /// 检查 constant 属性存在时必须是 unit
    fn validate_global_constant(operation: &Ref<Operation>, op_name: &'static str) -> MlirResult<()> {
        let Some(attr) = operation.read().attributes.get("constant").cloned() else {
            return Ok(());
        };
        if attr.read().data_ref::<UnitAttr>().is_none() {
            return Err(LlvmDialectError::InvalidAttribute { op: op_name, attribute: "constant" }.into());
        }
        Ok(())
    }
}

// ====================================================================================== //
//              AddressOf Op
// ====================================================================================== //

/// 取得这个全局变量的地址，产生一个 pointer value
pub struct AddressOfOp {
    pub operation: Ref<Operation>,
}

impl AddressOfOp {
    pub const NAME: &'static str = "llvm.mlir.addressof";

    pub fn global_name(&self) -> String {
        self.operation.read().get_attr_symbol_ref("global_name").expect("validated global_name")
    }

    pub fn result(&self) -> Ref<Value> {
        self.operation.read().results[0].clone()
    }
}

impl Op for AddressOfOp {
    type Args = (String, Ref<Type>);

    fn create_impl(
        context: &mut Context,
        (global_name, result_ty): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_pointer_result(Self::NAME, &result_ty)?;
        let global_name_attr = context.attr_flat_symbol_ref(global_name);

        let operation = context
            .operation_builder(Self::NAME)
            .insert_into(options.block)
            .location(options.location)
            .attribute("global_name", global_name_attr)
            .result_type(result_ty)
            .build();

        Ok(Self { operation })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (operand_count, result_count, result_ty) = {
            let op = operation.read();
            let _global_name = op.get_attr_symbol_ref("global_name")?;
            let result_ty = if op.results.len() == 1 { Some(op.results[0].read().ty.clone()) } else { None };
            (op.operands.len(), op.results.len(), result_ty)
        };

        if operand_count != 0 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 0, actual: operand_count }.into());
        }
        if result_count != 1 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 1, actual: result_count }.into());
        }

        check_pointer_result(Self::NAME, &result_ty.expect("result count checked"))?;
        Ok(Self { operation })
    }
}

/// - llvm.mlir.global：定义符号，0 results，返回 GlobalOp 作为定义句柄是正确的
/// - llvm.mlir.addressof：产生地址，1 result，返回 Ref<Value> 是正确的
pub fn addressof(
    context: &mut Context,
    global_name: impl Into<String>,
    result_ty: impl IntoRef<Type>,
) -> MlirResult<Ref<Value>> {
    Ok(<AddressOfOp as Op>::create(context, (global_name.into(), result_ty.into_ref()), ())?.result())
}

// ====================================================================================== //
//              Get Element Ptr
// ====================================================================================== //

pub struct GetElementPtrOp {
    pub operation: Ref<Operation>,
    pub pointer: Ref<Value>,
    pub indices: Vec<Ref<Value>>,
    pub element_type: Ref<Type>,
    pub inbounds: bool,
    pub result: Ref<Value>,
}

impl GetElementPtrOp {
    pub const NAME: &'static str = "llvm.getelementptr";

    pub fn pointer(&self) -> Ref<Value> {
        self.pointer.clone()
    }

    pub fn indices(&self) -> &[Ref<Value>] {
        &self.indices
    }

    pub fn element_type(&self) -> Ref<Type> {
        self.element_type.clone()
    }

    pub fn is_inbounds(&self) -> bool {
        self.inbounds
    }

    pub fn result(&self) -> Ref<Value> {
        self.result.clone()
    }
}

impl Op for GetElementPtrOp {
    type Args = (Ref<Value>, Vec<Ref<Value>>, Ref<Type>, bool);

    fn create_impl(
        context: &mut Context,
        (pointer, indices, element_type, inbounds): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_pointer_operand(Self::NAME, &pointer)?;
        for index in &indices {
            check_integer_operand(Self::NAME, index)?;
        }

        let pointer_ty = pointer.read().ty.clone();
        let element_attr = context.attr_type(element_type.clone());
        let inbounds_attr: Option<Ref<Attribute>> = if inbounds { Some(context.attr_unit()) } else { None };

        let mut builder = context
            .operation_builder_with(Self::NAME, options)
            .operand(pointer.clone())
            .operands(indices.clone())
            .attribute("element_type", element_attr)
            .result_type(pointer_ty);
        if let Some(inbounds_attr) = inbounds_attr {
            builder = builder.attribute("inbounds", inbounds_attr);
        }

        let operation = builder.build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, pointer, indices, element_type, inbounds, result })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (operand_count, result_count, operands, result_ty, element_type, inbounds) = {
            let op = operation.read();
            let element_type = op.get_attr_type("element_type")?;
            let inbounds = match op.attributes.get("inbounds") {
                None => false,
                Some(attr) => {
                    if attr.read().data_ref::<UnitAttr>().is_none() {
                        return Err(LlvmDialectError::InvalidAttribute { op: Self::NAME, attribute: "inbounds" }.into());
                    }
                    true
                }
            };
            let result_ty = if op.results.len() == 1 { Some(op.results[0].read().ty.clone()) } else { None };
            (op.operands.len(), op.results.len(), op.operands.clone(), result_ty, element_type, inbounds)
        };

        if operand_count == 0 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 1, actual: 0 }.into());
        }
        if result_count != 1 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 1, actual: result_count }.into());
        }

        let pointer = operands[0].clone();
        check_pointer_operand(Self::NAME, &pointer)?;

        let indices = operands[1..].to_vec();
        for index in &indices {
            check_integer_operand(Self::NAME, index)?;
        }

        let result_ty = result_ty.expect("result count checked");
        check_pointer_result(Self::NAME, &result_ty)?;

        let pointer_ty = pointer.read().ty.clone();
        if !result_ty.read().eq(&pointer_ty.read()) {
            return Err(LlvmDialectError::ResultTypeMismatch {
                op: Self::NAME,
                expected: pointer_ty.read().display(),
                actual: result_ty.read().display(),
            }
            .into());
        }

        let result = operation.read().results[0].clone();

        Ok(Self { operation, pointer, indices, element_type, inbounds, result })
    }
}

pub fn getelementptr<I>(
    context: &mut Context,
    pointer: impl IntoRef<Value>,
    indices: I,
    element_type: impl IntoRef<Type>,
    inbounds: bool,
) -> MlirResult<Ref<Value>>
where
    I: IntoIterator,
    I::Item: IntoRef<Value>,
{
    let pointer = pointer.into_ref();
    let indices = indices.into_iter().map(|i| i.into_ref()).collect();
    let element_type = element_type.into_ref();
    Ok(GetElementPtrOp::create(context, (pointer, indices, element_type, inbounds), ())?.result())
}

// ====================================================================================== //
//              Alloca
// ====================================================================================== //

pub struct AllocaOp {
    pub operation: Ref<Operation>,
    pub count: Ref<Value>,
    pub element_type: Ref<Type>,
    pub result: Ref<Value>,
}

impl AllocaOp {
    pub const NAME: &'static str = "llvm.alloca";

    pub fn count(&self) -> Ref<Value> {
        self.count.clone()
    }

    pub fn element_type(&self) -> Ref<Type> {
        self.element_type.clone()
    }

    /// Allocate ptr value
    pub fn result(&self) -> Ref<Value> {
        self.result.clone()
    }
}

impl Op for AllocaOp {
    type Args = (Ref<Value>, Ref<Type>, u32);

    fn create_impl(
        context: &mut Context,
        (count, element_type, address_space): Self::Args,
        options: OperationBuilderOptions,
    ) -> MlirResult<Self> {
        check_integer_operand(Self::NAME, &count)?;

        let result_type = PointerType::get(context, address_space);
        let element_attr = context.attr_type(element_type.clone());

        let operation = context
            .operation_builder_with(Self::NAME, options)
            .operand(count.clone())
            .attribute("element_type", element_attr)
            .result_type(result_type.clone())
            .build();
        let result = operation.read().results[0].clone();

        Ok(Self { operation, count, element_type, result })
    }

    fn from_operation(operation: Ref<Operation>) -> MlirResult<Self> {
        let actual = operation.read().name.clone();
        if actual != Self::NAME {
            return Err(LlvmDialectError::UnexpectedOperation { expected: Self::NAME.to_string(), actual }.into());
        }

        let (operand_count, result_count, count, result_ty, element_type) = {
            let op = operation.read();
            let element_type = op.get_attr_type("element_type")?;
            let count = op.operands.first().cloned();
            let result_ty = if op.results.len() == 1 { Some(op.results[0].read().ty.clone()) } else { None };
            (op.operands.len(), op.results.len(), count, result_ty, element_type)
        };

        if operand_count != 1 {
            return Err(LlvmDialectError::OperandCount { op: Self::NAME, expected: 1, actual: operand_count }.into());
        }
        if result_count != 1 {
            return Err(LlvmDialectError::ResultCount { op: Self::NAME, expected: 1, actual: result_count }.into());
        }

        let count = count.expect("operand count checked");
        check_integer_operand(Self::NAME, &count)?;
        let result_ty = result_ty.expect("result count checked");
        check_pointer_result(Self::NAME, &result_ty)?;
        let result = operation.read().results[0].clone();

        Ok(Self { operation, count, element_type, result })
    }
}

pub fn alloca(
    context: &mut Context,
    count: impl IntoRef<Value>,
    element_type: impl IntoRef<Type>,
    address_space: u32,
) -> MlirResult<Ref<Value>> {
    let count = count.into_ref();
    let element_type = element_type.into_ref();
    Ok(AllocaOp::create(context, (count, element_type, address_space), ())?.result())
}

// ====================================================================================== //
//              Function
// ====================================================================================== //

/// 检查 operand 的类型是否是 LLVM pointer
fn check_pointer_operand(op_name: &'static str, pointer: &Ref<Value>) -> MlirResult<()> {
    let ty = pointer.read().ty.clone();
    let guard = ty.read();
    if guard.data_ref::<PointerType>().is_none() {
        return Err(LlvmDialectError::ExpectedPointerType { op: op_name, actual: guard.display() }.into());
    }
    Ok(())
}

/// 检查 result 的类型是否是 LLVM pointer
fn check_pointer_result(op_name: &'static str, ty: &Ref<Type>) -> MlirResult<()> {
    let guard = ty.read();
    if guard.data_ref::<PointerType>().is_none() {
        return Err(LlvmDialectError::ExpectedPointerResult { op: op_name, actual: guard.display() }.into());
    }
    Ok(())
}

/// 检查 operand 的类型是否是整数
fn check_integer_operand(op_name: &'static str, operand: &Ref<Value>) -> MlirResult<()> {
    let ty = operand.read().ty.clone();
    let guard = ty.read();
    if guard.data_ref::<IntegerType>().is_none() {
        return Err(LlvmDialectError::ExpectedIntegerType { op: op_name, actual: guard.display() }.into());
    }
    Ok(())
}

// ====================================================================================== //
//              Tests
// ====================================================================================== //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        MlirError, insertion_point,
        ir::{Context, Module},
    };

    fn dummy_value(context: &mut Context, ty: &Ref<Type>) -> Ref<Value> {
        let operation = context.operation_builder("test.value").result_type(ty.clone()).build();
        operation.read().results[0].clone()
    }

    #[test]
    fn builds_load_and_store() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let ptr_ty = PointerType::get(&mut context, 0);
        let pointer = dummy_value(&mut context, &ptr_ty);
        insertion_point!(context, module.body.clone());

        let loaded = load(&mut context, &pointer, i32_ty.clone()).expect("load");
        let stored = store(&mut context, &loaded, &pointer).expect("store");

        assert_eq!(loaded.read().ty.read().display(), "i32");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 2);
        {
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.load");
            assert_eq!(op.operands.len(), 1);
            assert_eq!(op.results.len(), 1);
            assert!(op.operands[0] == pointer);
        }
        {
            let op = ops[1].read();
            assert_eq!(op.name, "llvm.store");
            assert_eq!(op.operands.len(), 2);
            assert!(op.results.is_empty());
            assert!(op.operands[0] == loaded);
            assert!(op.operands[1] == pointer);
        }

        let load_view = LoadOp::from_operation(ops[0].clone()).expect("load view");
        assert!(load_view.pointer() == pointer);
        assert!(load_view.result() == loaded);
        let store_view = StoreOp::from_operation(ops[1].clone()).expect("store view");
        assert!(store_view.value() == loaded);
        assert!(store_view.pointer() == pointer);
        assert!(stored.operation == ops[1]);
    }

    #[test]
    fn supports_address_space_pointers() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let f32_ty = context.type_f32();
        let ptr_ty = PointerType::get(&mut context, 1);
        let pointer = dummy_value(&mut context, &ptr_ty);
        insertion_point!(context, module.body.clone());

        let loaded = load(&mut context, &pointer, f32_ty).expect("load");
        assert_eq!(loaded.read().ty.read().display(), "f32");

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.load\""));
        assert!(rendered.contains("!llvm.ptr<1>"));
    }

    #[test]
    fn rejects_non_pointer_operands() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let not_ptr = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let err = load(&mut context, &not_ptr, i32_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer")));

        let err = store(&mut context, &not_ptr, &not_ptr).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer")));
    }

    #[test]
    fn from_operation_checks_shape_and_pointer() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let pointer = dummy_value(&mut context, &i32_ty);

        let load = context.operation_builder("llvm.load").operand(pointer.clone()).result_type(i32_ty.clone()).build();
        let err = LoadOp::from_operation(load).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer")));

        let load_no_operand = context.operation_builder("llvm.load").result_type(i32_ty.clone()).build();
        let err = LoadOp::from_operation(load_no_operand).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("expects 1 operands")));

        let store = context
            .operation_builder("llvm.store")
            .operands([pointer.clone(), pointer])
            .result_type(i32_ty)
            .build();
        let err = StoreOp::from_operation(store).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("expects 0 results")));
    }

    #[test]
    fn builds_global_and_addressof() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let ptr_ty = PointerType::get(&mut context, 3);
        let initializer = context.attr_integer(7, i32_ty.clone());
        insertion_point!(context, module.body.clone());

        let global_op = global(&mut context, "answer", i32_ty, Some(initializer), true, 3).expect("global");
        let pointer = addressof(&mut context, "answer", ptr_ty).expect("addressof");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 2);
        {
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.mlir.global");
            assert!(op.operands.is_empty());
            assert!(op.results.is_empty());
            assert_eq!(op.attributes["sym_name"].read().display(), "\"answer\"");
            assert_eq!(op.attributes["global_type"].read().display(), "i32");
            assert_eq!(op.attributes["initializer"].read().display(), "7 : i32");
            assert_eq!(op.attributes["constant"].read().display(), "unit");
            assert_eq!(op.attributes["addr_space"].read().display(), "3 : i32");
        }
        {
            let op = ops[1].read();
            assert_eq!(op.name, "llvm.mlir.addressof");
            assert!(op.operands.is_empty());
            assert_eq!(op.results.len(), 1);
            assert_eq!(op.attributes["global_name"].read().display(), "@answer");
            assert_eq!(op.results[0].read().ty.read().display(), "!llvm.ptr<3>");
        }
        assert_eq!(pointer.read().ty.read().display(), "!llvm.ptr<3>");

        let view = GlobalOp::from_operation(ops[0].clone()).expect("global view");
        assert_eq!(view.name(), "answer");
        assert_eq!(view.global_type().read().display(), "i32");
        assert_eq!(view.initializer().expect("initializer").read().display(), "7 : i32");
        assert!(view.is_constant());
        assert_eq!(view.address_space(), 3);
        assert!(global_op.operation == ops[0]);

        let address_view = AddressOfOp::from_operation(ops[1].clone()).expect("address view");
        assert_eq!(address_view.global_name(), "answer");
        assert!(address_view.result() == pointer);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.mlir.global\""));
        assert!(rendered.contains("\"llvm.mlir.addressof\""));
        assert!(rendered.contains("!llvm.ptr<3>"));
    }

    #[test]
    fn global_defaults_omit_optional_attributes() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        insertion_point!(context, module.body.clone());

        let _ = global(&mut context, "g", i32_ty, None, false, 0).expect("global");

        let ops = module.body.read().operations.clone();
        {
            let op = ops[0].read();
            assert_eq!(op.attributes.len(), 2);
            assert!(op.attributes.contains_key("sym_name"));
            assert!(op.attributes.contains_key("global_type"));
        }

        let view = GlobalOp::from_operation(ops[0].clone()).expect("global view");
        assert!(view.initializer().is_none());
        assert!(!view.is_constant());
        assert_eq!(view.address_space(), 0);
    }

    #[test]
    fn global_validates_initializer_and_addr_space() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let bad_initializer = context.attr_float(1.5, f32_ty);
        insertion_point!(context, module.body.clone());

        let err = global(&mut context, "g", i32_ty.clone(), Some(bad_initializer), false, 0)
            .err()
            .expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("initializer")));

        let sym_name = context.attr_string("g");
        let global_type = context.attr_type(i32_ty);
        let bad_addr_space = context.attr_string("shared");
        let operation = context
            .operation_builder("llvm.mlir.global")
            .attribute("sym_name", sym_name)
            .attribute("global_type", global_type)
            .attribute("addr_space", bad_addr_space)
            .build();
        let err = GlobalOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("addr_space")));
    }

    #[test]
    fn addressof_validates_result_and_global_name() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        insertion_point!(context, module.body.clone());

        let err = addressof(&mut context, "g", i32_ty.clone()).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer result")));

        let global_name = context.attr_flat_symbol_ref("g");
        let operation = context
            .operation_builder("llvm.mlir.addressof")
            .attribute("global_name", global_name)
            .result_type(i32_ty)
            .build();
        let err = AddressOfOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer result")));

        let ptr_ty = PointerType::get(&mut context, 0);
        let operation = context.operation_builder("llvm.mlir.addressof").result_type(ptr_ty).build();
        let err = AddressOfOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::AttrNotFound(name) if name == "global_name"));
    }

    #[test]
    fn parses_generic_i32_global() {
        let src = r#""builtin.module"() ({
  ^bb0:
    "llvm.mlir.global"() {addr_space = 3 : i32, constant = unit, global_type = i32, initializer = 7 : i32, sym_name = "answer"} : () -> ()
}) : () -> ()
"#;

        let mut context = Context::new();
        let module = Module::parse(&mut context, src).expect("parse");
        let op = module.body.read().operations[0].clone();
        let view = GlobalOp::from_operation(op).expect("global view");

        assert_eq!(view.name(), "answer");
        assert_eq!(view.global_type().read().display(), "i32");
        assert_eq!(view.address_space(), 3);
        assert!(view.is_constant());
        assert_eq!(view.initializer().expect("initializer").read().display(), "7 : i32");
    }

    #[test]
    fn builds_getelementptr() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let i64_ty = context.type_i64();
        let ptr_ty = PointerType::get(&mut context, 3);
        let base = dummy_value(&mut context, &ptr_ty);
        let index0 = dummy_value(&mut context, &i64_ty);
        let index1 = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let result = getelementptr(&mut context, &base, [&index0, &index1], i32_ty, true).expect("gep");

        assert_eq!(result.read().ty.read().display(), "!llvm.ptr<3>");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 1);
        {
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.getelementptr");
            assert_eq!(op.operands.len(), 3);
            assert_eq!(op.results.len(), 1);
            assert_eq!(op.attributes["element_type"].read().display(), "i32");
            assert_eq!(op.attributes["inbounds"].read().display(), "unit");
        }

        let view = GetElementPtrOp::from_operation(ops[0].clone()).expect("gep view");
        assert!(view.pointer() == base);
        assert_eq!(view.indices().len(), 2);
        assert!(view.indices()[0] == index0);
        assert!(view.indices()[1] == index1);
        assert_eq!(view.element_type().read().display(), "i32");
        assert!(view.is_inbounds());
        assert!(view.result() == result);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.getelementptr\""));
        assert!(rendered.contains("!llvm.ptr<3>"));
    }

    #[test]
    fn getelementptr_without_inbounds_omits_attribute() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let ptr_ty = PointerType::get(&mut context, 0);
        let base = dummy_value(&mut context, &ptr_ty);
        let index = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let _ = getelementptr(&mut context, &base, [&index], i32_ty, false).expect("gep");

        let ops = module.body.read().operations.clone();
        {
            let op = ops[0].read();
            assert!(!op.attributes.contains_key("inbounds"));
        }
        let view = GetElementPtrOp::from_operation(ops[0].clone()).expect("gep view");
        assert!(!view.is_inbounds());
        assert_eq!(view.indices().len(), 1);
    }

    #[test]
    fn getelementptr_rejects_bad_operands() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let ptr_ty = PointerType::get(&mut context, 0);
        let not_pointer = dummy_value(&mut context, &i32_ty);
        let pointer = dummy_value(&mut context, &ptr_ty);
        let index = dummy_value(&mut context, &i32_ty);
        let bad_index = dummy_value(&mut context, &f32_ty);
        insertion_point!(context, module.body.clone());

        let err = getelementptr(&mut context, &not_pointer, [&index], i32_ty.clone(), false)
            .err()
            .expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer")));

        let err = getelementptr(&mut context, &pointer, [&bad_index], i32_ty, false).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("integer")));
    }

    #[test]
    fn getelementptr_from_operation_validates_shape_and_types() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let ptr3_ty = PointerType::get(&mut context, 3);
        let ptr0_ty = PointerType::get(&mut context, 0);
        let base = dummy_value(&mut context, &ptr3_ty);
        let index = dummy_value(&mut context, &i32_ty);
        let element_type = context.attr_type(i32_ty.clone());

        let missing_element = context
            .operation_builder("llvm.getelementptr")
            .operand(base.clone())
            .operand(index.clone())
            .result_type(ptr3_ty.clone())
            .build();
        let err = GetElementPtrOp::from_operation(missing_element).err().expect("should reject");
        assert!(matches!(err, MlirError::AttrNotFound(name) if name == "element_type"));

        let bad_inbounds = context.attr_bool(true);
        let operation = context
            .operation_builder("llvm.getelementptr")
            .operand(base.clone())
            .operand(index.clone())
            .attribute("element_type", element_type.clone())
            .attribute("inbounds", bad_inbounds)
            .result_type(ptr3_ty.clone())
            .build();
        let err = GetElementPtrOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("inbounds")));

        let operation = context
            .operation_builder("llvm.getelementptr")
            .operand(base)
            .operand(index)
            .attribute("element_type", element_type.clone())
            .result_type(ptr0_ty)
            .build();
        let err = GetElementPtrOp::from_operation(operation).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("does not match")));

        let no_operand =
            context.operation_builder("llvm.getelementptr").attribute("element_type", element_type).build();
        let err = GetElementPtrOp::from_operation(no_operand).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("expects 1 operands")));
    }

    #[test]
    fn builds_alloca() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let i64_ty = context.type_i64();
        let count = dummy_value(&mut context, &i64_ty);
        insertion_point!(context, module.body.clone());

        let result = alloca(&mut context, &count, i32_ty, 5).expect("alloca");

        assert_eq!(result.read().ty.read().display(), "!llvm.ptr<5>");

        let ops = module.body.read().operations.clone();
        assert_eq!(ops.len(), 1);
        {
            let op = ops[0].read();
            assert_eq!(op.name, "llvm.alloca");
            assert_eq!(op.operands.len(), 1);
            assert_eq!(op.results.len(), 1);
            assert_eq!(op.attributes["element_type"].read().display(), "i32");
            assert!(op.operands[0] == count);
        }

        let view = AllocaOp::from_operation(ops[0].clone()).expect("alloca view");
        assert!(view.count() == count);
        assert_eq!(view.element_type().read().display(), "i32");
        assert!(view.result() == result);

        let rendered = module.to_string();
        assert!(rendered.contains("\"llvm.alloca\""));
        assert!(rendered.contains("!llvm.ptr<5>"));
    }

    #[test]
    fn alloca_defaults_to_address_space_zero() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let i32_ty = context.type_i32();
        let count = dummy_value(&mut context, &i32_ty);
        insertion_point!(context, module.body.clone());

        let result = alloca(&mut context, &count, i32_ty, 0).expect("alloca");

        assert_eq!(result.read().ty.read().display(), "!llvm.ptr");
        let ops = module.body.read().operations.clone();
        let view = AllocaOp::from_operation(ops[0].clone()).expect("alloca view");
        assert_eq!(view.element_type().read().display(), "i32");
    }

    #[test]
    fn alloca_rejects_bad_count() {
        let mut context = Context::new();
        let module = Module::create(&mut context);
        let f32_ty = context.type_f32();
        let i32_ty = context.type_i32();
        let count = dummy_value(&mut context, &f32_ty);
        insertion_point!(context, module.body.clone());

        let err = alloca(&mut context, &count, i32_ty, 0).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("integer")));
    }

    #[test]
    fn alloca_from_operation_validates_shape_and_types() {
        let mut context = Context::new();
        let i32_ty = context.type_i32();
        let f32_ty = context.type_f32();
        let count = dummy_value(&mut context, &i32_ty);
        let bad_count = dummy_value(&mut context, &f32_ty);
        let element_attr = context.attr_type(i32_ty.clone());
        let ptr_ty = PointerType::get(&mut context, 0);

        let missing_element =
            context.operation_builder("llvm.alloca").operand(count.clone()).result_type(ptr_ty.clone()).build();
        let err = AllocaOp::from_operation(missing_element).err().expect("should reject");
        assert!(matches!(err, MlirError::AttrNotFound(name) if name == "element_type"));

        let non_pointer = context
            .operation_builder("llvm.alloca")
            .operand(count.clone())
            .attribute("element_type", element_attr.clone())
            .result_type(i32_ty)
            .build();
        let err = AllocaOp::from_operation(non_pointer).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("pointer result")));

        let non_integer_count = context
            .operation_builder("llvm.alloca")
            .operand(bad_count)
            .attribute("element_type", element_attr.clone())
            .result_type(ptr_ty.clone())
            .build();
        let err = AllocaOp::from_operation(non_integer_count).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("integer")));

        let no_operand = context
            .operation_builder("llvm.alloca")
            .attribute("element_type", element_attr)
            .result_type(ptr_ty)
            .build();
        let err = AllocaOp::from_operation(no_operand).err().expect("should reject");
        assert!(matches!(err, MlirError::Dialect("llvm", message) if message.contains("expects 1 operands")));
    }
}
