mod error;
#[cfg(test)]
mod tests;

use error::LowerError;

use std::collections::{BTreeMap, HashMap};

use crate::{
    MlirResult, Own, Ref,
    dialects::linalg::IteratorType,
    ir::{
        AffineMap, Attribute, Block, Context, Dim, F32Type, IndexType, IntegerType, Location, MemRefType, Operation,
        Region, RegionKind, TensorType, Type, Value,
        io::{self, NamedAttribute},
    },
};

pub fn lower_module(ast: &io::Module<'_>, context: &mut Context) -> MlirResult<Vec<Ref<Operation>>> {
    // 新建 lowering 状态：Context + SSA scope 栈
    let mut lowerer = Lowerer { context, scopes: Vec::new() };
    // 顶层 op 没有 parent block，也没有可跳转的 block label
    let labels = HashMap::new();

    // 逐个 lower 顶层 operation
    let mut operations = Vec::new();
    for operation_ast in &ast.operations {
        operations.push(lowerer.lower_operation(operation_ast, None, &labels)?);
    }
    Ok(operations)
}

struct Lowerer<'a> {
    context: &'a mut Context,
    // SSA 作用域栈：内层 block 在后，lookup 时从后往前找
    scopes: Vec<HashMap<String, Ref<Value>>>,
}

impl<'a> Lowerer<'a> {
    fn lower_operation(
        &mut self,
        ast: &io::Operation<'_>,
        parent: Option<Ref<Block>>,
        labels: &HashMap<String, Ref<Block>>,
    ) -> MlirResult<Ref<Operation>> {
        // 将 ast 中的 operands 字符串到 scope 查找，得到 Value 对象
        let operands = ast.operands.iter().map(|name| self.lookup(name)).collect::<MlirResult<Vec<_>>>()?;

        // 将 ast 的 input types 字符串解析得到 Type 对象
        let input_types = self.lower_types(&ast.input_types)?;
        // operand 数量和 input type 数量必须一致
        if operands.len() != input_types.len() {
            return Err(LowerError::OperandTypeCount(operands.len(), input_types.len()).into());
        }

        // 将 ast 的 result types 字符串解析得到 Type 对象
        let result_types = self.lower_types(&ast.result_types)?;
        // 将 ast 的 named attr 字符串解析得到 Attribute 对象
        let attributes = self.lower_attributes(&ast.attributes)?;
        // 将 ast 的 location 字符串解析为 Location 对象
        let location = match ast.location {
            Some(raw) => Some(self.lower_location(raw)?),
            None => None,
        };

        // 先构造 Operation 空壳插入 context：Region::owner 需要一个稳定的 op 句柄
        let op_own = Own::new(Operation {
            name: ast.name.to_string(),
            operands,
            results: Vec::new(),
            regions: Vec::new(),
            successors: Vec::new(),
            attributes,
            location,
            parent: None,
        });
        let op = op_own.downgrade();
        self.context.operations.push(op_own);

        // 先 lower regions，再绑定 results：op 自己的 result 不应该在它自己的 region 里可见
        for region_ast in &ast.regions {
            self.lower_region(op.clone(), region_ast)?;
        }

        // 根据 AST 的 result binding 给每个 result 建 Value，并插入当前 scope
        let names = bind_result_names(&ast.results, result_types.len())?;
        for (index, ty) in result_types.into_iter().enumerate() {
            // 注册一个 value：属于当前 op，属于 ty 类型，编号为 index
            let value = self.context.alloc_result_value(op.clone(), ty, index as u32);
            // 同时给 op 插入这个 value 作为 result
            op.write().results.push(value.clone());
            if let Some(name) = &names[index] {
                if let Some(scope) = self.scopes.last_mut() {
                    scope.insert(name.clone(), value);
                }
            }
        }

        // successors 通过当前 region 的 label map 解析
        let mut successors = Vec::new();
        for label in &ast.successors {
            let block = labels.get(*label).ok_or_else(|| LowerError::UnknownSuccessor((*label).to_string()))?;
            successors.push(block.clone());
        }
        op.write().successors = successors;

        // 有 parent block 时，把当前 op 记录到 parent 的 operations 里
        if let Some(block) = parent {
            op.write().parent = Some(block.clone());
            block.write().operations.push(op.clone());
        }

        Ok(op)
    }

    fn lower_region(&mut self, owner: Ref<Operation>, region_ast: &io::Region<'_>) -> MlirResult<Ref<Region>> {
        // module 的 region 是 graph region；其余先按 SSACFG 处理
        let kind = if owner.read().name == "builtin.module" { RegionKind::Graph } else { RegionKind::SSAConfig };

        // 新建 region 对象插入 context，并挂到 owner op 上
        let region = self.context.alloc_region(owner.clone(), kind);
        owner.write().regions.push(region.clone());

        // 第一遍：先建好所有 block、block arguments 和 label map
        // 这样 successor 可以引用后面才出现的 block
        let mut labels = HashMap::new();
        let mut block_refs = Vec::new();
        let mut arg_scopes = Vec::new();

        for block_ast in &region_ast.blocks {
            // 对 region ast 的 block 新建一个 block 对象，并挂到 region 下
            let block = self.context.alloc_block(region.clone());
            region.write().blocks.push(block.clone());

            // 新建每个 block 的 scope，构造 block 的 arguments
            let mut scope = HashMap::new();
            for (index, arg) in block_ast.arguments.iter().enumerate() {
                // 为 block 插入 argument value
                let ty = self.lower_type(arg.ty)?;
                let value = self.context.alloc_arg_value(block.clone(), ty, index as u32);
                block.write().arguments.push(value.clone());
                scope.insert(arg.name.to_string(), value);
            }

            // 记录 block label，供 successor 解析
            if let Some(label) = block_ast.label {
                if labels.insert(label.to_string(), block.clone()).is_some() {
                    return Err(LowerError::DuplicateBlockLabel(label.to_string()).into());
                }
            }

            // 插入 block 对象，和这个 block 对应的 scope
            block_refs.push(block);
            arg_scopes.push(scope);
        }

        // 第二遍：按 block 逐个 lower operations
        for ((block_ast, block), scope) in region_ast.blocks.iter().zip(block_refs).zip(arg_scopes) {
            // 引入这个 block 的 arguments scope
            self.scopes.push(scope);
            // 遍历 op ast lower 得到 op 对象；lower_operation 会自己插入 block
            for operation_ast in &block_ast.operations {
                self.lower_operation(operation_ast, Some(block.clone()), &labels)?;
            }
            // 离开 block 时 pop scope
            self.scopes.pop();
        }

        Ok(region)
    }

    fn lower_types(&mut self, type_strs: &[&str]) -> MlirResult<Vec<Ref<Type>>> {
        type_strs.iter().map(|type_str| self.lower_type(type_str)).collect()
    }

    fn lower_type(&mut self, type_str: &str) -> MlirResult<Ref<Type>> {
        let raw = type_str.trim();
        let builtin = self.context.builtin();

        if raw == "f32" {
            return Ok(self.context.intern_type(builtin, F32Type));
        }

        if raw == "index" {
            return Ok(self.context.intern_type(builtin, IndexType));
        }

        if let Some(inner) = raw.strip_prefix("tensor<").and_then(|inner| inner.strip_suffix('>')) {
            let (shape, element) =
                split_shaped_inner(inner).ok_or_else(|| LowerError::UnsupportedType(raw.to_string()))?;
            let element = self.lower_type(element)?;
            return Ok(self.context.intern_type(builtin, TensorType::new(element, shape)));
        }

        if let Some(inner) = raw.strip_prefix("memref<").and_then(|inner| inner.strip_suffix('>')) {
            let (shape, element) =
                split_shaped_inner(inner).ok_or_else(|| LowerError::UnsupportedType(raw.to_string()))?;
            let element = self.lower_type(element)?;
            return Ok(self.context.intern_type(builtin, MemRefType::new(element, shape)));
        }

        if let Some(bits) = raw.strip_prefix("si").and_then(parse_u32) {
            return Ok(self.context.intern_type(builtin, IntegerType::new_signed(bits)));
        }

        if let Some(bits) = raw.strip_prefix("ui").and_then(parse_u32) {
            return Ok(self.context.intern_type(builtin, IntegerType::new_unsigned(bits)));
        }

        if let Some(bits) = raw.strip_prefix('i').and_then(parse_u32) {
            return Ok(self.context.intern_type(builtin, IntegerType::new_signless(bits)));
        }

        Err(LowerError::UnsupportedType(raw.to_string()).into())
    }

    fn lower_attributes(&mut self, attrs: &[NamedAttribute<'_>]) -> MlirResult<BTreeMap<String, Ref<Attribute>>> {
        // 把 AST 的 named attributes 逐个 lower，并检查重复 key
        let mut lowered = BTreeMap::new();
        for attr in attrs {
            let value = self.lower_attribute(attr.value)?;
            if lowered.insert(attr.name.to_string(), value).is_some() {
                return Err(LowerError::DuplicateAttribute(attr.name.to_string()).into());
            }
        }
        Ok(lowered)
    }

    fn lower_attribute(&mut self, raw: &str) -> MlirResult<Ref<Attribute>> {
        let raw = raw.trim();

        // 先处理几个没有参数的关键字属性
        match raw {
            "unit" => return Ok(self.context.attr_unit()),
            "true" => return Ok(self.context.attr_bool(true)),
            "false" => return Ok(self.context.attr_bool(false)),
            _ => {}
        }

        // 符号引用属性，如 @foo
        if let Some(name) = raw.strip_prefix('@') {
            let valid =
                !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '$');
            if !valid {
                return Err(LowerError::InvalidAttribute(raw.to_string()).into());
            }
            return Ok(self.context.attr_flat_symbol_ref(name));
        }

        if raw.starts_with("affine_map<") {
            let map = AffineMap::parse(raw).ok_or_else(|| LowerError::InvalidAttribute(raw.to_string()))?;
            return Ok(self.context.attr_affine_map(map));
        }

        // 字符串属性，如 "hello"
        if raw.starts_with('"') {
            let value = parse_string_literal(raw).ok_or_else(|| LowerError::InvalidAttribute(raw.to_string()))?;
            return Ok(self.context.attr_string(value));
        }

        // 数组属性，如 [unit, true]
        if let Some(inner) = strip_group(raw, '[', ']') {
            let mut values = Vec::new();
            for item in split_top_level(inner, ',') {
                if !item.is_empty() {
                    values.push(self.lower_attribute(item)?);
                }
            }
            return Ok(self.context.attr_array(values));
        }

        // 字典属性，如 {flag = true, n = 42 : i32}
        if let Some(inner) = strip_group(raw, '{', '}') {
            let mut values = BTreeMap::new();
            for entry in split_top_level(inner, ',') {
                if entry.is_empty() {
                    continue;
                }
                let (name, value) =
                    split_once_top_level(entry, '=').ok_or_else(|| LowerError::InvalidAttribute(entry.to_string()))?;
                let name = name.trim();
                if name.is_empty() {
                    return Err(LowerError::InvalidAttribute(entry.to_string()).into());
                }
                let value = self.lower_attribute(value.trim())?;
                if values.insert(name.to_string(), value).is_some() {
                    return Err(LowerError::DuplicateAttribute(name.to_string()).into());
                }
            }
            return Ok(self.context.attr_dictionary(values));
        }

        // 带类型的数值属性，如 42 : i32 或 1.5 : f32
        if let Some((value, ty)) = split_once_top_level(raw, ':') {
            let value = value.trim();
            let ty = self.lower_type(ty.trim())?;

            if let Ok(value) = value.parse::<i64>() {
                return Ok(self.context.attr_integer(value, ty));
            }
            if let Ok(value) = value.parse::<f64>() {
                return Ok(self.context.attr_float(value, ty));
            }
            return Err(LowerError::InvalidAttribute(raw.to_string()).into());
        }

        // 裸类型是 TypeAttr，例如 i32
        if let Ok(ty) = self.lower_type(raw) {
            return Ok(self.context.attr_type(ty));
        }

        if let Some(value) = raw.strip_prefix("#linalg.iterator_type<").and_then(|value| value.strip_suffix('>')) {
            let iterator_type =
                IteratorType::from_str(value.trim()).ok_or_else(|| LowerError::InvalidAttribute(raw.to_string()))?;
            return Ok(IteratorType::get(self.context, iterator_type));
        }

        // 其它属性（#alias、#dialect...）暂不支持
        Err(LowerError::UnsupportedAttribute(raw.to_string()).into())
    }

    fn lower_location(&mut self, raw: &str) -> MlirResult<Ref<Location>> {
        // 去掉外层的 loc(...)
        let raw = raw.trim();
        let inner = raw
            .strip_prefix("loc(")
            .and_then(|rest| rest.strip_suffix(')'))
            .ok_or_else(|| LowerError::InvalidLocation(raw.to_string()))?
            .trim();

        // loc(unknown)
        if inner == "unknown" {
            return Ok(self.context.unknown_loc());
        }

        // loc("file":line:col)
        let (file, rest) =
            parse_quoted_prefix(inner).ok_or_else(|| LowerError::UnsupportedLocation(raw.to_string()))?;
        let rest = rest.strip_prefix(':').ok_or_else(|| LowerError::InvalidLocation(raw.to_string()))?;
        let (line, col) = rest.split_once(':').ok_or_else(|| LowerError::InvalidLocation(raw.to_string()))?;

        let line = line.trim().parse::<u32>().map_err(|_| LowerError::InvalidLocation(raw.to_string()))?;
        let col = col.trim().parse::<u32>().map_err(|_| LowerError::InvalidLocation(raw.to_string()))?;

        Ok(self.context.file_line_col_loc(file, line, col))
    }

    fn lookup(&self, name: &str) -> MlirResult<Ref<Value>> {
        // 从最内层 scope 往外找
        for scope in self.scopes.iter().rev() {
            if let Some(value) = scope.get(name) {
                return Ok(value.clone());
            }
        }
        Err(LowerError::UndefinedValue(name.to_string()).into())
    }
}

// 把 AST 的 result binding 展开成每个 result 的 SSA 名
fn bind_result_names(bindings: &[io::ResultBinding<'_>], result_count: usize) -> MlirResult<Vec<Option<String>>> {
    // 没有写 result binding 时，result 也可以匿名存在
    if bindings.is_empty() {
        return Ok(vec![None; result_count]);
    }

    // binding 的 count 总和必须和 result type 数量一致
    let bound: usize = bindings.iter().map(|binding| binding.count as usize).sum();
    if bound != result_count {
        return Err(LowerError::ResultTypeCount(bound, result_count).into());
    }

    let mut names = Vec::with_capacity(result_count);
    for binding in bindings {
        for index in 0..binding.count {
            // %0 -> %0；%0:2 -> %0#0、%0#1
            let name =
                if binding.count == 1 { binding.name.to_string() } else { format!("{}#{}", binding.name, index) };
            names.push(Some(name));
        }
    }
    Ok(names)
}

fn parse_u32(raw: &str) -> Option<u32> {
    raw.parse().ok()
}

fn split_shaped_inner(inner: &str) -> Option<(Vec<Dim>, &str)> {
    let mut shape = Vec::new();
    let mut rest = inner;

    while let Some((token, after)) = rest.split_once('x') {
        let dim = if token == "?" {
            Dim::Dynamic
        } else if !token.is_empty() && token.chars().all(|c| c.is_ascii_digit()) {
            Dim::Value(token.parse().ok()?)
        } else {
            break;
        };
        shape.push(dim);
        rest = after;
    }

    if rest.is_empty() { None } else { Some((shape, rest)) }
}

// 如果 raw 是 open...close 包起来的，返回里面的内容
fn strip_group<'a>(raw: &'a str, open: char, close: char) -> Option<&'a str> {
    raw.strip_prefix(open)?.strip_suffix(close)
}

// 解析一个完整的 "..." 字符串字面量
fn parse_string_literal(raw: &str) -> Option<String> {
    let inner = raw.strip_prefix('"')?.strip_suffix('"')?;
    unescape_string(inner)
}

// 解析开头的 "..."，返回反转义后的内容和剩余输入
fn parse_quoted_prefix(raw: &str) -> Option<(String, &str)> {
    let rest = raw.strip_prefix('"')?;
    let mut escaped = false;

    for (index, c) in rest.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match c {
            '\\' => escaped = true,
            '"' => {
                let body = &rest[..index];
                let value = unescape_string(body)?;
                let rest = &rest[index + c.len_utf8()..];
                return Some((value, rest));
            }
            _ => {}
        }
    }
    None
}

// 处理常见的字符串转义；不认识的转义先原样保留
fn unescape_string(raw: &str) -> Option<String> {
    let mut value = String::new();
    let mut chars = raw.chars();

    while let Some(c) = chars.next() {
        if c != '\\' {
            value.push(c);
            continue;
        }

        match chars.next()? {
            'n' => value.push('\n'),
            't' => value.push('\t'),
            'r' => value.push('\r'),
            '"' => value.push('"'),
            '\\' => value.push('\\'),
            other => value.push(other),
        }
    }

    Some(value)
}

// 找第一个不在字符串/嵌套括号里的 separator
fn find_top_level_separator(raw: &str, separator: char) -> Option<usize> {
    let mut stack: Vec<char> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    let mut previous: Option<char> = None;

    for (index, c) in raw.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            previous = Some(c);
            continue;
        }

        match c {
            '"' => in_string = true,
            '<' => stack.push('>'),
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            '>' if previous == Some('-') => {
                // `->` 箭头，不是闭合尖括号
            }
            '>' | ')' | ']' | '}' => {
                if stack.last() == Some(&c) {
                    stack.pop();
                }
            }
            _ if c == separator && stack.is_empty() => return Some(index),
            _ => {}
        }
        previous = Some(c);
    }

    None
}

// 按顶层 separator 切分，并去掉每段首尾空白
fn split_top_level<'a>(raw: &'a str, separator: char) -> Vec<&'a str> {
    let mut parts = Vec::new();
    let mut rest = raw;

    while let Some(index) = find_top_level_separator(rest, separator) {
        parts.push(rest[..index].trim());
        rest = &rest[index + separator.len_utf8()..];
    }
    parts.push(rest.trim());
    parts
}

// 只在第一个顶层 separator 处切一刀
fn split_once_top_level<'a>(raw: &'a str, separator: char) -> Option<(&'a str, &'a str)> {
    let index = find_top_level_separator(raw, separator)?;
    Some((&raw[..index], &raw[index + separator.len_utf8()..]))
}
