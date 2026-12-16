# LLVM

## Type

- ptr(`!llvm.ptr` / `!llvm.ptr<{}>`)：opaque pointer，包含一个 u32 表示地址空间；地址空间为 0 时显示为 `!llvm.ptr`；
- array(`!llvm.array<{} x {}>`)：数组类型，包含元素类型和数组长度；
- struct(`!llvm.struct<{}({})>`)：literal struct，包含字段类型列表和 `packed` 标记；
- void(`!llvm.void`)：空类型，用于无返回值；
- func(`!llvm.func<({}) -> {}>`)：LLVM 函数类型，包含 `params`、单一 `result` 和 `variadic`；variadic 显示为 `...`。

## Attr

- overflow(`#llvm.overflow<...>`)：`OverflowFlags`，支持 `nuw`、`nsw`；
- fastmath(`#llvm.fastmath<...>`)：`FastMathFlags`，支持 `nnan`、`ninf`、`nsz`、`arcp`、`contract`、`afn`、`reassoc`、`fast`；
- exact：unit 属性，用于 `udiv` / `sdiv` / `lshr` / `ashr`；
- inbounds：可选 unit 属性，用于 `getelementptr`，表示地址计算不越界、不溢出的承诺；
- ordering(`#llvm.ordering<...>`)：`AtomicOrdering`，支持 `unordered`、`monotonic`、`acquire`、`release`、`acq_rel`、`seq_cst`；
- atomic_binop(`#llvm.atomic_binop<...>`)：`AtomicBinOp`，支持 `xchg`、`add`、`sub`、`and`、`nand`、`or`、`xor`、`max`、`min`、`umax`、`umin`；
- predicate：字符串属性，用于 `icmp` / `fcmp`：
  - icmp：`eq`、`ne`、`slt`、`sle`、`sgt`、`sge`、`ult`、`ule`、`ugt`、`uge`
  - fcmp：`false`、`oeq`、`ogt`、`oge`、`olt`、`ole`、`one`、`ord`、`ueq`、`ugt`、`uge`、`ult`、`ule`、`une`、`uno`、`true`

## Operation

### Func

- `llvm.func`：定义函数，
  - "sym_name" 属性是函数名；
  - "function_type" 属性是 LLVM 函数类型；
  - region[0].block[0] 是函数体，block 参数对应 `params` 中的固定参数；
  - 0 operands，0 results；
- `llvm.return`：返回，void 时 0 个 operand，否则 1 个 operand，0 results；
- `llvm.call`：调用函数，
  - "callee" 属性是被调函数的符号引用；
  - operands 是实参列表；
  - results 是返回值列表，最多 1 个；
  - 当前还没有根据 callee 的函数类型校验实参类型。

### Constant

- `llvm.mlir.constant`：产生 LLVM 常量值，
  - "value" 属性是带类型的 `IntegerAttr` 或 `FloatAttr`；
  - 0 operands，1 result；
  - result 类型等于 `value` 属性的类型。

### Arithmetic

- 整数：
  - `llvm.add` / `llvm.sub` / `llvm.mul` / `llvm.shl`：可选 "overflowFlags"，支持 `nuw`、`nsw`；
  - `llvm.udiv` / `llvm.sdiv` / `llvm.lshr` / `llvm.ashr`：可选 "exact" unit 属性；
  - `llvm.urem` / `llvm.srem` / `llvm.and` / `llvm.or` / `llvm.xor`：无额外标志；
  - 2 operands，1 result，操作数与 result 类型一致，且都是整数类型；
- 浮点：
  - `llvm.fadd` / `llvm.fsub` / `llvm.fmul` / `llvm.fdiv` / `llvm.frem`：可选 "fastmathFlags"；
  - `llvm.fneg`：可选 "fastmathFlags"，1 operand，1 result；
  - 操作数与 result 类型一致，且都是 `f32` / `f64`；
- flags 是编译期语义约束/优化许可，不是溢出结果；违反 `nuw` / `nsw` / `exact` 等结果是 poison。

### Compare

- `llvm.icmp`：整数比较，2 operands，1 result（`i1`），"predicate" 是字符串谓词；
- `llvm.fcmp`：浮点比较，2 operands，1 result（`i1`），"predicate" 是字符串谓词。

### Special Values

- `llvm.mlir.undef` / `llvm.mlir.poison`：产生未定义值 / poison 值，
  - 0 operands，1 result；
  - result 类型显式给出，不能是 void 或函数类型；
- `llvm.mlir.null`：产生空指针，
  - 0 operands，1 result；
  - result 必须是 pointer 类型；
- `llvm.mlir.zero`：产生聚合类型的零初始化值，
  - 0 operands，1 result；
  - result 必须是 struct 或 array。

### Cast

- 整数宽度：
  - `llvm.zext` / `llvm.sext`：1 operand，1 result，整数类型，result 必须比 operand 宽；
  - `llvm.trunc`：1 operand，1 result，整数类型，result 必须比 operand 窄；
- 浮点与整数：
  - `llvm.fptrunc`：f64 -> f32，result 必须比 operand 窄；
  - `llvm.fpext`：f32 -> f64，result 必须比 operand 宽；
  - `llvm.fptosi` / `llvm.fptoui`：浮点 -> 有符号/无符号整数；
  - `llvm.sitofp` / `llvm.uitofp`：有符号/无符号整数 -> 浮点；
- 指针：
  - `llvm.ptrtoint`：pointer -> 整数；
  - `llvm.inttoptr`：整数 -> pointer；
  - `llvm.addrspacecast`：pointer 在不同 address space 间转换；
- `llvm.bitcast`：同 bit 宽度的整数/浮点标量之间按位重解释；
- 所有 cast op 都是 1 operand、1 result，result 类型显式给出。

### Control

- `llvm.select`：按条件选择值，
  - operand 0 是 `i1` condition，operand 1 是 true value，operand 2 是 false value；
  - 1 result，类型与 true/false value 一致；
  - true/false value 类型必须相同；
- `llvm.br`：无条件跳转，
  - operands 是传给目标 block 参数的值；
  - 1 successor，0 results；
  - operands 数量和类型必须匹配目标 block 的参数；
- `llvm.cond_br`：条件跳转，
  - operand 0 是 `i1` condition；
  - 2 successors，依次是 true dest、false dest；
  - 0 results；
  - 目前不支持向 true/false block 传递 block 参数；
- `llvm.unreachable`：不可达终止，
  - 0 operands，0 results；
- `llvm.switch`：多路分支，
  - operand 0 是整数 condition；
  - successors[0] 是 default dest，其余是各 case dest；
  - "case_values" 是数组属性，元素为 IntegerAttr，类型与 condition 一致；
  - case values 数量等于 `successors.len() - 1`，且不能重复；
  - 0 results；
  - 目前不支持向目标 block 传参数。

### Memory

- `llvm.load`：从 pointer 读取值，
  - operand 0 是 pointer；
  - 1 result，类型需显式指定（pointer 是 opaque 的）；
- `llvm.store`：向 pointer 写入值，
  - operand 0 是 value，operand 1 是 pointer；
  - 0 results；
- `llvm.getelementptr`：计算 pointer 偏移，不访问内存，
  - operand 0 是 base pointer，其余 operands 是整数 index；
  - 1 result，类型与 base pointer 一致（相同 address space）；
  - "element_type" 属性是 TypeAttr，指定 index 作用的元素类型；
  - "inbounds" 是可选 unit 属性，表示地址计算不越界、不溢出的承诺；
  - pointer 是 opaque 的，所以 element_type 不能从 pointer 推出；
- `llvm.alloca`：在当前函数栈上分配内存，产生 pointer value，
  - operand 0 是元素数量 count，整数类型；
  - 1 result，pointer 类型，地址空间由 address_space 决定；
  - "element_type" 属性是 TypeAttr，指定每个元素的类型；
  - 分配大小为 count * sizeof(element_type)，随函数返回释放。
- `llvm.mlir.global`：定义全局对象，
  - "sym_name"：全局符号名；
  - "global_type"：全局对象类型；
  - "initializer"：可选初始值属性，类型必须等于 `global_type`；
  - "constant"：可选 unit 属性，表示只读；
  - "addr_space"：可选 u32 地址空间，0 时省略；
  - 0 operands，0 results；本身不产生 Value；
- `llvm.mlir.addressof`：取得全局对象地址，
  - "global_name"：全局符号引用，例如 `@g`；
  - 0 operands，1 result；
  - result 必须是 pointer 类型，需显式指定（例如 `!llvm.ptr<3>`）；
  - 可用 `GlobalOp::addressof` 根据 global 的地址空间自动构造 pointer 类型。

### Atomic

- `llvm.fence`：内存屏障，
  - 0 operands，0 results；
  - "ordering" 是 `#llvm.ordering<...>`，支持 `acquire` / `release` / `acq_rel` / `seq_cst`；
- `llvm.atomicrmw`：原子读改写，
  - operand 0 是 pointer，operand 1 是整数 value；
  - 1 result，类型与 value 相同；
  - "binop" 是 `#llvm.atomic_binop<...>`，支持 `xchg` / `add` / `sub` / `and` / `nand` / `or` / `xor` / `max` / `min` / `umax` / `umin`；
  - "ordering" 是 `#llvm.ordering<...>`，支持 `monotonic` / `acquire` / `release` / `acq_rel` / `seq_cst`；
  - 暂未支持 syncscope；
- `llvm.cmpxchg`：原子比较交换，
  - operands 依次是 pointer、expected、new_value；
  - expected 和 new_value 类型相同且为整数类型；
  - 1 result，类型为 `!llvm.struct<(T, i1)>`，表示旧值和是否成功；
  - "success_ordering" 和 "failure_ordering" 都是 `#llvm.ordering<...>`；
  - success 不能是 `unordered`；failure 只能是 `monotonic` / `acquire` / `seq_cst`，且不能强于 success；
  - 暂未支持 syncscope。

### Inline Asm

- `llvm.inline_asm`：嵌入目标汇编/PTX，
  - "asm_string" 属性是汇编模板字符串，使用 `$0`、`$1` 引用操作数；
  - "constraints" 属性是 LLVM inline asm 约束字符串；
  - "has_side_effects" 是可选 unit 属性，表示有副作用；
  - operands 是输入操作数，results 是输出值，可多个；
  - 当前不校验 constraints 与 operands/results 数量是否匹配。

