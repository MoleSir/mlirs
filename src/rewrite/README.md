所有 rewrite 都是：

找到一个 op
判断是否匹配
在它所在的位置插入新 op / 复用已有 value
用新结果替换旧 op 的结果
删除旧 op

区别只在于这次替换会不会改变其他 op 所依赖的类型/合法性约束，以及 driver 怎么保证整个 IR 最后是自洽的。

1. 不改变类型的局部 rewrite

比如：

%r = arith.addf %x, %zero

如果 %zero 是常量 0，就可以：

- rewriter.replace_op(add_op, [x])
- 即把所有使用 %r 的地方换成 %x
- 然后删除 arith.addf

这里 %r 和 %x 类型相同，所以任何一步替换后，其他 op 仍然合法。这种 rewrite 可以直接在局部完成，不需要关心整个 module 最终会变成什么。对应的 driver 就是 greedy rewrite / walk rewrite，或者我们 Rust 里的 `ReplacePattern` / `ReplacePatternRewriter` / `apply_replace_patterns`（`pass::ReplacePass` 是它的 Pass 包装）。

ReplacePatternRewriter 负责维护：

- 新 op 插在哪个位置（当前 op 的位置）
- 旧结果的使用关系怎么替换
- 删除 op 后 use-list 怎么更新
- 插入顺序/dominance

2. 改变类型的 lower / conversion

比如把生成 tensor 的 op lower 成：

%buf = memref.alloc ...
... 往 memref 里赋值 ...
memref.dealloc %buf

这里需要注意：

- 原来一个 op 可能变成多个 op
- 不是每个新 op 都对应一个旧结果
- 旧 op 的 tensor result 要被替换成新 op 的 memref result
- 其他还没 lower 的 op 仍然在使用旧 tensor 值，它们暂时不满足自己的类型约束

所以 lowering driver 不能像普通 rewrite 那样，每替换一个 op 就立刻把所有使用者改掉。它要做的是：

1. 记录 旧 value -> 新 value 的映射
2. 原 op 暂时保持原样，让后续 pattern 还能用原来的类型、属性来匹配
3. pattern 需要操作数时，通过 OpAdaptor 拿到映射后的新操作数
4. 等所有非法 op 都处理完后，统一更新所有使用关系、删除旧 op
5. 通过 LoweringTarget 检查最终是否还有非法 op

LoweringPatternRewriter 和 ReplacePatternRewriter 是两套独立对象，前者额外需要支撑这套延迟替换和全局类型转换的能力，比如：

- adaptor
- 旧值到新值的映射
- TypeConverter
- region / block 参数类型转换
- materialization（新旧类型不一致时的临时桥接）

而 LoweringTarget 负责回答“这个 op 现在合法了吗，什么时候可以不用再转”。