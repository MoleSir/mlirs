use super::*;
use crate::MlirError;
use crate::ir::io::read::parse_module;

fn lower(src: &str) -> (Context, Vec<Ref<Operation>>) {
    let ast = parse_module(src).expect("parse");
    let mut context = Context::new();
    let operations = lower_module(&ast, &mut context).expect("lower");
    (context, operations)
}

fn first_block(module: &Ref<Operation>) -> Ref<Block> {
    let regions = module.read().regions.clone();
    let blocks = regions[0].read().blocks.clone();
    blocks[0].clone()
}

#[test]
fn lowers_module_and_resolves_ssa() {
    let src = r#""builtin.module"() ({
      ^bb0(%a: i32, %b: i32):
        %0 = "arith.addi"(%a, %b) : (i32, i32) -> i32
        "func.return"(%0) : (i32) -> ()
    }) : () -> ()"#;
    let (_context, top) = lower(src);

    // 顶层只有一个 module op
    assert_eq!(top.len(), 1);
    let module = top[0].clone();

    let module_guard = module.read();
    assert_eq!(module_guard.name, "builtin.module");
    assert_eq!(module_guard.regions.len(), 1);
    let region = module_guard.regions[0].clone();
    drop(module_guard);

    let region_guard = region.read();
    assert!(region_guard.owner == module);
    assert_eq!(region_guard.blocks.len(), 1);
    let block = region_guard.blocks[0].clone();
    drop(region_guard);

    let block_guard = block.read();
    assert_eq!(block_guard.arguments.len(), 2);
    assert_eq!(block_guard.operations.len(), 2);
    let args = block_guard.arguments.clone();
    let ops = block_guard.operations.clone();
    drop(block_guard);

    // arith.addi 的 operands 应该指向 block 的两个 argument
    let addi = ops[0].read();
    assert_eq!(addi.name, "arith.addi");
    assert!(addi.operands[0] == args[0]);
    assert!(addi.operands[1] == args[1]);
    assert_eq!(addi.results.len(), 1);
    assert_eq!(addi.results[0].read().ty.read().display(), "i32");
    assert!(addi.parent.as_ref().unwrap() == &block);
}

#[test]
fn lowers_multi_result_bindings() {
    let src = r#""builtin.module"() ({
      ^bb0:
        %0:2 = "test.multi"() : () -> (i32, i64)
        "test.use"(%0#1) : (i64) -> ()
    }) : () -> ()"#;
    let (_context, top) = lower(src);
    let block = first_block(&top[0]);
    let ops = block.read().operations.clone();

    let multi = ops[0].read();
    assert_eq!(multi.results.len(), 2);
    // %0:2 的第二个 result 编号是 1
    assert_eq!(multi.results[1].read().result_number, 1);

    // %0#1 应该解析到第二个 result
    let use_op = ops[1].read();
    assert!(use_op.operands[0] == multi.results[1]);
}

#[test]
fn lowers_attributes_and_location() {
    let src = r#""builtin.module"() ({
      ^bb0:
        "test.op"() {n = 42 : i32, flag = true, name = "x"} : () -> () loc("a.mlir":1:2)
    }) : () -> ()"#;
    let (_context, top) = lower(src);
    let block = first_block(&top[0]);
    let op = block.read().operations[0].read();

    assert_eq!(op.attributes["n"].read().display(), "42 : i32");
    assert_eq!(op.attributes["flag"].read().display(), "true");
    assert_eq!(op.attributes["name"].read().display(), "\"x\"");
    assert_eq!(op.location.as_ref().unwrap().read().display(), "loc(\"a.mlir\":1:2)");
}

#[test]
fn reports_undefined_value() {
    let src = r#""builtin.module"() ({
      ^bb0:
        "test.op"(%missing) : (i32) -> ()
    }) : () -> ()"#;
    let ast = parse_module(src).expect("parse");
    let mut context = Context::new();

    match lower_module(&ast, &mut context) {
        Ok(_) => panic!("expected lowering error"),
        Err(MlirError::Lower { message }) => {
            assert!(message.contains("undefined value"), "{message}");
        }
        Err(other) => panic!("unexpected error: {other}"),
    }
}

#[test]
fn reports_operand_type_count_mismatch() {
    let src = r#""builtin.module"() ({
      ^bb0(%a: i32):
        "test.op"(%a) : () -> ()
    }) : () -> ()"#;
    let ast = parse_module(src).expect("parse");
    let mut context = Context::new();

    match lower_module(&ast, &mut context) {
        Ok(_) => panic!("expected lowering error"),
        Err(MlirError::Lower { message }) => {
            assert!(message.contains("operand count"), "{message}");
        }
        Err(other) => panic!("unexpected error: {other}"),
    }
}

#[test]
fn lowers_shaped_and_index_types() {
    let src = r#""builtin.module"() ({
      ^bb0:
        %0, %1 = "test.shaped"() : () -> (tensor<2x?xf32>, memref<?x4xi32>)
        %2, %3 = "test.more"() : () -> (index, tensor<index>)
    }) : () -> ()"#;
    let (_context, top) = lower(src);
    let block = first_block(&top[0]);
    let ops = block.read().operations.clone();

    let shaped = ops[0].read();
    assert_eq!(shaped.results[0].read().ty.read().display(), "tensor<2x?xf32>");
    assert_eq!(shaped.results[1].read().ty.read().display(), "memref<?x4xi32>");

    let more = ops[1].read();
    assert_eq!(more.results[0].read().ty.read().display(), "index");
    assert_eq!(more.results[1].read().ty.read().display(), "tensor<index>");
}

#[test]
fn lowers_affine_map_attributes() {
    let src = r#""builtin.module"() ({
      ^bb0:
        "test.op"() {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d1, d0)>]} : () -> ()
    }) : () -> ()"#;

    let (_context, top) = lower(src);
    let block = first_block(&top[0]);
    let op = block.read().operations[0].clone();
    let attrs = op.read().attributes.clone();
    let maps = attrs.get("indexing_maps").expect("indexing_maps").read();
    let array = maps.data_ref::<crate::ir::ArrayAttr>().expect("array attr");

    assert_eq!(array.values.len(), 2);
    assert_eq!(array.values[0].read().display(), "affine_map<(d0, d1) -> (d0, d1)>");
    assert_eq!(array.values[1].read().display(), "affine_map<(d0, d1) -> (d1, d0)>");
}

#[test]
fn lowers_linalg_iterator_type_attributes() {
    let src = r#""builtin.module"() ({
      ^bb0:
        "test.op"() {iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<reduction>]} : () -> ()
    }) : () -> ()"#;

    let (context, top) = lower(src);
    let block = first_block(&top[0]);
    let op = block.read().operations[0].clone();
    let attrs = op.read().attributes.clone();
    let iterator_types = attrs.get("iterator_types").expect("iterator_types").read();
    let array = iterator_types.data_ref::<crate::ir::ArrayAttr>().expect("array attr");

    assert_eq!(array.values.len(), 2);
    assert_eq!(array.values[0].read().display(), "#linalg.iterator_type<parallel>");
    assert_eq!(array.values[1].read().display(), "#linalg.iterator_type<reduction>");
    assert!(context.dialect("linalg").is_some());
}
