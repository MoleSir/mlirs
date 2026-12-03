from mlir.ir import RankedTensorType, ShapedType, F32Type, IntegerType, StringAttr
from mlir.dialects import func, tensor


func.call()

func.FuncOp
ShapedType.get_dynamic_size()
RankedTensorType.shape

IntegerType.get()
IntegerType.get_signed()

tensor.ExtractOp
tensor.InsertOp

tensor.extract()
tensor.empty
tensor.from_elements()