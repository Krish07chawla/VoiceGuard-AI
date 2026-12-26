from onnxruntime.quantization import quantize_dynamic,QuantType
from pathlib import Path
import sys
p=Path(sys.argv[1])
quantize_dynamic(str(p/'ishiki-fp32.onnx'),str(p/'ishiki-int8.onnx'),op_types_to_quantize=['MatMul','Gemm'],per_channel=False,weight_type=QuantType.QInt8)
print((p/'ishiki-int8.onnx').stat().st_size,flush=True)
