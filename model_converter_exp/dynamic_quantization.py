from onnxruntime.quantization import quantize_dynamic, QuantType

model_fp32 = './models/pre.onnx'
model_int8 = './models/dynamic_quantized.onnx'

# Quantize
quantize_dynamic(model_fp32, model_int8, weight_type=QuantType.QUInt8)