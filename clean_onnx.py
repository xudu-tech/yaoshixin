import onnx
from onnx import helper

# 输入你的原始 ONNX 模型路径
model_path = r'D:\YOLO_Project\feature_extractor_resnet.onnx'
output_path = r'D:\YOLO_Project\feature_extractor_resnet_clean.onnx'

model = onnx.load(model_path)
cleaned_count = 0

for node in model.graph.node:
    if node.op_type == 'Conv':
        # 移除所有 dilations 属性
        new_attrs = [attr for attr in node.attribute if attr.name != 'dilations']
        if len(new_attrs) != len(node.attribute):
            del node.attribute[:]
            node.attribute.extend(new_attrs)
            cleaned_count += 1

onnx.checker.check_model(model)
onnx.save(model, output_path)
print(f'清洗完成 共处理了 {cleaned_count} 个卷积节点，模型已保存至: {output_path}')