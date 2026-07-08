import onnx
from onnx import helper

model_path = r'D:\YOLO_Project\feature_extractor.onnx'
model = onnx.load(model_path)

for node in model.graph.node:
    if node.op_type == 'Conv':
        new_attrs = []
        has_dilations = False
        has_strides = False

        # 1. 删除可能存在的 dilations 属性（如果值为 [1,1]）
        for attr in node.attribute:
            if attr.name == 'dilations':
                if list(attr.ints) == [1, 1]:
                    print(f"  移除 {node.name} 的 dilations 属性（值为默认值 [1,1]）")
                    continue  # 跳过这个属性
                else:
                    has_dilations = True
                    new_attrs.append(attr)
            else:
                # 2. 规范化其他属性
                if attr.name == 'strides' and len(attr.ints) != 2:
                    print(f"  修复 {node.name} 的 strides 属性（长度不正确）")
                    # 强制设置为默认值 [1, 1]
                    new_attrs.append(helper.make_attribute('strides', [1, 1]))
                    has_strides = True
                else:
                    new_attrs.append(attr)

        # 3. 如果原本没有 strides 属性，显式添加默认值 [1, 1]
        if not has_strides and not any(a.name == 'strides' for a in new_attrs):
            print(f"  为 {node.name} 补全 strides 属性")
            new_attrs.append(helper.make_attribute('strides', [1, 1]))

        # 替换节点的属性列表
        del node.attribute[:]
        node.attribute.extend(new_attrs)

# 验证并保存
onnx.checker.check_model(model)
onnx.save(model, model_path)
print(f"\n✅ 修复完成，已覆盖保存: {model_path}")