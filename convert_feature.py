from rknn.api import RKNN

print('--> 初始化 RKNN...')
rknn = RKNN(verbose=True)

print('--> 配置模型参数...')
rknn.config(target_platform='rk3588')
print('    ✅ 配置完成')

print('--> 加载 ONNX 模型...')
# ✅ 注意：模型名改成你清洗后的干净版本
ret = rknn.load_onnx(model='feature_extractor_resnet_clean.onnx')
if ret != 0:
    print('    ❌ 加载失败')
    exit(1)
print('    ✅ 加载完成')

print('--> 正在构建 RKNN 模型（FP16），请耐心等待...')
ret = rknn.build(do_quantization=False)
if ret != 0:
    print('    ❌ 构建失败')
    exit(1)
print('    ✅ 构建完成')

print('--> 导出 RKNN 模型...')
ret = rknn.export_rknn('feature_extractor.rknn')
if ret != 0:
    print('    ❌ 导出失败')
    exit(1)
print('    ✅ feature_extractor.rknn 导出成功！')

rknn.release()
print('\n所有步骤完成！')