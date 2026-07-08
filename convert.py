import sys
import argparse
from rknn.api import RKNN

# 修改为你自己的校准集路径
DEFAULT_DATASET_PATH = './dataset.txt'
DEFAULT_RKNN_PATH = '../model/yolov8.rknn'
DEFAULT_QUANT = True

def parse_arg():
    parser = argparse.ArgumentParser(description="Convert ONNX to RKNN model")
    parser.add_argument("model_path", type=str, help="Path to ONNX model file")
    parser.add_argument("platform", type=str,
                        choices=['rk3562', 'rk3566', 'rk3568', 'rk3576', 'rk3588',
                                 'rv1126b', 'rv1109', 'rv1126', 'rk1808'],
                        help="Target platform")
    parser.add_argument("dtype", type=str, nargs='?', default='i8',
                        choices=['i8', 'u8', 'fp'],
                        help="Quantization type (default: i8)")
    parser.add_argument("output_path", type=str, nargs='?', default=DEFAULT_RKNN_PATH,
                        help="Output RKNN model path")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET_PATH,
                        help="Path to calibration dataset txt file")

    args = parser.parse_args()

    do_quant = args.dtype in ['i8', 'u8']
    return args.model_path, args.platform, do_quant, args.output_path, args.dataset

if __name__ == '__main__':
    model_path, platform, do_quant, output_path, dataset_path = parse_arg()

    # Create RKNN object
    rknn = RKNN(verbose=False)

    # Pre-process config
    print('--> Config model')
    rknn.config(mean_values=[[0, 0, 0]], std_values=[
                    [255, 255, 255]], target_platform=platform)
    print('done')

    # Load model
    print('--> Loading model')
    ret = rknn.load_onnx(model=model_path)
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # Build model
    print('--> Building model')
    print(f'--> 使用校准数据集: {dataset_path}')
    ret = rknn.build(do_quantization=do_quant, dataset=dataset_path)
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # Export rknn model
    print('--> Export rknn model')
    ret = rknn.export_rknn(output_path)
    if ret != 0:
        print('Export rknn model failed!')
        exit(ret)
    print('done')

    # Release
    rknn.release()