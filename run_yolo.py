import os
import sys
import subprocess
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='YOLOv8训练和评估启动器')
    parser.add_argument('--model', type=str, default='n', choices=['n', 'm', 'l', 'x'], 
                        help='YOLOv8模型类型: n(nano), m(medium), l(large), x(xlarge)')
    parser.add_argument('--epochs', type=int, default=100, help='训练的轮数')
    parser.add_argument('--batch', type=int, default=16, help='批次大小')
    parser.add_argument('--output-name', type=str, default=None, 
                        help='输出模型的名称')
    parser.add_argument('--no-train', action='store_true', help='跳过训练过程，直接评估')
    parser.add_argument('--weights', type=str, default=None, 
                        help='模型权重路径，用于评估')
    parser.add_argument('--device', type=str, default='0', help='设备选择，例如0, 1, cpu')
    return parser.parse_args()

def check_requirements():
    """检查是否安装了必要的包"""
    try:
        import ultralytics
        print("✓ ultralytics 已安装")
    except ImportError:
        print("安装 ultralytics 包...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
    
    try:
        import pandas
        print("✓ pandas 已安装")
    except ImportError:
        print("安装 pandas 包...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pandas"])
    
    try:
        import openpyxl
        print("✓ openpyxl 已安装")
    except ImportError:
        print("安装 openpyxl 包...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "openpyxl"])

def main():
    args = parse_args()
    
    # 检查依赖项
    print("检查必要的Python包...")
    check_requirements()
    
    # 构建命令行参数
    cmd_args = [
        sys.executable,
        "train_and_evaluate.py",
        f"--model={args.model}",
        f"--epochs={args.epochs}",
        f"--batch={args.batch}",
        f"--device={args.device}",
    ]
    
    if args.output_name:
        cmd_args.append(f"--output-name={args.output_name}")
    
    if args.no_train:
        cmd_args.append("--no-train")
    
    if args.weights:
        cmd_args.append(f"--weights={args.weights}")
    
    # 运行训练和评估脚本
    print("\n启动YOLOv8训练和评估...")
    print(f"命令: {' '.join(cmd_args)}\n")
    subprocess.call(cmd_args)

if __name__ == "__main__":
    main()
