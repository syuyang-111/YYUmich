import os
import sys
import argparse
import time
import yaml
from pathlib import Path
from ultralytics import YOLO
import json


def parse_args():
    parser = argparse.ArgumentParser(description='YOLOv8训练和评估脚本')

    # ✅ 直接默认使用你的 best.pt
    parser.add_argument('--model', type=str,
                        default='/home/fyp22_yuyang_sun/XJTLUdatasyy/YOLO/runs/detect/yoloyolo11l.pt_20260504_161039/weights/best.pt',
                        help='YOLOv8模型文件路径')

    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--output-name', type=str, default=None)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--no-train', action='store_true')
    parser.add_argument('--weights', type=str, default=None)
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--save-dir', type=str, default='../results')

    return parser.parse_args()


def create_save_dir(save_dir):
    save_path = Path(save_dir)
    if not save_path.exists():
        save_path.mkdir(parents=True)
    return save_path


def train_model(args):
    model_path = args.model

    if not os.path.exists(model_path):
        print(f"错误: 未找到模型文件 {model_path}")
        sys.exit(1)

    model = YOLO(model_path)

    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    if args.output_name:
        output_name = args.output_name
    else:
        output_name = f"yolo_finetune_{timestamp}"

    print(f"开始训练模型（基于已有 best.pt 微调）...")
    print(f"数据集: /home/fyp22_yuyang_sun/XJTLUdatasyy/XJTLU/yool1.yaml")

    # ✅ 替换为你的新 YAML（已包含 merged val）
    results = model.train(
        data='/home/fyp22_yuyang_sun/XJTLUdatasyy/XJTLU/yool1.yaml',
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=output_name,
        patience=args.patience,
        device=args.device,
        workers=args.workers
    )

    best_weights_path = str(Path(results.save_dir) / 'weights' / 'best.pt')
    print(f"训练完成，最佳模型保存在: {best_weights_path}")

    return best_weights_path, output_name


def evaluate_model(model_path, output_name, save_dir):
    print(f"\n开始评估模型表现...")

    model = YOLO(model_path)

    # ✅ 同一个 YAML（val 已经是 train+val merged）
    data_yaml_path = '/home/fyp22_yuyang_sun/XJTLUdatasyy/XJTLU/yool1.yaml'

    with open(data_yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)

    metrics = model.val(data=data_yaml_path)

    results = {}
    results['mAP50'] = float(metrics.box.map50)
    results['mAP50-95'] = float(metrics.box.map)
    results['precision'] = float(metrics.box.mp)
    results['recall'] = float(metrics.box.mr)
    results['f1_score'] = float(metrics.box.f1)

    print(f"\n评估结果:")
    print(f"mAP@0.5: {results['mAP50']:.4f}")
    print(f"mAP@0.5-0.95: {results['mAP50-95']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1 Score: {results['f1_score']:.4f}")

    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    results_file = os.path.join(
        save_dir,
        f"{output_name}_results_{timestamp}.json"
    )

    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4)

    print(f"结果已保存到: {results_file}")

    return results


def main():
    args = parse_args()
    save_dir = create_save_dir(args.save_dir)

    if args.weights and (os.path.exists(args.weights) or args.no_train):
        model_path = args.weights
        output_name = os.path.basename(model_path).split('.')[0]
        print(f"跳过训练，使用已有模型: {model_path}")
    elif not args.no_train:
        model_path, output_name = train_model(args)
    else:
        print("错误: 未指定模型权重但设置了跳过训练")
        sys.exit(1)

    evaluate_model(
        model_path=model_path,
        output_name=output_name,
        save_dir=save_dir
    )

    print("\n所有评估完成！")


if __name__ == "__main__":
    main()