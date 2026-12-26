import os
import json
import argparse
import pandas as pd
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description='合并和比较YOLOv8模型评估结果')
    parser.add_argument('--results-dir', type=str, default='../results', 
                        help='包含结果JSON文件的目录')
    parser.add_argument('--output', type=str, default='model_comparison.xlsx', 
                        help='输出Excel文件的路径')
    
    return parser.parse_args()

def load_results(results_dir):
    """加载目录中的所有结果文件"""
    results = []
    
    results_path = Path(results_dir)
    if not results_path.exists():
        print(f"错误: 目录 {results_dir} 不存在")
        return results
    
    for file_path in results_path.glob("*.json"):
        try:
            # 从文件名解析模型和数据集信息
            filename = file_path.stem
            parts = filename.split('_')
            
            # 尝试提取模型名称和数据集名称
            model_name = parts[0] if len(parts) > 0 else "unknown"
            dataset_name = "unknown"
            for part in parts:
                if part in ['frozenVegetable', 'duanyabo']:
                    dataset_name = part
                    break
            
            # 加载结果数据
            with open(file_path, 'r') as f:
                result_data = json.load(f)
            
            # 添加模型和数据集信息
            result_data['model'] = model_name
            result_data['dataset'] = dataset_name
            result_data['file'] = str(file_path)
            
            results.append(result_data)
            print(f"已加载: {file_path}")
        except Exception as e:
            print(f"加载 {file_path} 失败: {str(e)}")
    
    return results

def create_comparison_table(results):
    """创建比较表格"""
    if not results:
        print("没有找到结果文件")
        return None
    
    # 将结果转换为DataFrame
    df = pd.DataFrame(results)
    
    # 重命名列以便更好理解
    column_mapping = {
        'mAP50': 'AP@0.5',
        'mAP50-95': 'AP@0.5-0.95',
        'precision': 'Precision',
        'recall': 'Recall (AR@0.5)',
        'f1_score': 'F1 Score',
    }
    
    df = df.rename(columns=column_mapping)
    
    # 选择要显示的列
    display_columns = ['model', 'dataset', 'AP@0.5', 'AP@0.5-0.95', 
                       'Precision', 'Recall (AR@0.5)', 'F1 Score']
    
    # 筛选并排序结果
    df = df[display_columns]
    df = df.sort_values(['model', 'dataset'])
    
    return df

def main():
    args = parse_args()
    
    # 加载结果
    results = load_results(args.results_dir)
    
    # 创建比较表格
    comparison_df = create_comparison_table(results)
    
    if comparison_df is not None:
        # 显示表格
        print("\n模型性能比较:")
        print(comparison_df.to_string(index=False))
        
        # 保存为Excel
        output_path = args.output
        comparison_df.to_excel(output_path, index=False)
        print(f"\n比较结果已保存至: {output_path}")

if __name__ == "__main__":
    main()
