import pandas as pd  
import numpy as np  
from collections import defaultdict  
import os  
  
class WindowDataDownsampler:  
    def __init__(self, input_file, output_dir='./balanced_data/'):  
        """  
        窗口级别数据下采样器  
          
        Args:  
            input_file: 输入的窗口级别数据文件  
            output_dir: 输出目录  
        """  
        self.input_file = input_file  
        self.output_dir = output_dir  
        os.makedirs(output_dir, exist_ok=True)  
          
    def load_data(self):  
        """加载窗口级别数据"""  
        print(f"加载数据文件: {self.input_file}")  
        try:  
            # 分块读取大文件以节省内存  
            chunk_size = 10000  
            chunks = []  
            for chunk in pd.read_csv(self.input_file, chunksize=chunk_size):  
                chunks.append(chunk)  
              
            self.data = pd.concat(chunks, ignore_index=True)  
            print(f"数据加载完成，总窗口数: {len(self.data)}")  
            return True  
              
        except Exception as e:  
            print(f"数据加载失败: {e}")  
            return False  
      
    def analyze_data_distribution(self):  
        """分析每个设备的数据分布"""  
        print("\n分析数据分布...")  
          
        device_stats = {}  
        devices = self.data['device_id'].unique()  
          
        for device in devices:  
            device_data = self.data[self.data['device_id'] == device]  
            normal_count = len(device_data[device_data['label'] == 0])  
            fault_count = len(device_data[device_data['label'] == 1])  
              
            device_stats[device] = {  
                'normal': normal_count,  
                'fault': fault_count,  
                'total': len(device_data)  
            }  
              
            print(f"设备 {device}: 正常窗口 {normal_count}, 故障窗口 {fault_count}, 总计 {len(device_data)}")  
          
        return device_stats  
      
    def balance_data_per_device(self, device_stats):  
        """为每个设备平衡正常和故障数据"""  
        print("\n开始平衡数据...")  
          
        balanced_data_list = []  
        final_stats = {}  
          
        for device, stats in device_stats.items():  
            device_data = self.data[self.data['device_id'] == device]  
              
            normal_data = device_data[device_data['label'] == 0]  
            fault_data = device_data[device_data['label'] == 1]  
              
            fault_count = stats['fault']  
            normal_count = stats['normal']  
              
            if fault_count == 0:  
                # 如果没有故障数据，跳过该设备或保留少量正常数据  
                print(f"设备 {device}: 无故障数据，保留1000个正常样本")  
                # sampled_normal = normal_data.sample(n=min(150, len(normal_data)), random_state=42)  
                sampled_normal = normal_data.sample(n=150, random_state=42)  
                sampled_fault = pd.DataFrame()  # 空的故障数据  
                final_normal_count = len(sampled_normal)  
                final_fault_count = 0  
            else:  
                # 保留所有故障数据  
                sampled_fault = fault_data.copy()  
                  
                # 下采样正常数据，使其数量与故障数据相等  
                if normal_count > fault_count:  
                    sampled_normal = normal_data.sample(n=fault_count, random_state=42)  
                else:  
                    sampled_normal = normal_data.copy()  
                  
                final_normal_count = len(sampled_normal)  
                final_fault_count = len(sampled_fault)  
              
            # 合并该设备的平衡数据  
            device_balanced = pd.concat([sampled_normal, sampled_fault], ignore_index=True)  
            balanced_data_list.append(device_balanced)  
              
            final_stats[device] = {  
                'normal': final_normal_count,  
                'fault': final_fault_count,  
                'total': len(device_balanced)  
            }  
              
            print(f"设备 {device}: 平衡后 - 正常窗口 {final_normal_count}, 故障窗口 {final_fault_count}")  
          
        # 合并所有设备的平衡数据  
        balanced_data = pd.concat(balanced_data_list, ignore_index=True)  
          
        return balanced_data, final_stats  
      
    def save_balanced_data(self, balanced_data, stats):  
        """保存平衡后的数据"""  
        output_file = os.path.join(self.output_dir, 'balanced_window_fault_detection_data0925.csv')  
          
        print(f"\n保存平衡数据到: {output_file}")  
        balanced_data.to_csv(output_file, index=False)  
          
        # 保存统计信息  
        stats_file = os.path.join(self.output_dir, 'balanced_data_statistics.txt')  
        with open(stats_file, 'w', encoding='utf-8') as f:  
            f.write("平衡后数据统计信息\n")  
            f.write("=" * 50 + "\n\n")  
              
            total_normal = 0  
            total_fault = 0  
              
            for device, stat in stats.items():  
                f.write(f"设备 {device}:\n")  
                f.write(f"  正常窗口: {stat['normal']}\n")  
                f.write(f"  故障窗口: {stat['fault']}\n")  
                f.write(f"  总计: {stat['total']}\n\n")  
                  
                total_normal += stat['normal']  
                total_fault += stat['fault']  
              
            f.write(f"总计统计:\n")  
            f.write(f"  总正常窗口: {total_normal}\n")  
            f.write(f"  总故障窗口: {total_fault}\n")  
            f.write(f"  总窗口数: {total_normal + total_fault}\n")  
            f.write(f"  故障比例: {total_fault / (total_normal + total_fault):.3f}\n")  
          
        return output_file, stats_file  
      
    def process(self):  
        """执行完整的下采样处理流程"""  
        print("开始窗口级别数据下采样处理...")  
          
        # 1. 加载数据  
        if not self.load_data():  
            return None  
          
        # 2. 分析原始数据分布  
        original_stats = self.analyze_data_distribution()  
          
        # 3. 平衡数据  
        balanced_data, final_stats = self.balance_data_per_device(original_stats)  
          
        # 4. 保存结果  
        output_file, stats_file = self.save_balanced_data(balanced_data, final_stats)  
          
        # 5. 输出最终统计  
        print("\n" + "="*60)  
        print("数据平衡处理完成！")  
        print("="*60)  
          
        total_original = len(self.data)  
        total_balanced = len(balanced_data)  
          
        print(f"原始数据: {total_original} 个窗口")  
        print(f"平衡后数据: {total_balanced} 个窗口")  
        print(f"数据压缩比: {total_balanced/total_original:.3f}")  
          
        print(f"\n输出文件:")  
        print(f"  平衡数据: {output_file}")  
        print(f"  统计信息: {stats_file}")  
          
        # 详细统计输出  
        print(f"\n详细统计:")  
        total_normal = sum(stat['normal'] for stat in final_stats.values())  
        total_fault = sum(stat['fault'] for stat in final_stats.values())  
          
        for device, stat in final_stats.items():  
            print(f"设备 {device}: 正常 {stat['normal']}, 故障 {stat['fault']}")  
          
        print(f"\n总计: 正常 {total_normal}, 故障 {total_fault}")  
        print(f"故障比例: {total_fault/(total_normal + total_fault):.3f}")  
          
        return output_file  
  
def main():  
    # 配置文件路径
    input_file = './outputs/window_level_fault_detection_data_optimized.csv'  # 输入文件
    output_dir = './balanced_data/'  # 输出目录
      
    try:  
        # 创建下采样器
        downsampler = WindowDataDownsampler(input_file, output_dir)  

        # 执行处理
        result_file = downsampler.process()
          
        if result_file:
            print(f"\n处理成功！平衡后的数据已保存到: {result_file}")  
        else:  
            print("处理失败！")  
              
    except Exception as e:  
        print(f"处理过程中出现错误: {e}")  
        import traceback  
        traceback.print_exc()  
  
if __name__ == '__main__':  
    main()