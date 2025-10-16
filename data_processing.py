import pandas as pd  
import numpy as np  
import os  
import glob  
from datetime import datetime, timedelta  
from sklearn.preprocessing import StandardScaler  
import warnings  
warnings.filterwarnings('ignore')  
  
class WindowLevelFaultDetectionDataProcessorOptimized:  
    def __init__(self, device_data_dir, workorder_file, window_size=30, fault_threshold=0.5, output_dir='./data/'):  
        """  
        窗口级别故障检测数据处理器 - 优化版本  
        结合故障比例阈值和高效数据保存  
          
        Args:  
            device_data_dir: 设备数据目录路径  
            workorder_file: 工单Excel文件路径  
            window_size: 时间窗口大小（分钟）  
            fault_threshold: 故障比例阈值（0-1之间）  
            output_dir: 输出目录路径  
        """  
        self.device_data_dir = device_data_dir  
        self.workorder_file = workorder_file  
        self.window_size = window_size  
        self.fault_threshold = fault_threshold  
        self.output_dir = output_dir  
        os.makedirs(output_dir, exist_ok=True)  
          
    def load_workorder_data(self):  
        """加载工单数据"""  
        print("加载工单数据...")  
        workorder_df = pd.read_excel(self.workorder_file)  
        workorder_df['开始时间'] = pd.to_datetime(workorder_df['开始时间'])  
        workorder_df['结束时间'] = pd.to_datetime(workorder_df['结束时间'])  
        print(f"工单记录总数: {len(workorder_df)}")  
        return workorder_df  
      
    def create_point_level_labels(self, device_data, device_id, workorder_df):  
        """为每个时间点创建标签"""  
        device_data['label'] = 0  # 默认为正常  
        fault_count = 0  
          
        # 筛选该设备的工单记录  
        device_workorders = workorder_df[workorder_df['deviceID'].astype(str) == str(device_id)]  
          
        for _, fault_record in device_workorders.iterrows():  
            # 提取故障上报时间前30分钟作为故障特征  
            fault_report_time = fault_record['开始时间']  
            fault_start_time = fault_report_time - timedelta(minutes=30)  
            fault_end_time = fault_record['结束时间']  
              
            # 标记故障时段（包括前30分钟和整个故障期间）  
            fault_mask = (device_data['date'] >= fault_start_time) & (device_data['date'] <= fault_end_time)  
            device_data.loc[fault_mask, 'label'] = 1  
            fault_count += fault_mask.sum()  
          
        return device_data, fault_count  
      
    def create_window_level_dataset_with_threshold(self, device_data, device_id):  
        """创建窗口级别数据集 - 修正版本"""  
        windows = []  
        labels = []  
        device_ids = []  
        
        # 确保数据格式正确  
        if 'date' not in device_data.columns:  
            print(f"警告: 设备 {device_id} 数据中没有date列")  
            return None, None, None  
        
        # 获取传感器列（排除date列）  
        sensor_cols = [col for col in device_data.columns if col not in ['date', 'label']]  
        
        print(f"设备 {device_id}: 传感器列数 = {len(sensor_cols)}")  
        
        # 创建点级别标签  
        device_data_with_labels = self.create_point_level_labels(device_data, device_id)  
        
        if device_data_with_labels is None:  
            return None, None, None  
        
        fault_count = device_data_with_labels['label'].sum()  
        print(f"设备 {device_id}: 故障时间点数 = {fault_count}")  
        
        # 使用滑动窗口提取数据  
        window_count = 0  
        fault_window_count = 0  
        
        for i in range(len(device_data_with_labels) - self.window_size + 1):  
            window_data = device_data_with_labels.iloc[i:i+self.window_size]  
            
            # 提取传感器数据（确保只包含数值列）  
            sensor_data = window_data[sensor_cols].values  
            
            # 检查数据类型  
            if sensor_data.dtype == 'object':  
                print(f"警告: 设备 {device_id} 窗口 {i} 包含非数值数据")  
                continue  
            
            # 计算窗口内故障时间点的比例  
            fault_points_in_window = window_data['label'].sum()  
            fault_ratio = fault_points_in_window / self.window_size  
            
            # 只有当故障比例超过阈值时，才标记为故障窗口  
            window_label = 1 if fault_ratio >= self.fault_threshold else 0  
            
            # 展平传感器数据  
            flattened_data = sensor_data.flatten()  
            
            windows.append(flattened_data)  
            labels.append(window_label)  
            device_ids.append(device_id)  
            
            window_count += 1  
            if window_label == 1:  
                fault_window_count += 1  
        
        print(f"设备 {device_id}: 生成 {window_count} 个窗口")  
        print(f"  - 正常窗口: {window_count - fault_window_count}")  
        print(f"  - 故障窗口: {fault_window_count}")  
        
        return np.array(windows), np.array(labels), np.array(device_ids) 
        
    def process_all_devices(self):  
        """处理所有设备数据"""  
        print("开始处理所有设备数据...")  
          
        # 加载工单数据  
        workorder_df = self.load_workorder_data()  
          
        # 获取所有设备文件  
        device_files = glob.glob(os.path.join(self.device_data_dir, "device_*.csv"))  
        print(f"找到 {len(device_files)} 个设备文件\n")  
          
        all_windows = []  
        all_labels = []  
        all_device_ids = []  
        sensor_cols = None  
          
        for device_file in device_files:  
            print(f"处理文件: {device_file}")  
              
            # 从文件名提取设备ID  
            device_id = os.path.basename(device_file).replace('device_', '').replace('.csv', '')  
              
            # 读取设备数据  
            device_data = pd.read_csv(device_file)  
            device_data['date'] = pd.to_datetime(device_data.iloc[:, 0])  # 第一列作为时间戳  
              
            # 获取传感器列名（排除第一列时间戳）  
            if sensor_cols is None:  
                sensor_cols = device_data.columns[1:].tolist()  
              
            # 创建点级别标签  
            device_data, fault_count = self.create_point_level_labels(device_data, device_id, workorder_df)  
              
            # 创建窗口级别数据集（使用故障比例阈值）  
            windows, labels, device_ids = self.create_window_level_dataset_with_threshold(device_data, device_id)  
              
            # 统计信息  
            normal_windows = np.sum(labels == 0)  
            fault_windows = np.sum(labels == 1)  
              
            print(f"设备 {device_id}: 故障时间点数 = {fault_count}")  
            print(f"设备 {device_id}: 生成 {len(windows)} 个窗口")  
            print(f"  - 正常窗口: {normal_windows}")  
            print(f"  - 故障窗口: {fault_windows}\n")  
              
            # 收集所有数据  
            all_windows.append(windows)  
            all_labels.append(labels)  
            all_device_ids.extend(device_ids)  
          
        # 合并所有设备数据  
        if all_windows:  
            combined_windows = np.vstack(all_windows)  
            combined_labels = np.hstack(all_labels)  
            return combined_windows, combined_labels, all_device_ids, sensor_cols  
        else:  
            return None, None, None, None  
      
    def save_window_level_data_optimized(self, windows, labels, device_ids, sensor_cols):  
        """使用原始代码的高效方法保存窗口级别数据"""  
        os.makedirs(self.output_dir, exist_ok=True)  
          
        # 使用高效的重塑方法（基于原始代码）  
        num_windows, window_features = windows.shape  
        num_sensors = len(sensor_cols)  
          
        print(f"开始保存窗口数据...")  
        print(f"窗口数量: {num_windows}")  
        print(f"每个窗口特征数: {window_features}")  
        print(f"传感器数量: {num_sensors}")  
          
        # 重塑窗口数据为 (num_windows, window_size, num_sensors)  
        reshaped_windows = windows.reshape(num_windows, self.window_size, num_sensors)  
          
        # 创建列名：为每个时间步和传感器组合创建列名  
        column_names = ['date']  
        for t in range(self.window_size):  
            for s, sensor in enumerate(sensor_cols):  
                column_names.append(f"{sensor}_t{t}")  
        column_names.extend(['device_id', 'label'])  
          
        # 创建DataFrame（使用批处理避免内存问题）  
        batch_size = 1000  # 每批处理1000个窗口  
        output_file = os.path.join(self.output_dir, 'window_level_fault_detection_data_optimized.csv')  
          
        for batch_start in range(0, num_windows, batch_size):  
            batch_end = min(batch_start + batch_size, num_windows)  
            batch_windows = reshaped_windows[batch_start:batch_end]  
            batch_labels = labels[batch_start:batch_end]  
            batch_device_ids = device_ids[batch_start:batch_end]  
              
            # 创建批次数据  
            batch_data = []  
            for i in range(len(batch_windows)):  
                row_data = [f"window_{batch_start + i}"]  # 使用窗口索引作为时间戳  
                  
                # 添加传感器数据（展平）  
                window_flat = batch_windows[i].flatten()  
                row_data.extend(window_flat)  
                  
                # 添加设备ID和标签  
                row_data.extend([batch_device_ids[i], batch_labels[i]])  
                  
                batch_data.append(row_data)  
              
            # 创建DataFrame  
            batch_df = pd.DataFrame(batch_data, columns=column_names)  
              
            # 保存数据（第一批写入头部，后续批次追加）  
            mode = 'w' if batch_start == 0 else 'a'  
            header = batch_start == 0  
            batch_df.to_csv(output_file, mode=mode, header=header, index=False)  
              
            print(f"已保存批次 {batch_start//batch_size + 1}/{(num_windows-1)//batch_size + 1}")  
          
        # 计算统计信息  
        total_windows = len(labels)  
        normal_windows = np.sum(labels == 0)  
        fault_windows = np.sum(labels == 1)  
        fault_ratio = fault_windows / total_windows if total_windows > 0 else 0  
          
        stats = {  
            'total_windows': total_windows,  
            'normal_windows': normal_windows,  
            'fault_windows': fault_windows,  
            'fault_ratio': fault_ratio,  
            'fault_threshold': self.fault_threshold  
        }  
          
        # 保存统计信息  
        stats_file = os.path.join(self.output_dir, 'optimized_data_statistics.json')  
        import json  
        with open(stats_file, 'w', encoding='utf-8') as f:  
            json.dump(stats, f, ensure_ascii=False, indent=2, default=str)  
          
        print(f"窗口级别数据已保存到: {output_file}")  
        return output_file, stats  
  
def main():  
    # 配置参数  
    device_data_dir = "./device_group/device_group"  # 设备数据目录  
    workorder_file = "./faults_records_with_deviceID.xlsx"  # 工单文件  
    output_dir = "./outputs/"  # 输出目录   
    window_size = 30  # 30分钟窗口  
    fault_threshold = 0.5  # 50%故障比例阈值  
      
    try:  
        # 创建数据处理器  
        processor = WindowLevelFaultDetectionDataProcessorOptimized(  
            device_data_dir=device_data_dir,  
            workorder_file=workorder_file,  
            window_size=window_size,  
            fault_threshold=fault_threshold,  
            output_dir=output_dir  
        )  
          
        # 处理所有设备数据  
        windows, labels, device_ids, sensor_cols = processor.process_all_devices()  
          
        if windows is not None:  
            # 使用优化的方法保存窗口级别数据  
            output_file, stats = processor.save_window_level_data_optimized(windows, labels, device_ids, sensor_cols)  
              
            print(f"\n窗口级别数据处理完成！")  
            print(f"使用故障比例阈值: {fault_threshold}")  
            print(f"输出文件: {output_file}")  
            print(f"窗口总数: {stats['total_windows']}")  
            print(f"正常窗口: {stats['normal_windows']}")  
            print(f"故障窗口: {stats['fault_windows']}")  
            print(f"故障比例: {stats['fault_ratio']:.3f}")  
        else:  
            print("数据处理失败，没有生成窗口数据")  
              
    except Exception as e:  
        print(f"数据处理失败: {e}")  
        import traceback  
        traceback.print_exc()  
  
if __name__ == '__main__':  
    main()