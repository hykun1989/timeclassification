import pandas as pd  
import numpy as np  
import os  
import glob  
from datetime import datetime, timedelta  
from sklearn.preprocessing import StandardScaler  
import warnings  
warnings.filterwarnings('ignore')  
  
class WindowLevelFaultDetectionDataProcessorFixed:  
    def __init__(self, device_data_dir, workorder_file, window_size=30, fault_threshold=0.5, output_dir='./data/'):  
        """  
        窗口级别故障检测数据处理器 - 修正版本  
        解决created列名和数据类型问题  
          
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
      
    def process_device_data(self, device_file):  
        """处理单个设备文件 - 修正版本"""  
        try:  
            # 读取设备数据  
            device_data = pd.read_csv(device_file)  
            print(f"原始数据形状: {device_data.shape}")  
            print(f"原始列名: {list(device_data.columns[:5])}...")  # 显示前5列  
              
            # 确保第一列是时间戳，重命名为date  
            if device_data.columns[0] == 'created':  
                device_data = device_data.rename(columns={'created': 'date'})  
                print("已将'created'列重命名为'date'")  
            elif device_data.columns[0] != 'date':  
                # 如果第一列不是created也不是date，假设它是时间戳列  
                device_data = device_data.rename(columns={device_data.columns[0]: 'date'})  
                print(f"已将'{device_data.columns[0]}'列重命名为'date'")  
              
            # 转换时间戳  
            device_data['date'] = pd.to_datetime(device_data['date'])  
              
            # 获取传感器列（排除时间戳列和任何非数值列）  
            potential_sensor_cols = device_data.columns[1:].tolist()  # 除第一列外的所有列  
            sensor_cols = []  
              
            for col in potential_sensor_cols:  
                # 检查列是否为数值类型或可以转换为数值类型  
                try:  
                    pd.to_numeric(device_data[col], errors='raise')  
                    sensor_cols.append(col)  
                except (ValueError, TypeError):  
                    print(f"跳过非数值列: {col}")  
                    continue  
              
            print(f"识别到 {len(sensor_cols)} 个传感器列")  
            print(f"传感器列示例: {sensor_cols[:3]}...")  
              
            # 确保传感器数据为数值类型  
            for col in sensor_cols:  
                device_data[col] = pd.to_numeric(device_data[col], errors='coerce')  
              
            # 删除包含NaN的行  
            initial_rows = len(device_data)  
            device_data = device_data.dropna()  
            if len(device_data) < initial_rows:  
                print(f"删除了 {initial_rows - len(device_data)} 行包含NaN的数据")  
              
            # 按时间排序  
            device_data = device_data.sort_values('date').reset_index(drop=True)  
              
            # 从文件名提取设备ID  
            device_id = os.path.basename(device_file).replace('device_', '').replace('.csv', '')  
              
            print(f"处理完成，数据形状: {device_data.shape}")  
            return device_data, device_id, sensor_cols  
              
        except Exception as e:  
            print(f"处理设备文件 {device_file} 时出错: {e}")  
            return None, None, None  
      
    def create_point_level_labels(self, device_data, device_id, workorder_df):  
        """为每个时间点创建标签"""  
        device_data['label'] = 0  # 默认为正常  
        fault_count = 0  
          
        # 筛选该设备的工单记录  
        device_workorders = workorder_df[workorder_df['deviceID'] == int(device_id)]  
          
        for _, fault_record in device_workorders.iterrows():  
            # 提取故障上报时间前30分钟作为故障特征  
            fault_report_time = fault_record['开始时间']  
            fault_start_time = fault_report_time - timedelta(minutes=30)  
            fault_end_time = fault_record['结束时间']  
              
            # 标记故障时段（包括前30分钟和整个故障期间）  
            fault_mask = (device_data['date'] >= fault_start_time) & (device_data['date'] <= fault_end_time)  
            device_data.loc[fault_mask, 'label'] = 1  
            fault_count += fault_mask.sum()  
          
        print(f"设备 {device_id}: 故障时间点数 = {fault_count}")  
        return device_data  
      
    def create_window_level_dataset_with_threshold(self, device_data, device_id):  
        """创建窗口级别数据集 - 使用故障比例阈值"""  
        windows = []  
        labels = []  
        device_ids = []  
          
        window_count = 0  
        fault_window_count = 0  
          
        # 使用滑动窗口提取数据  
        for i in range(len(device_data) - self.window_size + 1):  
            window_data = device_data.iloc[i:i+self.window_size]  
              
            # 计算窗口内故障时间点的比例  
            fault_points_in_window = window_data['label'].sum()  
            fault_ratio = fault_points_in_window / self.window_size  
              
            # 只有当故障比例超过阈值时，才标记为故障窗口  
            window_label = 1 if fault_ratio >= self.fault_threshold else 0  
              
            # 提取传感器数据（排除date和label列）  
            sensor_data = window_data.drop(['date', 'label'], axis=1).values.astype(np.float32)  
              
            # 展平窗口数据  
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
        device_files = glob.glob(os.path.join(self.device_data_dir, 'device_*.csv'))  
        print(f"找到 {len(device_files)} 个设备文件\n")  
          
        all_windows = []  
        all_labels = []  
        all_device_ids = []  
        sensor_cols = None  
          
        for device_file in device_files:  
            print(f"处理文件: {device_file}")  
              
            # 处理设备数据  
            device_data, device_id, current_sensor_cols = self.process_device_data(device_file)  
              
            if device_data is None:  
                continue  
              
            # 保存传感器列名（假设所有设备有相同的传感器）  
            if sensor_cols is None:  
                sensor_cols = current_sensor_cols  
              
            # 创建点级别标签  
            device_data = self.create_point_level_labels(device_data, device_id, workorder_df)  
              
            # 创建窗口级别数据集  
            windows, labels, device_ids = self.create_window_level_dataset_with_threshold(device_data, device_id)  
              
            if len(windows) > 0:  
                all_windows.append(windows)  
                all_labels.extend(labels)  
                all_device_ids.extend(device_ids)  
              
            print()  
          
        if all_windows:  
            # 合并所有设备的数据  
            combined_windows = np.vstack(all_windows)  
            combined_labels = np.array(all_labels)  
            combined_device_ids = np.array(all_device_ids)  
              
            return combined_windows, combined_labels, combined_device_ids, sensor_cols  
        else:  
            return None, None, None, None  
      
    def save_window_level_data_optimized(self, windows, labels, device_ids, sensor_cols):  
        """保存窗口级别数据 - 优化版本"""  
        print("开始保存窗口级别数据...")  
          
        # 计算数据维度  
        num_windows, total_features = windows.shape  
        num_sensors = len(sensor_cols)  
        time_steps = self.window_size  
          
        print(f"数据维度: {num_windows} 个窗口, 每个窗口 {total_features} 个特征")  
        print(f"传感器数量: {num_sensors}, 时间步数: {time_steps}")  
          
        # 生成列名  
        column_names = ['date']  # 窗口起始时间  
          
        # 为每个传感器的每个时间步生成列名  
        for sensor_idx, sensor in enumerate(sensor_cols):  
            for time_step in range(time_steps):  
                column_names.append(f"{sensor}_t{time_step}")  
          
        # 添加设备ID和标签列  
        column_names.extend(['device_id', 'label'])  
          
        print(f"生成 {len(column_names)} 个列名")  
          
        # 分批处理数据以避免内存问题  
        batch_size = 1000  
        output_file = os.path.join(self.output_dir, 'window_level_fault_detection_data_optimized.csv')  
          
        # 写入表头  
        with open(output_file, 'w') as f:  
            f.write(','.join(column_names) + '\n')  
          
        # 分批写入数据  
        for start_idx in range(0, num_windows, batch_size):  
            end_idx = min(start_idx + batch_size, num_windows)  
            batch_windows = windows[start_idx:end_idx]  
            batch_labels = labels[start_idx:end_idx]  
            batch_device_ids = device_ids[start_idx:end_idx]  
              
            # 创建批次数据框  
            batch_data = []  
            for i in range(len(batch_windows)):  
                row_data = ['2024-08-20 00:00:00']  # 占位符时间戳  
                row_data.extend(batch_windows[i].tolist())  
                row_data.extend([batch_device_ids[i], batch_labels[i]])  
                batch_data.append(row_data)  
              
            # 写入批次数据  
            with open(output_file, 'a') as f:  
                for row in batch_data:  
                    f.write(','.join(map(str, row)) + '\n')  
              
            print(f"已处理 {end_idx}/{num_windows} 个窗口")  
          
        # 计算统计信息  
        stats = {  
            'total_windows': num_windows,  
            'normal_windows': int(np.sum(labels == 0)),  
            'fault_windows': int(np.sum(labels == 1)),  
            'fault_ratio': float(np.mean(labels))  
        }  
          
        print(f"数据已保存到: {output_file}")  
        return output_file, stats  
  
def main():  
    # 配置文件路径  
    device_data_dir = "./device_group/device_group"  # 设备数据目录  
    workorder_file = "./faults_records_with_deviceID.xlsx"  # 工单文件  
    output_dir = "./outputs/"  # 输出目录   
    fault_threshold = 0.5  # 故障比例阈值  
      
    try:  
        # 创建数据处理器  
        processor = WindowLevelFaultDetectionDataProcessorFixed(  
            device_data_dir=device_data_dir,  
            workorder_file=workorder_file,  
            window_size=30,  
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