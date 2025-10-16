# import os      
# import torch      
# import numpy as np      
# import pandas as pd      
# import pickle      
# from sklearn.preprocessing import StandardScaler      
# from exp.exp_anomaly_detection import Exp_Anomaly_Detection      
# import argparse      
      
# class AnomalyDetectionInference:      
#     def __init__(self, model_path, scaler_path=None):      
#         """      
#         异常检测推理类      
              
#         Args:      
#             model_path: 训练好的模型路径      
#             scaler_path: 标准化器保存路径（如果有的话）      
#         """      
#         self.model_path = model_path      
#         self.scaler_path = scaler_path      
#         self.model = None      
#         self.scaler = None      
#         self.threshold = 0.04  # 从训练输出中获取的阈值      
#         self.device = None     # 添加设备属性  
            
#     def create_args(self):  
#         """创建完整的args对象，包含所有必要参数"""  
#         args = argparse.Namespace()  
          
#         # 基本配置  
#         args.task_name = 'anomaly_detection'  
#         args.model = 'TimesNet'  
#         args.data = 'custom_anomaly'  
          
#         # GPU配置  
#         args.use_gpu = True  
#         args.gpu = 0  
#         args.gpu_type = 'cuda'  
#         args.use_multi_gpu = False  
#         args.devices = '0,1,2,3'  
          
#         # 模型参数  
#         args.seq_len   = 30  
#         args.pred_len  = 0  
#         args.label_len = 0  # 异常检测任务固定为0  
#         args.enc_in  = 196  
#         args.c_out   = 196  
#         args.d_model = 512 #256  
#         args.d_ff = 512 #512  
#         args.e_layers = 3  
#         args.batch_size = 16  
          
#         # 时间特征参数  
#         args.freq = 'h'  # 时间频率  
#         args.embed = 'timeF'  # 时间特征编码类型  
#         args.dropout = 0.1  # dropout率  
          
#         # 其他必要参数  
#         args.features = 'M'  
#         # args.anomaly_ratio = 0.438  
#         args.n_heads = 8  
#         args.d_layers = 1  
#         args.factor = 3  
#         args.activation = 'gelu'  
#         args.distil = True  
#         args.top_k = 5  
#         args.num_kernels = 6  
#         args.moving_avg = 25  
#         args.expand = 2  
#         args.d_conv = 4  
          
#         return args  
  
#     def load_model_and_scaler(self):      
#         """加载训练好的模型和标准化器"""      
#         # 创建完整的args对象  
#         args = self.create_args()  
          
#         # 创建实验对象      
#         exp = Exp_Anomaly_Detection(args)      
#         self.model = exp.model  
#         self.device = exp.device  # 获取模型所在设备  
          
#         # 加载模型权重      
#         if os.path.exists(self.model_path):      
#             checkpoint = torch.load(self.model_path, map_location=self.device)      
#             self.model.load_state_dict(checkpoint)      
#             print(f"模型已从 {self.model_path} 加载")      
#         else:      
#             raise FileNotFoundError(f"模型文件不存在: {self.model_path}")      
              
#         # 设置为评估模式      
#         self.model.eval()      
              
#         # 加载或创建标准化器      
#         if self.scaler_path and os.path.exists(self.scaler_path):      
#             with open(self.scaler_path, 'rb') as f:      
#                 self.scaler = pickle.load(f)      
#             print(f"标准化器已从 {self.scaler_path} 加载")      
#         else:      
#             print("警告: 未找到标准化器文件，将使用训练数据重新计算标准化参数")      
#             self.scaler = self._create_scaler_from_training_data()      
#             # 保存标准化器      
#             with open('./scaler.pkl', 'wb') as f:      
#                 pickle.dump(self.scaler, f)      
#             print("标准化器已保存到: ./scaler.pkl")      
      
#     def _create_scaler_from_training_data(self):      
#         """从训练数据重新创建标准化器"""      
#         # 这里需要访问训练数据来拟合scaler      
#         # 假设训练数据在balanced_data目录下      
#         train_data_path = "./balanced_data/balanced_window_fault_detection_data.csv"      
#         if os.path.exists(train_data_path):      
#             df = pd.read_csv(train_data_path)      
#             # 排除非数值列      
#             feature_cols = [col for col in df.columns       
#                            if col not in ['date', 'device_id', 'label'] and       
#                            not col.startswith('Unnamed')]      
#             data = df[feature_cols].values.astype(np.float32)      
#             scaler = StandardScaler()      
#             scaler.fit(data)      
#             return scaler      
#         else:      
#             raise FileNotFoundError("无法找到训练数据文件来创建标准化器")      
      
#     def preprocess_test_data(self, data):      
#         """预处理测试数据 - 修正版本，正确处理设备匹配"""      
#         # 确保数据是30x196的格式      
#         if data.shape != (30, 196):      
#             raise ValueError(f"期望数据形状为(30, 196)，但得到{data.shape}")      
              
#         # 展平数据进行标准化      
#         flattened_data = data.flatten().reshape(1, -1)      
#         normalized_data = self.scaler.transform(flattened_data)      
          
#         # 重新塑形为30x196      
#         reshaped_data = normalized_data.reshape(30, 196)      
          
#         # 转换为PyTorch张量并添加批次维度      
#         tensor_data = torch.FloatTensor(reshaped_data).unsqueeze(0)  # (1, 30, 196)      
          
#         # 关键修正：将数据移动到模型所在的设备  
#         if self.model is not None:  
#             tensor_data = tensor_data.to(self.device)  
              
#         return tensor_data      
      
#     def predict(self, data):  
#         """对单个样本进行预测"""  
#         try:  
#             # 预处理数据  
#             tensor_data = self.preprocess_test_data(data)  
            
#             # 模型推理 - 修正：直接调用异常检测方法  
#             with torch.no_grad():  
#                 self.model.eval()  
#                 # 对于异常检测任务，直接调用anomaly_detection方法  
#                 reconstruction = self.model.anomaly_detection(tensor_data)  
                
#             # 计算重构误差  
#             mse_loss = torch.nn.MSELoss()  
#             reconstruction_error = mse_loss(reconstruction, tensor_data).item()  
            
#             # 判断是否异常  
#             is_anomaly = reconstruction_error > self.threshold  
            
#             return {  
#                 'reconstruction_error': reconstruction_error,  
#                 'is_anomaly': is_anomaly,  
#                 'threshold': self.threshold  
#             }  
            
#         except Exception as e:  
#             print(f"预测过程中出错: {e}")  
#             return None      
      
#     def batch_predict(self, normal_data_dir, abnormal_data_dir):      
#         """批量预测两个目录下的所有CSV文件 - 修正版本"""      
#         results = {      
#             'normal': [],      
#             'abnormal': []      
#         }      
          
#         # 处理正常数据目录      
#         print(f"检查正常数据目录: {normal_data_dir}")  
#         print(f"目录存在: {os.path.exists(normal_data_dir)}")  
#         if os.path.exists(normal_data_dir):  
#             files = [f for f in os.listdir(normal_data_dir) if f.endswith('.csv')]  
#             print(f"找到 {len(files)} 个CSV文件")  
#             for filename in files:      
#                 filepath = os.path.join(normal_data_dir, filename)      
#                 try:      
#                     # 修正：使用header=0正确处理CSV文件的列名  
#                     data = pd.read_csv(filepath, header=0).values      
#                     print(f"处理文件 {filename}, 数据形状: {data.shape}")  
#                     result = self.predict(data)      
#                     result['filename'] = filename      
#                     result['true_label'] = 'normal'      
#                     results['normal'].append(result)      
#                     print(f"预测结果: {result['is_anomaly']}, 误差: {result['reconstruction_error']:.4f}")  
#                 except Exception as e:      
#                     print(f"处理文件 {filename} 时出错: {e}")      
          
#         # 处理异常数据目录      
#         print(f"检查异常数据目录: {abnormal_data_dir}")  
#         print(f"目录存在: {os.path.exists(abnormal_data_dir)}")  
#         if os.path.exists(abnormal_data_dir):  
#             files = [f for f in os.listdir(abnormal_data_dir) if f.endswith('.csv')]  
#             print(f"找到 {len(files)} 个CSV文件")  
#             for filename in files:      
#                 filepath = os.path.join(abnormal_data_dir, filename)      
#                 try:      
#                     # 修正：使用header=0正确处理CSV文件的列名  
#                     data = pd.read_csv(filepath, header=0).values      
#                     print(f"处理文件 {filename}, 数据形状: {data.shape}")  
#                     result = self.predict(data)      
#                     result['filename'] = filename      
#                     result['true_label'] = 'abnormal'      
#                     results['abnormal'].append(result)      
#                     print(f"预测结果: {result['is_anomaly']}, 误差: {result['reconstruction_error']:.4f}")  
#                 except Exception as e:      
#                     print(f"处理文件 {filename} 时出错: {e}")      
              
#         return results      
      
#     def evaluate_results(self, results):      
#         """评估预测结果"""      
#         if not results['normal'] and not results['abnormal']:      
#             print("没有可评估的预测结果")      
#             return None      
              
#         # 计算混淆矩阵      
#         tp = sum(1 for pred in results['abnormal'] if pred['is_anomaly'])      
#         fp = sum(1 for pred in results['normal'] if pred['is_anomaly'])      
#         tn = sum(1 for pred in results['normal'] if not pred['is_anomaly'])      
#         fn = sum(1 for pred in results['abnormal'] if not pred['is_anomaly'])      
              
#         total = tp + fp + tn + fn      
#         accuracy = (tp + tn) / total if total > 0 else 0      
#         precision = tp / (tp + fp) if (tp + fp) > 0 else 0      
#         recall = tp / (tp + fn) if (tp + fn) > 0 else 0      
#         f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0      
              
#         print(f"\n=== 评估结果 ===")      
#         print(f"总样本数: {total}")      
#         print(f"准确率: {accuracy:.4f}")      
#         print(f"精确率: {precision:.4f}")      
#         print(f"召回率: {recall:.4f}")      
#         print(f"F1分数: {f1_score:.4f}")      
#         print(f"真正例 (TP): {tp}")  
#         print(f"假正例 (FP): {fp}")  
#         print(f"真负例 (TN): {tn}")  
#         print(f"假负例 (FN): {fn}")  
          
#         return {  
#             'total_samples': total,  
#             'accuracy': accuracy,  
#             'precision': precision,  
#             'recall': recall,  
#             'f1_score': f1_score,  
#             'tp': tp,  
#             'fp': fp,  
#             'tn': tn,  
#             'fn': fn  
#         }  
  
# def main():      
#     # 配置路径 - 修改为您的实际路径  
#     model_path = "/home/huangyk/Time-Series-Library/saves/anomaly_detection_crane_fault_detection_timesnet_optimized_TimesNet_custom_anomaly_ftM_sl30_ll48_pl0_dm512_nh8_el3_dl1_df512_expand2_dc4_fc1_ebtimeF_dtTrue_optimized_0/checkpoint.pth"    
#     scaler_path = "./scaler.pkl"  # 标准化器路径    
#     normal_data_dir = "./test/normal_data"    
#     abnormal_data_dir = "./test/abnormal_data"     
          
#     # 创建推理对象      
#     inference = AnomalyDetectionInference(model_path, scaler_path)      
          
#     # 加载模型和标准化器      
#     print("加载模型和标准化器...")      
#     inference.load_model_and_scaler()      
          
#     # 批量预测      
#     print("开始批量预测...")      
#     results = inference.batch_predict(normal_data_dir, abnormal_data_dir)      
          
#     # 评估结果      
#     evaluation_metrics = inference.evaluate_results(results)      
          
#     # 保存详细结果      
#     import json      
#     final_results = {      
#         'predictions': results,      
#         'evaluation_metrics': evaluation_metrics      
#     }      
#     with open("inference_results.json", "w") as f:      
#         json.dump(final_results, f, indent=2, default=str)      
#     print("详细结果已保存到: inference_results.json")      
      
# if __name__ == "__main__":      
#     main()


# 动态阈值调整

import os      
import torch      
import numpy as np      
import pandas as pd      
import pickle      
from sklearn.preprocessing import StandardScaler, MinMaxScaler      
from exp.exp_anomaly_detection import Exp_Anomaly_Detection      
import argparse      
      
class AnomalyDetectionInference:      
    def __init__(self, model_path, scaler_path=None):      
        """      
        异常检测推理类      
              
        Args:      
            model_path: 训练好的模型路径      
            scaler_path: 标准化器保存路径（如果有的话）      
        """      
        self.model_path = model_path      
        self.scaler_path = scaler_path      
        self.model = None      
        self.scaler = None      
        self.threshold = None  # 不再硬编码，由校准决定      
        self.device = None     # 添加设备属性  
            
    def create_args(self):  
        """创建完整的args对象，包含所有必要参数"""  
        args = argparse.Namespace()  
          
        # 基本配置  
        args.task_name = 'anomaly_detection'  
        args.model = 'TimesNet'  
        args.data = 'custom_anomaly'  
          
        # GPU配置  
        args.use_gpu = True  
        args.gpu = 0  
        args.gpu_type = 'cuda'  
        args.use_multi_gpu = False  
        args.devices = '0,1,2,3'  
          
        # 模型参数  
        args.seq_len   = 30  
        args.pred_len  = 0  
        args.label_len = 0  # 异常检测任务固定为0  
        args.enc_in = 196  
        args.c_out  = 196  
        args.d_model = 256  
        args.d_ff = 512  
        args.e_layers = 3  
        args.batch_size = 16  
          
        # 时间特征参数  
        args.freq = 'h'  
        args.embed = 'timeF'  
        args.dropout = 0.1  
          
        # 其他必要参数  
        args.features = 'M'  
        args.n_heads = 8  
        args.d_layers = 1  
        args.factor = 3  
        args.activation = 'gelu'  
        args.distil = True  
        args.top_k = 5  
        args.num_kernels = 6  
        args.moving_avg = 25  
        args.expand = 2  
        args.d_conv = 4  
          
        return args  
  
    def load_model_and_scaler(self):      
        """加载训练好的模型和标准化器"""      
        args = self.create_args()  
        exp = Exp_Anomaly_Detection(args)      
        self.model = exp.model  
        self.device = exp.device  
          
        if os.path.exists(self.model_path):      
            checkpoint = torch.load(self.model_path, map_location=self.device)      
            self.model.load_state_dict(checkpoint)      
            print(f"模型已从 {self.model_path} 加载")      
        else:      
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")      
              
        self.model.eval()      
              
        if self.scaler_path and os.path.exists(self.scaler_path):      
            with open(self.scaler_path, 'rb') as f:      
                self.scaler = pickle.load(f)      
            print(f"标准化器已从 {self.scaler_path} 加载")      
        else:      
            print("警告: 未找到标准化器文件，将使用训练数据重新计算标准化参数")      
            self.scaler = self._create_scaler_from_training_data()      
            with open('./scaler.pkl', 'wb') as f:      
                pickle.dump(self.scaler, f)      
            print("标准化器已保存到: ./scaler.pkl")      
      
    def _create_scaler_from_training_data(self):      
        train_data_path = "./balanced_data/balanced_window_fault_detection_data.csv"      
        if os.path.exists(train_data_path):      
            df = pd.read_csv(train_data_path)      
            feature_cols = [col for col in df.columns       
                           if col not in ['date', 'device_id', 'label'] and       
                           not col.startswith('Unnamed')]      
            data = df[feature_cols].values.astype(np.float32)      
            scaler = MinMaxScaler() #StandardScaler()      
            scaler.fit(data)      
            return scaler      
        else:      
            raise FileNotFoundError("无法找到训练数据文件来创建标准化器")      
      
    def preprocess_test_data(self, data):      
        if data.shape != (30, 196):      
            raise ValueError(f"期望数据形状为(30, 196)，但得到{data.shape}")      
              
        flattened_data = data.flatten().reshape(1, -1)      
        normalized_data = self.scaler.transform(flattened_data)      
        reshaped_data = normalized_data.reshape(30, 196)      
        tensor_data = torch.FloatTensor(reshaped_data).unsqueeze(0)  # (1, 30, 196)      
        if self.model is not None:  
            tensor_data = tensor_data.to(self.device)  
        return tensor_data      
      
    def predict(self, data):  
        try:  
            tensor_data = self.preprocess_test_data(data)  
            with torch.no_grad():  
                self.model.eval()  
                reconstruction = self.model.anomaly_detection(tensor_data)  
                
            mse_loss = torch.nn.MSELoss()  
            reconstruction_error = mse_loss(reconstruction, tensor_data).item()  

            # 使用动态阈值（必须先校准）
            if self.threshold is None:
                print("警告: 阈值未校准！使用默认阈值 0.01")
                threshold = 0.01
            else:
                threshold = self.threshold

            is_anomaly = reconstruction_error > threshold
            
            return {  
                'reconstruction_error': reconstruction_error,  
                'is_anomaly': is_anomaly,  
                'threshold': threshold  
            }  
            
        except Exception as e:  
            print(f"预测过程中出错: {e}")  
            return None      

    def calibrate_threshold(self, normal_data_dir, percentile=80):
        """
        使用正常数据校准阈值
        
        Args:
            normal_data_dir: 包含正常样本的目录
            percentile: 使用重构误差的百分位数作为阈值（如95表示允许5%误报）
        """
        print(f"正在使用正常数据校准阈值（{percentile}th 百分位）...")
        errors = []
        if not os.path.exists(normal_data_dir):
            raise FileNotFoundError(f"正常数据目录不存在: {normal_data_dir}")
        
        files = [f for f in os.listdir(normal_data_dir) if f.endswith('.csv')]
        if not files:
            raise ValueError("正常数据目录中没有CSV文件")
        
        for filename in files:
            filepath = os.path.join(normal_data_dir, filename)
            try:
                data = pd.read_csv(filepath, header=0).values
                if data.shape != (30, 196):
                    print(f"跳过文件 {filename}：形状不匹配 {data.shape}")
                    continue
                result = self.predict(data)
                if result is not None:
                    errors.append(result['reconstruction_error'])
            except Exception as e:
                print(f"校准过程中处理 {filename} 出错: {e}")
                continue
        
        if not errors:
            raise RuntimeError("未能从正常数据中计算任何重构误差")
        
        self.threshold = np.percentile(errors, percentile)
        print(f"校准完成！使用 {percentile}th 百分位作为阈值: {self.threshold:.6f}")
        return self.threshold

    def batch_predict(self, normal_data_dir, abnormal_data_dir):      
        results = {      
            'normal': [],      
            'abnormal': []      
        }      
          
        # 处理正常数据目录      
        print(f"检查正常数据目录: {normal_data_dir}")  
        if os.path.exists(normal_data_dir):  
            files = [f for f in os.listdir(normal_data_dir) if f.endswith('.csv')]  
            print(f"找到 {len(files)} 个CSV文件")  
            for filename in files:      
                filepath = os.path.join(normal_data_dir, filename)      
                try:      
                    data = pd.read_csv(filepath, header=0).values      
                    print(f"处理文件 {filename}, 数据形状: {data.shape}")  
                    result = self.predict(data)      
                    if result is None:
                        continue
                    result['filename'] = filename      
                    result['true_label'] = 'normal'      
                    results['normal'].append(result)      
                    print(f"预测结果: {result['is_anomaly']}, 误差: {result['reconstruction_error']:.6f}")  
                except Exception as e:      
                    print(f"处理文件 {filename} 时出错: {e}")      
          
        # 处理异常数据目录      
        print(f"检查异常数据目录: {abnormal_data_dir}")  
        if os.path.exists(abnormal_data_dir):  
            files = [f for f in os.listdir(abnormal_data_dir) if f.endswith('.csv')]  
            print(f"找到 {len(files)} 个CSV文件")  
            for filename in files:      
                filepath = os.path.join(abnormal_data_dir, filename)      
                try:      
                    data = pd.read_csv(filepath, header=0).values      
                    print(f"处理文件 {filename}, 数据形状: {data.shape}")  
                    result = self.predict(data)      
                    if result is None:
                        continue
                    result['filename'] = filename      
                    result['true_label'] = 'abnormal'      
                    results['abnormal'].append(result)      
                    print(f"预测结果: {result['is_anomaly']}, 误差: {result['reconstruction_error']:.6f}")  
                except Exception as e:      
                    print(f"处理文件 {filename} 时出错: {e}")      
              
        return results      
      
    def evaluate_results(self, results):      
        if not results['normal'] and not results['abnormal']:      
            print("没有可评估的预测结果")      
            return None      
              
        tp = sum(1 for pred in results['abnormal'] if pred['is_anomaly'])      
        fp = sum(1 for pred in results['normal'] if pred['is_anomaly'])      
        tn = sum(1 for pred in results['normal'] if not pred['is_anomaly'])      
        fn = sum(1 for pred in results['abnormal'] if not pred['is_anomaly'])      
              
        total = tp + fp + tn + fn      
        accuracy = (tp + tn) / total if total > 0 else 0      
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0      
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0      
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0      
              
        print(f"\n=== 评估结果 ===")      
        print(f"总样本数: {total}")      
        print(f"准确率: {accuracy:.4f}")      
        print(f"精确率: {precision:.4f}")      
        print(f"召回率: {recall:.4f}")      
        print(f"F1分数: {f1_score:.4f}")      
        print(f"真正例 (TP): {tp}")  
        print(f"假正例 (FP): {fp}")  
        print(f"真负例 (TN): {tn}")  
        print(f"假负例 (FN): {fn}")  
          
        return {  
            'total_samples': total,  
            'accuracy': accuracy,  
            'precision': precision,  
            'recall': recall,  
            'f1_score': f1_score,  
            'tp': tp,  
            'fp': fp,  
            'tn': tn,  
            'fn': fn  
        }  
  
def main():      
    # 配置路径  
    model_path  = "/home/huangyk/Time-Series-Library/saves/anomaly_detection_crane_fault_detection_timesnet_optimized_TimesNet_custom_anomaly_ftM_sl30_ll48_pl0_dm256_nh8_el3_dl1_df512_expand2_dc4_fc1_ebtimeF_dtTrue_optimized_0/checkpoint.pth"    
    scaler_path = "./scaler.pkl"    
    normal_data_dir   = "./test/normal_data"    
    abnormal_data_dir = "./test/abnormal_data"     
          
    # 创建推理对象      
    inference = AnomalyDetectionInference(model_path, scaler_path)      
          
    # 加载模型和标准化器      
    print("加载模型和标准化器...")      
    inference.load_model_and_scaler()      

    # 🔥 关键新增：使用正常数据校准阈值（例如95%分位）
    inference.calibrate_threshold(normal_data_dir, percentile=90)
          
    # 批量预测      
    print("开始批量预测...")      
    results = inference.batch_predict(normal_data_dir, abnormal_data_dir)      
          
    # 评估结果      
    evaluation_metrics = inference.evaluate_results(results)      
          
    # 保存详细结果      
    import json      
    final_results = {      
        'predictions': results,      
        'evaluation_metrics': evaluation_metrics      
    }      
    with open("inference_results.json", "w") as f:      
        json.dump(final_results, f, indent=2, default=str)      
    print("详细结果已保存到: inference_results.json")      
      
if __name__ == "__main__":      
    main()