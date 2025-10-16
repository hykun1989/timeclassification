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
#         异常检测推理类 - 专门处理故障测试集  
                
#         Args:        
#             model_path: 训练好的模型路径        
#             scaler_path: 标准化器保存路径（如果有的话）        
#         """        
#         self.model_path = model_path        
#         self.scaler_path = scaler_path        
#         self.model = None        
#         self.scaler = None        
#         self.threshold = 0.01  # 基于您的数据分析调整后的阈值  
#         self.device = None  
            
#     def create_args(self):  
#         """创建完整的args对象"""  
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
          
#         # 模型参数 - 与您的训练脚本一致  
#         args.seq_len = 30  
#         args.label_len = 0  
#         args.pred_len = 0  
#         args.enc_in = 196  
#         args.c_out = 196  
#         args.d_model = 256  # 与训练脚本一致  
#         args.d_ff = 512     # 与训练脚本一致  
#         args.e_layers = 3  
#         args.batch_size = 16  
#         args.n_heads = 8  
#         args.d_layers = 1  
#         args.factor = 3  
#         args.distil = True  
          
#         # 其他必要参数  
#         args.features = 'M'  
#         # args.anomaly_ratio = 0.438  
#         args.freq = 'h'  
#         args.embed = 'timeF'  
#         args.dropout = 0.1  
#         args.activation = 'gelu'  
#         args.top_k = 5  
#         args.num_kernels = 6  
#         args.moving_avg = 25  
#         args.expand = 2  
#         args.d_conv = 4  
          
#         return args  
            
#     def load_model_and_scaler(self):        
#         """加载模型和标准化器"""        
#         try:  
#             # 创建args对象  
#             args = self.create_args()  
              
#             # 创建实验对象  
#             exp = Exp_Anomaly_Detection(args)        
#             self.device = exp.device  
              
#             # 加载模型  
#             self.model = exp.model  
#             checkpoint = torch.load(self.model_path, map_location=self.device)        
#             self.model.load_state_dict(checkpoint)        
#             self.model.eval()  
#             print(f"模型已从 {self.model_path} 加载")  
              
#             # 加载标准化器        
#             if self.scaler_path and os.path.exists(self.scaler_path):        
#                 with open(self.scaler_path, 'rb') as f:        
#                     self.scaler = pickle.load(f)        
#                 print(f"标准化器已从 {self.scaler_path} 加载")        
#             else:        
#                 print("警告: 未找到标准化器文件，将使用训练数据重新计算标准化参数")  
#                 # 这里需要您提供训练数据路径来重新计算标准化参数  
#                 self.scaler = StandardScaler()  
#                 # 假设您有训练数据可以重新拟合scaler  
#                 # train_data = pd.read_csv("path_to_training_data.csv")  
#                 # self.scaler.fit(train_data.values)  
#                 with open("./scaler.pkl", 'wb') as f:  
#                     pickle.dump(self.scaler, f)  
#                 print("标准化器已保存到: ./scaler.pkl")  
                  
#         except Exception as e:        
#             print(f"加载模型或标准化器时出错: {e}")        
#             raise e        
            
#     def preprocess_test_data(self, data):        
#         """预处理测试数据"""        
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
          
#         # 将数据移动到模型所在的设备  
#         if self.device is not None:  
#             tensor_data = tensor_data.to(self.device)  
            
#         return tensor_data        
            
#     def predict(self, data):        
#         """对单个样本进行预测"""        
#         try:        
#             # 预处理数据        
#             tensor_data = self.preprocess_test_data(data)        
                
#             # 模型推理        
#             with torch.no_grad():        
#                 self.model.eval()  
#                 # 直接调用异常检测方法  
#                 reconstruction = self.model.anomaly_detection(tensor_data)  
                  
#                 # 计算重构误差  
#                 mse = torch.mean((tensor_data - reconstruction) ** 2)  
#                 reconstruction_error = mse.item()  
                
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
            
#     def batch_predict_fault_only(self, fault_data_dir):  
#         """批量预测单一故障数据目录下的所有CSV文件"""  
#         results = {  
#             'fault_predictions': []  
#         }  
          
#         print(f"检查故障数据目录: {fault_data_dir}")  
#         print(f"目录存在: {os.path.exists(fault_data_dir)}")  
          
#         if os.path.exists(fault_data_dir):  
#             files = [f for f in os.listdir(fault_data_dir) if f.endswith('.csv')]  
#             print(f"找到 {len(files)} 个CSV文件")  
              
#             for filename in files:  
#                 filepath = os.path.join(fault_data_dir, filename)  
#                 try:  
#                     # 读取CSV文件，指定第一行为列名  
#                     data = pd.read_csv(filepath, header=0).values  
#                     print(f"处理文件 {filename}, 数据形状: {data.shape}")  
                      
#                     result = self.predict(data)  
#                     if result:  
#                         result['filename'] = filename  
#                         result['true_label'] = 'fault'  # 已知这些都是故障数据  
#                         results['fault_predictions'].append(result)  
#                         print(f"预测结果: {result['is_anomaly']}, 误差: {result['reconstruction_error']:.4f}")  
#                 except Exception as e:  
#                     print(f"处理文件 {filename} 时出错: {e}")  
#         else:  
#             print("故障数据目录不存在")  
              
#         return results  
            
#     def evaluate_fault_results(self, results):  
#         """评估故障检测结果"""  
#         if not results['fault_predictions']:  
#             print("没有可评估的预测结果")  
#             return None  
              
#         fault_predictions = results['fault_predictions']  
#         total_faults = len(fault_predictions)  
          
#         # 计算检测率（在已知故障样本中被正确识别为异常的比例）  
#         detected_faults = sum(1 for pred in fault_predictions if pred['is_anomaly'])  
#         detection_rate = detected_faults / total_faults if total_faults > 0 else 0  
          
#         # 重构误差统计  
#         errors = [pred['reconstruction_error'] for pred in fault_predictions]  
#         avg_error = np.mean(errors)  
#         min_error = np.min(errors)  
#         max_error = np.max(errors)  
#         std_error = np.std(errors)  
          
#         print(f"\n=== 故障检测评估结果 ===")  
#         print(f"总故障样本数: {total_faults}")  
#         print(f"检测到的故障数: {detected_faults}")  
#         print(f"故障检测率: {detection_rate:.4f}")  
#         print(f"平均重构误差: {avg_error:.6f}")  
#         print(f"重构误差范围: [{min_error:.6f}, {max_error:.6f}]")  
#         print(f"重构误差标准差: {std_error:.6f}")  
#         print(f"使用阈值: {self.threshold}")  
          
#         return {  
#             'total_faults': total_faults,  
#             'detected_faults': detected_faults,  
#             'detection_rate': detection_rate,  
#             'avg_reconstruction_error': avg_error,  
#             'min_reconstruction_error': min_error,  
#             'max_reconstruction_error': max_error,  
#             'std_reconstruction_error': std_error,  
#             'threshold': self.threshold  
#         }  
            
# def main():        
#     # 配置路径        
#     model_path = "./checkpoints/anomaly_detection_crane_fault_detection_timesnet_TimesNet_custom_anomaly_ftM_sl30_ll48_pl0_dm256_nh8_el3_dl1_df512_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoint.pth"    
#     scaler_path = "./scaler.pkl"        
#     fault_data_dir = './data'  # 您的故障测试集目录  
        
#     # 创建推理对象        
#     inference = AnomalyDetectionInference(model_path, scaler_path)        
        
#     # 加载模型和标准化器        
#     print("加载模型和标准化器...")        
#     inference.load_model_and_scaler()        
        
#     # 批量预测故障数据  
#     print("开始批量预测故障数据...")        
#     results = inference.batch_predict_fault_only(fault_data_dir)        
        
#     # 评估结果        
#     evaluation_metrics = inference.evaluate_fault_results(results)        
        
#     # 保存详细结果        
#     import json        
#     final_results = {        
#         'predictions': results,        
#         'evaluation_metrics': evaluation_metrics        
#     }        
#     with open("fault_inference_results.json", "w") as f:        
#         json.dump(final_results, f, indent=2, default=str)        
#     print("详细结果已保存到: fault_inference_results.json")        
        
# if __name__ == "__main__":        
#     main()


# 阈值自动校准
import os        
import torch        
import numpy as np        
import pandas as pd        
import pickle        
from sklearn.preprocessing import StandardScaler        
from exp.exp_anomaly_detection import Exp_Anomaly_Detection        
import argparse        
        
class AnomalyDetectionInference:        
    def __init__(self, model_path, scaler_path=None):        
        """        
        异常检测推理类 - 专门处理故障测试集  
                
        Args:        
            model_path: 训练好的模型路径        
            scaler_path: 标准化器保存路径（如果有的话）        
        """        
        self.model_path = model_path        
        self.scaler_path = scaler_path        
        self.model = None        
        self.scaler = None        
        self.threshold = None  # 不再硬编码  
        self.device = None  
            
    def create_args(self):  
        """创建完整的args对象"""  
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
          
        # 模型参数 - 与您的训练脚本一致  
        args.seq_len = 30  
        args.label_len = 0  
        args.pred_len = 0  
        args.enc_in = 196  
        args.c_out = 196  
        args.d_model = 256  
        args.d_ff = 512  
        args.e_layers = 3  
        args.batch_size = 16  
        args.n_heads = 8  
        args.d_layers = 1  
        args.factor = 3  
        args.distil = True  
          
        # 其他必要参数  
        args.features = 'M'  
        args.freq = 'h'  
        args.embed = 'timeF'  
        args.dropout = 0.1  
        args.activation = 'gelu'  
        args.top_k = 5  
        args.num_kernels = 6  
        args.moving_avg = 25  
        args.expand = 2  
        args.d_conv = 4  
          
        return args  
            
    def load_model_and_scaler(self):        
        """加载模型和标准化器"""        
        try:  
            args = self.create_args()  
            exp = Exp_Anomaly_Detection(args)        
            self.device = exp.device  
            self.model = exp.model  
            checkpoint = torch.load(self.model_path, map_location=self.device)        
            self.model.load_state_dict(checkpoint)        
            self.model.eval()  
            print(f"模型已从 {self.model_path} 加载")  
              
            if self.scaler_path and os.path.exists(self.scaler_path):        
                with open(self.scaler_path, 'rb') as f:        
                    self.scaler = pickle.load(f)        
                print(f"标准化器已从 {self.scaler_path} 加载")        
            else:        
                print("警告: 未找到标准化器文件，将使用训练数据重新计算标准化参数")  
                self.scaler = self._create_scaler_from_training_data()  
                with open("./scaler.pkl", 'wb') as f:  
                    pickle.dump(self.scaler, f)  
                print("标准化器已保存到: ./scaler.pkl")  
                  
        except Exception as e:        
            print(f"加载模型或标准化器时出错: {e}")        
            raise e        

    def _create_scaler_from_training_data(self):      
        train_data_path = "./balanced_data/balanced_window_fault_detection_data.csv"      
        if os.path.exists(train_data_path):      
            df = pd.read_csv(train_data_path)      
            feature_cols = [col for col in df.columns       
                           if col not in ['date', 'device_id', 'label'] and       
                           not col.startswith('Unnamed')]      
            data = df[feature_cols].values.astype(np.float32)      
            scaler = StandardScaler()      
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
        tensor_data = torch.FloatTensor(reshaped_data).unsqueeze(0)  
        if self.device is not None:  
            tensor_data = tensor_data.to(self.device)  
        return tensor_data        

    def predict(self, data):        
        try:        
            tensor_data = self.preprocess_test_data(data)        
            with torch.no_grad():        
                self.model.eval()  
                reconstruction = self.model.anomaly_detection(tensor_data)  
                mse = torch.mean((tensor_data - reconstruction) ** 2)  
                reconstruction_error = mse.item()  

            # 使用动态阈值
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

    # 🔥 新增：阈值校准方法（必须提供正常数据目录）
    def calibrate_threshold(self, normal_data_dir, percentile=50):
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

    def batch_predict_fault_only(self, fault_data_dir):  
        results = {'fault_predictions': []}  
        print(f"检查故障数据目录: {fault_data_dir}")  
        if os.path.exists(fault_data_dir):  
            files = [f for f in os.listdir(fault_data_dir) if f.endswith('.csv')]  
            print(f"找到 {len(files)} 个CSV文件")  
            for filename in files:  
                filepath = os.path.join(fault_data_dir, filename)  
                try:  
                    data = pd.read_csv(filepath, header=0).values  
                    print(f"处理文件 {filename}, 数据形状: {data.shape}")  
                    result = self.predict(data)  
                    if result:  
                        result['filename'] = filename  
                        result['true_label'] = 'fault'  
                        results['fault_predictions'].append(result)  
                        print(f"预测结果: {result['is_anomaly']}, 误差: {result['reconstruction_error']:.6f}")  
                except Exception as e:  
                    print(f"处理文件 {filename} 时出错: {e}")  
        else:  
            print("故障数据目录不存在")  
        return results  
            
    def evaluate_fault_results(self, results):  
        if not results['fault_predictions']:  
            print("没有可评估的预测结果")  
            return None  
              
        fault_predictions = results['fault_predictions']  
        total_faults = len(fault_predictions)  
        detected_faults = sum(1 for pred in fault_predictions if pred['is_anomaly'])  
        detection_rate = detected_faults / total_faults if total_faults > 0 else 0  
          
        errors = [pred['reconstruction_error'] for pred in fault_predictions]  
        avg_error = np.mean(errors)  
        min_error = np.min(errors)  
        max_error = np.max(errors)  
        std_error = np.std(errors)  
          
        print(f"\n=== 故障检测评估结果 ===")  
        print(f"总故障样本数: {total_faults}")  
        print(f"检测到的故障数: {detected_faults}")  
        print(f"故障检测率: {detection_rate:.4f}")  
        print(f"平均重构误差: {avg_error:.6f}")  
        print(f"重构误差范围: [{min_error:.6f}, {max_error:.6f}]")  
        print(f"重构误差标准差: {std_error:.6f}")  
        print(f"使用阈值: {self.threshold}")  
          
        return {  
            'total_faults': total_faults,  
            'detected_faults': detected_faults,  
            'detection_rate': detection_rate,  
            'avg_reconstruction_error': avg_error,  
            'min_reconstruction_error': min_error,  
            'max_reconstruction_error': max_error,  
            'std_reconstruction_error': std_error,  
            'threshold': self.threshold  
        }  
            
def main():        
    # 配置路径        
    model_path = "./saves/anomaly_detection_crane_fault_detection_timesnet_TimesNet_custom_anomaly_ftM_sl30_ll48_pl0_dm256_nh8_el3_dl1_df512_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoint.pth"    
    scaler_path = "./scaler.pkl"        
    normal_data_dir = "./test/normal_data"   # 🔥 新增：用于校准阈值
    fault_data_dir = './data'                # 您的故障测试集目录  
        
    # 创建推理对象        
    inference = AnomalyDetectionInference(model_path, scaler_path)        
        
    # 加载模型和标准化器        
    print("加载模型和标准化器...")        
    inference.load_model_and_scaler()        

    # 🔥 关键新增：使用正常数据校准阈值
    inference.calibrate_threshold(normal_data_dir, percentile=90)
        
    # 批量预测故障数据  
    print("开始批量预测故障数据...")        
    results = inference.batch_predict_fault_only(fault_data_dir)        
        
    # 评估结果        
    evaluation_metrics = inference.evaluate_fault_results(results)        
        
    # 保存详细结果        
    import json        
    final_results = {        
        'predictions': results,        
        'evaluation_metrics': evaluation_metrics        
    }        
    with open("fault_inference_results.json", "w") as f:        
        json.dump(final_results, f, indent=2, default=str)        
    print("详细结果已保存到: fault_inference_results.json")        
        
if __name__ == "__main__":        
    main()