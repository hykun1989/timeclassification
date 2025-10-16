import numpy as np  
import pandas as pd  
  
def convert_to_sample_labels(predictions, num_samples=148, seq_len=30):  
    """将时间步级别的预测转换为样本级别"""  
    sample_labels = []  
      
    for i in range(num_samples):  
        start_idx = i * seq_len  
        end_idx = start_idx + seq_len  
          
        # 取该样本对应时间步的预测结果  
        sample_preds = predictions[start_idx:end_idx]  
          
        # 多数投票：如果超过一半的时间步被预测为异常，则样本为异常  
        sample_label = 1 if np.sum(sample_preds) > seq_len // 2 else 0  
        sample_labels.append(sample_label)  
      
    return np.array(sample_labels)  
  
# 使用示例  
if __name__ == "__main__":  
    # 加载预测结果  
    predictions = np.load('./predictions/anomaly_detection_crane_fault_detection_timesnet_optimized_TimesNet_custom_anomaly_test_ftM_sl30_ll48_pl0_dm256_nh8_el3_dl1_df512_expand2_dc4_fc1_ebtimeF_dtTrue_optimized_0/predictions.npy')  
      
    # 转换为样本级别  
    sample_predictions = convert_to_sample_labels(predictions, num_samples=148, seq_len=30)  
      
    # 保存样本级别的预测  
    sample_pred_df = pd.DataFrame({  
        'sample_id': range(len(sample_predictions)),  
        'prediction': sample_predictions  
    })  
    sample_pred_df.to_csv('./sample_predictions.csv', index=False)  
    print(f"样本级别预测已保存，共 {len(sample_predictions)} 个样本")