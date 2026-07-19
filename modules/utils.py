import numpy as np
import cv2
import torch
import torch.nn.functional as F
import argparse
import torch.distributed as dist

def penalty_builder(penalty_config):
    if penalty_config == '':
        return lambda x, y: y
    pen_type, alpha = penalty_config.split('_')
    alpha = float(alpha)
    if pen_type == 'wu':
        return lambda x, y: length_wu(x, y, alpha)
    if pen_type == 'avg':
        return lambda x, y: length_average(x, y, alpha)


def length_wu(length, logprobs, alpha=0.):
    """
    NMT length re-ranking score from
    "Google's Neural Machine Translation System" :cite:`wu2016google`.
    """

    modifier = (((5 + length) ** alpha) /
                ((5 + 1) ** alpha))
    return logprobs / modifier


def length_average(length, logprobs, alpha=0.):
    """
    Returns the average probability of tokens in a sequence.
    """
    return logprobs / length


def split_tensors(n, x):
    if torch.is_tensor(x):
        assert x.shape[0] % n == 0
        x = x.reshape(x.shape[0] // n, n, *x.shape[1:]).unbind(1)
    elif type(x) is list or type(x) is tuple:
        x = [split_tensors(n, _) for _ in x]
    elif x is None:
        x = [None] * n
    return x


def repeat_tensors(n, x):
    """
    For a tensor of size Bx..., we repeat it n times, and make it Bnx...
    For collections, do nested repeat
    """
    if torch.is_tensor(x):
        x = x.unsqueeze(1)  # Bx1x...
        x = x.expand(-1, n, *([-1] * len(x.shape[2:])))  # Bxnx...
        x = x.reshape(x.shape[0] * n, *x.shape[2:])  # Bnx...
    elif type(x) is list or type(x) is tuple:
        x = [repeat_tensors(n, _) for _ in x]
    return x


def generate_heatmap(image, weights):
    image = image.transpose(1, 2, 0)
    height, width, _ = image.shape
    weights = weights.reshape(int(weights.shape[0] ** 0.5), int(weights.shape[0] ** 0.5))
    weights = weights - np.min(weights)
    weights = weights / np.max(weights)
    weights = cv2.resize(weights, (width, height))
    weights = np.uint8(255 * weights)
    heatmap = cv2.applyColorMap(weights, cv2.COLORMAP_JET)
    result = heatmap * 0.5 + image * 0.5
    return result
    
    
def improved_con_loss(features, labels, margin=0.4, alpha=1.75):
    features = F.normalize(features)
    cos_matrix = features @ features.t()
    
    # 向量化计算，避免循环
    # 使用逻辑运算替代位运算
    pos_mask = (labels @ labels.t() > 0).float()  # 正样本掩码
    
    # 计算标签相似度权重 - 使用乘法替代位与，使用加法替代位或
    label_overlap = (labels.unsqueeze(1) * labels.unsqueeze(0)).float().sum(dim=2)  # 使用乘法模拟逻辑与
    label_union = (labels.unsqueeze(1) + labels.unsqueeze(0)).clamp(max=1.0).float().sum(dim=2)  # 使用加法并钳制模拟逻辑或
    
    # 计算目标相似度
    target_sim = 1 / (alpha ** (1 - label_overlap / (label_union + 1e-8)))
    
    # 计算损失
    pos_loss = F.relu(target_sim - cos_matrix) * pos_mask
    neg_loss = F.relu(cos_matrix - margin) * (1 - pos_mask)
    
    return (pos_loss.sum() + neg_loss.sum()) / (features.size(0) ** 2)


def contrastive_loss(image_features, text_features, temperature=0.07):
    
    # 1. 特征平均
    image_features = image_features.mean(dim=1)  # (batch_size, feature_dim)
    text_features = text_features.mean(dim=1)    # (batch_size, feature_dim)
    
    # 2. L2归一化
    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)
    
    # 3. 计算相似度矩阵
    logits = (image_features @ text_features.t()) / temperature
    
    # 4. 计算对比损失
    batch_size = image_features.shape[0]
    labels = torch.arange(batch_size, device=image_features.device)
    
    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.t(), labels)
    
    return (loss_i + loss_t) / 2