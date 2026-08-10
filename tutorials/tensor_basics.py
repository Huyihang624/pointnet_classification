import torch


def main() -> None:
    # 模拟一个batch的点云：
    # B=2个样本，每个样本N=5个点，每个点C=3个坐标
    points = torch.randn(2, 5, 3)

    print("原始形状:", points.shape)
    print("第一个样本:", points[0].shape)
    print("第一个样本的第一个点:", points[0, 0])

    # 改变形状
    flattened = points.reshape(2, -1)
    print("reshape后:", flattened.shape)

    # 调换维度：[B, N, C] -> [B, C, N]
    transposed = points.permute(0, 2, 1)
    print("permute后:", transposed.shape)

    # 沿点的维度做最大池化
    global_feature = torch.max(transposed, dim=2).values
    print("最大池化后:", global_feature.shape)

    # CPU/GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    points = points.to(device)

    print("运行设备:", points.device)
    # 每个样本的中心点

    center = points.mean(dim=1, keepdim=True)
    print("中心形状:", center.shape)

    # 广播：每个点减去所属样本的中心
    normalized = points - center
    print("归一化后:", normalized.shape)

    # 验证归一化后的中心接近0
    print("归一化后的均值:", normalized.mean(dim=1))

    # 两个矩阵相乘
    a = torch.randn(4, 3, device=device)
    b = torch.randn(3, 2, device=device)
    c = a @ b

    print("矩阵乘法结果:", c.shape)

    





if __name__ == "__main__":
    main()