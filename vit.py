import torch
import torch.nn as nn
import copy
import torch.nn.functional as F

#图片分块CNN
#transformer encoder

class VisionPatchEmbedding(nn.Module):

    def __init__(self, image_size, patch_size, in_channels, embedd_dim, flat = True):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embedd_dim, patch_size, patch_size)
        # 归一化
        self.norm = nn.LayerNorm(embedd_dim)
        self.flat = flat

    def forward(self, x):

        x = self.proj(x)
        # print(x.size())
        # [batch, C, H, W] -> [batch, special, C]
        if self.flat == True:
            x = x.flatten(2).transpose(1,2)    
        x = self.norm(x)

        return x


# 位置编码
# patch位置信息，增加class分类

# class PositionEmbedd(nn.Module):

#     def __init__(self, ):
#         super().__init__()

# 自注意力机制
class SelfAttention(nn.Module):

    def __init__(self, dim, head_nums, qkv_bias = False, attn_drop = 0.0, proj_drop = 0.0):
        super().__init__()

        self.head = head_nums

        self.qkv = nn.Linear(dim, dim * 3, qkv_bias)
        self.attn = nn.Dropout(attn_drop)
        self.dk = dim ** -0.5

        self.linear = nn.Linear(dim, dim)
        self.proj_ = nn.Dropout(proj_drop)
        
    def forward(self, x):

        # 输入[batch, N, C] -> 
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.head, C // self.head).permute(2, 0, 3, 1, 4)
        q = qkv[0]
        k = qkv[1]
        v = qkv[2]
        

        score = torch.matmul(q , k.transpose(-2, -1)) * self.dk
        score = torch.softmax(score, dim = -1)
        score = self.attn(score)

        x = torch.matmul(score, v).transpose(1,2)
        x = x.reshape(B, N, C)
        x = self.linear(x)
        x = self.proj_(x)

        return x
        pass

# MLP
class MLP(nn.Module):

    def __init__(self, in_features, hidden_features, out_features, drop_rate = 0.0):
        super().__init__()
        
        self.hidden = hidden_features or in_features
        self.output = out_features or in_features
        self.fc1 = nn.Linear(in_features, self.hidden)
        # self.relu = nn.ReLU()
        self.drop1 = nn.Dropout(drop_rate)
        self.fc2 = nn.Linear(self.hidden, self.output)
        self.drop2 = nn.Dropout(drop_rate)

    def forward(self, x):

        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)

        return x

class Block(nn.Module):
    
    def __init__(self, dim, head, mlp_rate, qkv_bias, attn_drop, proj_drop, drop_rate):
        super().__init__()

        self.norm1 = nn.LayerNorm(dim)
        self.MHA = SelfAttention(dim, head, qkv_bias, attn_drop, proj_drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(in_features = dim, hidden_features = int(dim * mlp_rate), out_features = None, drop_rate = drop_rate)

    def forward(self, x):

        x = x + self.MHA(self.norm1(x))
        x = x + self.mlp(self.norm2(x))

        return x
        pass

# vit组装
class VisionTransformer(nn.Module):

    def __init__(self, input_shape, patch_size, in_channels, num_class, num_features, depth, num_head, mlp_rate, qkv_bias, drop_rate, attn_drop, proj_drop):
        super().__init__()
        self.input_shape = input_shape #输入形状
        self.patch_size = patch_size #分成的块大小
        self.in_channels = in_channels #通道数
        self.num_class = num_class #输出类别数
        self.num_features = num_features #特征维度数
        self.depth = depth #transformer的层数
        self.num_head = num_head #头
        self.mlp_rate = mlp_rate #mlp比例
        self.qkv_bias = qkv_bias # 是否使用偏置
        self.drop_rate = drop_rate
        self.attn_drop = attn_drop
        self.proj_drop = proj_drop

        self.features_shape = [input_shape[1] // patch_size, input_shape[2] // patch_size] #[14, 14]
        self.num_patchs = self.features_shape[0] * self.features_shape[1]
        # 分割
        self.patch_embed = VisionPatchEmbedding(input_shape, patch_size, in_channels, num_features)

        # 添加类别
        self.cls_token = nn.Parameter(torch.zeros(1, 1, num_features)) #分类token
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patchs + 1, num_features)) #位置编码

        self.pos_drop = nn.Dropout(drop_rate)
        self.norm = nn.LayerNorm(self.num_features)

        # blocks
        self.blocks = nn.Sequential(
            *[
                Block(
                    dim = self.num_features,  #mlp_rate, qkv_bias, attn_drop, proj_drop, drop_rate
                    head = self.num_head,
                    mlp_rate = self.mlp_rate,
                    qkv_bias = self.qkv_bias,
                    attn_drop = self.attn_drop,
                    proj_drop= self.proj_drop,
                    drop_rate= self.drop_rate
                ) for i in range(depth)
            ]
        )
        self.head = nn.Linear(num_features, num_class) if num_class > 0 else nn.Identity()

    def forward_features(self, x):

        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim = 1)

        cls_token_pos_embed = self.pos_embed[:, 0:1, :]
        img_token_pos_embed = self.pos_embed[:, 1:, :]

        # 变形
        # img_token_pos_embed = img_token_pos_embed.view(1, self.features_shape[0], self.features_shape[1], -1).permute(0, 3, 1, 2) # [1,C,H,W]
        # pos_embed = torch.cat(cls_token_pos_embed, im)

        x = self.pos_drop(x + self.pos_embed)

        x = self.blocks(x)
        x = self.norm(x)

        return x[:, 0]
        pass

    def forward(self, x):

        x = self.forward_features(x)
        x = self.head(x)
        return x
        pass
# print(4 ** -0.5)
# x1 = torch.randn((2,4,3,5,6)).permute(2, 0, 3,1,4)

# x = x1[0]
# # x2 = torch.tensor([[5,6],[7,8]])
# print(x.size())

# x2 = nn.Parameter(torch.zeros(1, 2, 2))
# print(x2)
# print(x2)

# print(torch.matmul(x1,x2))
# print(x1*x2)

# x1 = x1.unsqueeze(0)
# # print(x1.size())
# hh = VisionPatchEmbedding(1, 16, 3, 768)
# print(hh(x1).size())
# CIFAR-10全量
# import torchvision.datasets as datasets

# train_dataset = datasets.CIFAR10(root='F:/deeplearn/data', train=True, download=True)
# test_dataset = datasets.CIFAR10(root='F:/deeplearn/data', train=False, download=True)