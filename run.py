import os
from vit import VisionTransformer
from  dataloader import CIFAR10DaraLoad
import torch
import timm
import torch.optim as optim
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')   # 无窗口后端，只保存图片不弹窗
import matplotlib.pyplot as plt
import torch.nn as nn

# 训练脚本顶部加
GRAD_ACC = 16
def train(
        root = "F:/deeplearn/data/cifar-10-batches-py",
        img_size = 224,
        patch_size = 16,
        in_channels = 3,
        num_features = 768,
        depth = 12,
        num_heads = 12,
        mlp_rate = 4.0,
        qkv_bias = True,
        drop_rate = 0.0001,
        attn_drop = 0.0001,
        proj_drop = 0.0001,
        epochs = 20,
        batch_size = 4,
        num_workers = 4,
        lr = 1e-4,
        device = None
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    #数据
    train_loader, val_loader = CIFAR10DaraLoad(root, batch_size, num_workers, img_size)
    # 只采样一次
    print(len(val_loader.dataset))
    # print((val_loader.shape()))
    num_classes = len(train_loader.dataset.classes)
    input_shape = (in_channels, img_size, img_size)
    #模型
    model = VisionTransformer(
        input_shape=input_shape,
        patch_size=patch_size,
        in_channels=in_channels,
        num_class=num_classes,
        num_features=num_features,
        depth=depth,
        num_head=num_heads,
        mlp_rate=mlp_rate,
        qkv_bias=qkv_bias,
        drop_rate=drop_rate,
        attn_drop=attn_drop,
        proj_drop=proj_drop
        ).to(device)
    
    # print(model.state_dict().keys())
    # m = timm.create_model('vit_base_patch16_224', pretrained=True)
    # model.load_state_dict(m.state_dict(), strict=False)
    model.load_state_dict(
    {k: v for k, v in timm.create_model('vit_base_patch16_224', pretrained=True).state_dict().items()
     if not k.startswith('head.')},
    strict=False
)
    # print(m(torch.randn(1, 3, 224, 224)).shape)   # torch.Size([1, 1000])
    # return 0
    criterion = nn.CrossEntropyLoss()
    optimizer =optim.AdamW(model.parameters(), lr = lr, weight_decay=0.3)
    best_acc= 0
    train_loss_list, val_loss_list = [], []
    train_acc_list, val_acc_list = [], []



    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{epochs}")
        optimizer.zero_grad()
        for i, (img, label) in enumerate(pbar):
            img, label = img.to(device), label.to(device)
            out = model(img)
            loss = criterion(out, label) / GRAD_ACC
            loss.backward()
            
            # optimizer.step()
            total_loss += loss.item() * img.size(0) * GRAD_ACC
            _,pred = out.max(1)
            correct += pred.eq(label).sum().item()
            total += label.size(0)

            if (i + 1) % GRAD_ACC == 0 or (i + 1) == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

        train_loss = total_loss / total
        train_acc = correct / total
        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc)

        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                _, preds = outputs.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)
                
        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        val_loss_list.append(val_loss)
        val_acc_list.append(val_acc)

        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
        # 保存最优模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_vit.pth")
    
    # 可视化loss和acc
    plt.figure()
    plt.plot(train_loss_list, label="Train Loss")
    plt.plot(val_loss_list, label="Val Loss")
    plt.legend()
    plt.title("Loss Curve")
    plt.savefig("loss_curve.png")
    plt.figure()
    plt.plot(train_acc_list, label="Train Acc")
    plt.plot(val_acc_list, label="Val Acc")
    plt.legend()
    plt.title("Accuracy Curve")
    plt.savefig("acc_curve.png")
    print("训练完成，最优验证准确率：", best_acc)

if __name__ == "__main__":
    train()