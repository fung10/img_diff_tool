import os
import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

HAS_TORCH = True

class SquarePad:
    def __call__(self, image):
        w, h = image.size
        max_wh = max(w, h)
        hp = int((max_wh - w) / 2)
        vp = int((max_wh - h) / 2)
        padding = (hp, vp, max_wh - w - hp, max_wh - h - vp)
        return transforms.functional.pad(image, padding, fill=(0, 0, 0))

class ImageListDataset(Dataset):
    def __init__(self, file_paths, transform, mode='auto'):
        self.file_paths = file_paths
        self.transform = transform
        self.mode = mode

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        try:
            img = Image.open(path).convert("RGBA")
            alpha = img.split()[3]
            actual_mode = self.mode
            
            if actual_mode == 'auto':
                alpha_np = np.array(alpha)
                transparent_ratio = np.sum(alpha_np < 250) / alpha_np.size
                actual_mode = 'alpha' if transparent_ratio > 0.05 else 'gray'

            if actual_mode == 'alpha':
                # 剪影模式
                base_img = alpha
                final_img = Image.merge("RGB", (base_img, base_img, base_img))
                
            elif actual_mode == 'edge':
                # 線稿模式 (邊緣檢測)
                bg = Image.new("RGB", img.size, (255, 255, 255))
                bg.paste(img, mask=alpha)
                gray = bg.convert("L")
                edges = gray.filter(ImageFilter.FIND_EDGES) 
                final_img = Image.merge("RGB", (edges, edges, edges))
                
            elif actual_mode == 'gray':
                # 灰階模式
                bg = Image.new("RGB", img.size, (255, 255, 255))
                bg.paste(img, mask=alpha)
                base_img = bg.convert("L")
                final_img = Image.merge("RGB", (base_img, base_img, base_img))
                
            else:
                # RGB 全彩模式
                bg = Image.new("RGB", img.size, (255, 255, 255))
                bg.paste(img, mask=alpha)
                final_img = bg

            return self.transform(final_img), idx
        except Exception as e:
            return torch.zeros((3, 224, 224)), idx

class SpatiallyAwareMobileNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        base_model = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
        self.features = base_model.features

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return x

class SmartGrouper:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[*] AI 引擎初始化中... 使用設備: {self.device}")
        
        self.model = SpatiallyAwareMobileNet()
        self.model.to(self.device)
        self.model.eval()
        
        self.preprocess = transforms.Compose([
            SquarePad(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def group_files(self, file_paths, threshold1=0.9, threshold2=0.85, mode='auto', batch_size=32, num_workers=4, progress_callback=None):
        """
        主控函數：支援兩階段聚類
        """
        if not file_paths: return {}
        
        total_files = len(file_paths)
        print(f"[*] 開始處理 {total_files} 張圖片 (Mode: {mode})...")

        if mode == 'alpha+rgb':
            print(f"[*] 啟動兩階段聚類 (Stage 1: Alpha, Stage 2: RGB)")
            
            # 第一階段：用 Alpha 粗分
            stage1_groups = self._run_clustering_pass(file_paths, threshold1, 'alpha', batch_size, num_workers, progress_callback)
            
            final_groups = {}
            print(f"\n[*] 進入第二階段 RGB 細分...")
            # 第二階段：對每個大組用 RGB 細分
            for leader, sub_files in stage1_groups.items():
                if len(sub_files) == 1:
                    final_groups[leader] = sub_files
                else:
                    # 傳入 None 避免進度條亂跳
                    sub_groups = self._run_clustering_pass(sub_files, threshold2, 'rgb', batch_size, num_workers, None)
                    for sub_leader, sub_sub_files in sub_groups.items():
                        final_groups[sub_leader] = sub_sub_files
                        
            print(f"[*] 兩階段總分組完成，共 {len(final_groups)} 組\n")
            return final_groups
        else:
            final_groups = self._run_clustering_pass(file_paths, threshold1, mode, batch_size, num_workers, progress_callback)
            print(f"[*] 總分組完成，共 {len(final_groups)} 組\n")
            return final_groups

    def _run_clustering_pass(self, file_paths, threshold, mode, batch_size, num_workers, progress_callback):
        """核心聚類邏輯"""
        dataset = ImageListDataset(file_paths, self.preprocess, mode=mode)
        nw = min(num_workers, 2) if os.name == 'nt' else num_workers
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=nw)

        all_features = []
        valid_indices = []
        processed_count = 0
        total_files = len(file_paths)

        with torch.no_grad():
            for batch_imgs, batch_idxs in loader:
                batch_imgs = batch_imgs.to(self.device)
                features = self.model(batch_imgs)
                features = F.normalize(features, p=2, dim=1)
                
                all_features.append(features.cpu())
                valid_indices.extend(batch_idxs.tolist())
                
                processed_count += len(batch_idxs)
                if progress_callback: progress_callback(processed_count, total_files, f"extracting ({mode})")

        features_matrix = torch.cat(all_features)
        
        print(f"[*] 特徵提取 ({mode}) 完成，開始矩陣運算聚類...")
        if progress_callback: progress_callback(0, 0, "clustering")

        sim_matrix = torch.mm(features_matrix, features_matrix.t())

        groups = {}
        visited = set()
        idx_to_path = {idx: file_paths[idx] for idx in valid_indices}
        sim_numpy = sim_matrix.numpy()

        for i in range(len(valid_indices)):
            real_idx_i = valid_indices[i]
            path_i = idx_to_path[real_idx_i]
            if path_i in visited: continue
            
            leader_name = os.path.basename(path_i)
            groups[leader_name] = [path_i]
            visited.add(path_i)
            
            row = sim_numpy[i]
            similar_indices = np.where(row >= threshold)[0]
            
            for j in similar_indices:
                if i == j: continue
                real_idx_j = valid_indices[j]
                path_j = idx_to_path[real_idx_j]
                if path_j in visited: continue
                
                groups[leader_name].append(path_j)
                visited.add(path_j)

        print(f"  -> 此階段 ({mode}) 分組結束，產生 {len(groups)} 組")
        return groups
