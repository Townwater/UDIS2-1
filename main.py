import argparse
import os
import shutil
import cv2
import numpy as np
import torch
import networkx as nx
from torch.utils.data import DataLoader
import torch.nn.functional as F
from Warp.Codes.dataset import SceneDataset
from Warp.Codes.network import Network as Wnet, get_norm_mesh, get_rigid_mesh, H2Mesh
from Warp.Codes.utils import torch_DLT,torch_homo_transform,torch_tps_transform
from Warp.Codes.cross_and_swin import ResNet50Encoder
from Composition.Codes.network import Network as Cnet

def clear_temp_dirs(processed_dir):
    temp_dirs = ['warp1', 'warp2', 'mask1', 'mask2', 'ave_fusion', 'learned_mask1', 'learned_mask2', 'final_mask']
    for d in temp_dirs:
        dir_path = os.path.join(processed_dir, d)
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)  # 刪除資料夾
            # print("已刪除資料夾!")
        os.makedirs(dir_path)  # 重建空資料夾
def scaled_resize_pad(image):
    if isinstance(image, np.ndarray):
        if image.ndim == 3 and image.shape[2] == 3:
            image = np.transpose(image, (2, 0, 1))  # HWC → CHW
        if image.ndim == 2:
            image = np.expand_dims(image, axis=0)
        image = torch.from_numpy(image) #從numpy 轉成 tensor
        image = image.unsqueeze(0)  # [1,C,H,W] 為了符合後續interpolate的操作 tensor shape必須有batch 維度
    
    _,_,h,w = image.shape
    scale = 512/max(h,w)
    new_h = int(h*scale)
    new_w = int(w*scale)
    
    pad_h = 512 - new_h
    pad_w = 512 - new_w

    # 上下左右平均補，不讓影像偏移
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    if image.shape[1] == 3:
        resized_image = F.interpolate(image, size=(new_h, new_w), mode="bilinear")
        padded_image = F.pad(resized_image, (pad_left, pad_right, pad_top, pad_bottom), value=-1.0)
    if image.shape[1] == 1:
        resized_image = F.interpolate(image, size=(new_h, new_w), mode="nearest")
        padded_image = F.pad(resized_image, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)
    padded_image = padded_image.squeeze(0)
    return padded_image, scale

def compute_similarity_matrix(images, encoder, mask):
    images = images.to('cuda')
    B,N,C,H,W = images.shape
    if N < 2:
        print("只剩一張圖，結束！")
        return None
    images = images.view(B*N,C,H,W)
    print(f"images.shape = {images.shape}")
    
    with torch.no_grad():
        features = encoder(images,mask)
        print(f"features.shape = {features.shape}")
    
#=================cosin_similarity========================
    global_sim = features @ features.T
    global_sim.fill_diagonal_(0)    
    print(f"global_sim = {global_sim}")
    idx_i, idx_j = torch.triu_indices(N, N, offset=1)
    sims = global_sim[idx_i, idx_j]
    sorted_idx = torch.argsort(sims, descending=True)
    # print(sorted_idx)
    used = set()
    pairs = []

    for k in sorted_idx:
        sim_value = sims[k].item()
        if sim_value < 0.85:     
            continue
        i = idx_i[k].item()
        j = idx_j[k].item()

        if i in used or j in used:
            continue

        pairs.append((i, j))
        used.add(i)
        used.add(j)

        # 若全部配好就停止
        if len(used) == N:
            break
    return pairs
class UDIS2_multi_stitching:
    def __init__(self, embed_dim, warp_model_path, comp_model_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        # 1. 初始化模型
        self.feature_encoder = ResNet50Encoder(embed_dim=embed_dim).to(self.device)
        self.warp_net = self._load_warp_model(warp_model_path)
        self.compo_net = self._load_comp_model(comp_model_path)

        self.feature_encoder.eval() 
        self.warp_net.eval()
        self.compo_net.eval()
    def stitch(self, images, semi_processed_scene_path, threshold=0.88):
        # images_tensor: [N, 3, H, W]
        N,_,img_h,img_w= images.shape
        # 1. 計算相似度矩陣
        sim_matrix = self._calculate_sim_matrix(images)

        # 2. 進行分群
        groups = self._group_images(sim_matrix, threshold=threshold)
        stitched_results = []
    
        # 3. 針對每個群組獨立拼接
        for group_idx, nodes in enumerate(groups):
            if len(nodes) < 2:
                print(f"群組 {group_idx} 只有一張影像，跳過拼接。")
                continue
                
            # 提取該群組的影像索引
            group_nodes = list(nodes)
            group_images = images[group_nodes]
            
            # 在群組內選出該組的 ref_idx
            sub_sim_matrix = sim_matrix[group_nodes][:, group_nodes]
            local_ref_idx_in_group = sub_sim_matrix.sum(dim=1).argmax().item()
            
            print(f"處理群組 {group_idx}: 成員 {group_nodes}, 基準圖索引為 {group_nodes[local_ref_idx_in_group]}")
            ref_img = group_images[local_ref_idx_in_group:local_ref_idx_in_group+1]
            # 4. 獲取位移 (Estimation)
            # 儲存所有圖片相對基準圖的頂點座標 (用於計算畫布大小)
            # 基準圖的四個角座標是初始座標
            all_corners = [torch.tensor([[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]]).to(self.device)]
            group_offsets = []
            for i in range(len(group_images)):
                if i == local_ref_idx_in_group:
                    group_offsets.append(None)
                    continue
                
                with torch.no_grad():
                    # 你的 warp_net 回傳 offset_1 ([1,4,2]) 和 offset_2
                    off1, off2 = self.warp_net(ref_img, group_images[i:i+1])
                    group_offsets.append({'off1': off1, 'off2': off2})
                    
                    # 計算這張圖變形後的四個角位置
                    src_p = torch.tensor([[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]]).to(self.device)
                    dst_p = src_p + off1.squeeze(0).view(4, 2)# 這是 Stage 1 的粗略對齊位置
                    all_corners.append(dst_p)

            # 5. 計算全局畫布座標 (Global Canvas) 
            all_corners_stack = torch.stack(all_corners) # [M, 4, 2]
            x_min = torch.min(all_corners_stack[:, :, 0]).item()
            y_min = torch.min(all_corners_stack[:, :, 1]).item()
            x_max = torch.max(all_corners_stack[:, :, 0]).item()
            y_max = torch.max(all_corners_stack[:, :, 1]).item()
            
            # 畫布尺寸與平移量
            out_w = int(np.ceil(x_max - x_min))
            out_h = int(np.ceil(y_max - y_min))

            print(f"群組 {group_idx} 畫布大小: {out_w}x{out_h}")
            # 6. 執行 Warping (對齊到全局畫布)
            # 用來存放這一組在大畫布上對齊好的影像與 Mask
            warped_images = []
            warped_masks = []

            for i in range(len(group_images)):
                if i == local_ref_idx_in_group:
                    # 基準圖
                    warp_img, warp_mask = self._apply_simple_shift(group_images[i:i+1], x_min, y_min, out_h, out_w)
                else:
                    # 其他圖
                    warp_img, warp_mask = self._apply_tps_warp_with_shift(group_images[i:i+1], group_offsets[i], 
                                                                    x_min, y_min, out_h, out_w)
                
                warped_images.append(warp_img)
                warped_masks.append(warp_mask)
            # 7. 影像融合 (Composition)
            ordered_imgs = [warped_images[local_ref_idx_in_group]] + \
                        [img for i, img in enumerate(warped_images) if i != local_ref_idx_in_group]
            ordered_masks = [warped_masks[local_ref_idx_in_group]] + \
                            [m for i, m in enumerate(warped_masks) if i != local_ref_idx_in_group]

            # 初始畫布
            canvas_img = ordered_imgs[0]
            canvas_mask = ordered_masks[0]

            for i in range(1, len(ordered_imgs)):
                next_img = ordered_imgs[i]
                next_mask = ordered_masks[i]
                
                with torch.no_grad():
                    # 1. 取得模型輸出的權重 (out)
                    out = self.compo_net(canvas_img, next_img, canvas_mask, next_mask)
                    
                    # 2. 套用 build_model 的遮罩邏輯
                    m1 = canvas_mask
                    m2 = next_mask
                    
                    learned_mask1 = (m1 - m1*m2) + m1*m2*out
                    learned_mask2 = (m2 - m1*m2) + m1*m2*(1-out)
                    
                    # 3. 融合像素
                    canvas_img = (canvas_img + 1.0) * learned_mask1 + (next_img + 1.0) * learned_mask2 - 1.0
                    
                    # 4. 更新畫布遮罩 (兩圖聯集)
                    canvas_mask = torch.clamp(m1 + m2, 0, 1)
        stitched_results.append(canvas_img) # 收集每一群組的結果
        return stitched_results
        
    def _load_warp_model(self, path):
        # 這裡實例化 UDIS2 的 Warp 網路結構並載入權重
        model = Wnet().to(self.device)
        model.load_state_dict(torch.load(path)['model'])
        print('load warp model from {}!'.format(path))
        return model 
    def _load_comp_model(self, path):
        # 這裡實例化 UDIS2 的 Composition 網路結構
        model = Cnet().to(self.device)
        model.load_state_dict(torch.load(path)['model'])
        print('load composition model from {}!'.format(path))
        return model
    def _calculate_sim_matrix(self, images):
        features = self.feature_encoder(images,mask = None)
        sim_matrix = F.cosine_similarity(features.unsqueeze(1), features.unsqueeze(0), dim=2)
        return sim_matrix
    def _group_images(self, sim_matrix, threshold):
        """
        sim_matrix: [N, N] 的相似度矩陣
        threshold: 相似度閾值，低於此值視為無關聯
        """
        N = sim_matrix.shape[0]
        # 建立一個無向圖
        G = nx.Graph()
        G.add_nodes_from(range(N))
        
        # 遍歷矩陣，若相似度高於閾值則建立邊
        for i in range(N):
            for j in range(i + 1, N):
                if sim_matrix[i][j] > threshold:
                    G.add_edge(i, j)
        
        # 找出所有連通分量 (即獨立的拼接群組)
        # 結果會像這樣: [{0, 1, 2}, {3, 4}]
        groups = list(nx.connected_components(G))
        print(f"總影像數: {N}, 成功分為 {len(groups)} 個群組。")
        return groups
    def _process_group(self, group_images, local_ref_idx):
        # 1. 估計所有圖片相對 ref 的 off1, off2
        motions = self._estimate_motions(group_images, local_ref_idx)
        
        # 2. 核心：計算能容納所有變形影像的畫布資訊
        # canvas_info 包含 out_h, out_w 以及平移量 shift_x, shift_y
        canvas_info = self._calculate_canvas_info(motions, group_images.shape[-2:])
        
        # 3. 執行對齊，生成大畫布上的 Warped Images & Masks
        # 這裡會用到 torch_tps_transform 並加上平移量
        warped_data = self._apply_warp_to_canvas(group_images, motions, local_ref_idx, canvas_info)
        
        # 4. 遞迴融合
        # final_result 是一張帶黑邊的大圖, final_mask 是它的有效區域
        final_result, final_mask = self._recursive_compose(warped_data, local_ref_idx)
        
        return final_result, final_mask
    def _apply_simple_shift(self, img, x_min, y_min, out_h, out_w):
        """
        img: [1, 3, H, W] (值域 -1 ~ 1)
        x_min, y_min: 全局最小座標 (width_min, height_min)
        out_h, out_w: 畫布尺寸
        """
        _, _, img_h, img_w = img.size()
        
        # 建立 UDIS2 特有的座標變換矩陣 (歸一化座標變換)
        N_tensor = torch.tensor([[img_w / 2.0, 0., img_w / 2.0],
                                [0., img_h / 2.0, img_h / 2.0],
                                [0., 0., 1.]]).to(self.device)
        M_tensor = torch.tensor([[out_w / 2.0, 0., out_w / 2.0],
                                [0., out_h / 2.0, out_h / 2.0],
                                [0., 0., 1.]]).to(self.device)
        
        # 平移矩陣：將 (0,0) 搬到 (-x_min, -y_min) 在大畫布的位置
        # 注意：這裡 I_ 的第三欄是平移量
        I_ = torch.tensor([[1., 0., -x_min],
                        [0., 1., -y_min],
                        [0., 0., 1.]]).to(self.device)
        
        N_tensor_inv = torch.inverse(N_tensor)
        I_mat = torch.matmul(torch.matmul(N_tensor_inv, I_), M_tensor).unsqueeze(0)
        
        # 準備遮罩
        mask = torch.ones_like(img).to(self.device)
        
        # 執行變換 (UDIS2 慣例：輸入 cat 遮罩，數值 +1 避免邊界黑區混淆)
        combined = torch.cat((img + 1.0, mask), 1)
        warped_all = torch_homo_transform.transformer(combined, I_mat, (int(out_h), int(out_w)))
        
        warped_img = warped_all[:, 0:3, ...] - 1.0
        warped_mask = warped_all[:, 3:6, ...]
        
        return warped_img, warped_mask
    def _apply_tps_warp_with_shift(self, img, offsets, x_min, y_min, out_h, out_w):
        """
        offsets: 包含 'off1' [1,4,2] 和 'off2' [1, G, G, 2] 的字典
        """
        batch_size, _, img_h, img_w = img.size()
        off1 = offsets['off1'] # 已經 reshape 過的 [1, 4, 2]
        off1 = off1.view(-1, 4, 2)

        off2 = offsets['off2'] # [1, GH, GW, 2]
        _, gh_plus_1, gw_plus_1, _ = off2.size() # 從 off2 拿網格解析度
        grid_h = gh_plus_1 - 1
        grid_w = gw_plus_1 - 1

        # 1. 算出原始 TPS 網格
        src_p = torch.tensor([[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]]).to(self.device)
        src_p = src_p.unsqueeze(0).expand(batch_size, -1, -1)
        dst_p = src_p + off1 # 加上 Homography 位移
        
        H = torch_DLT.tensor_DLT(src_p, dst_p)
        rigid_mesh = get_rigid_mesh(batch_size, img_h, img_w) # 你原本的輔助函數
        ini_mesh = H2Mesh(H, rigid_mesh) # 你原本的輔助函數
        
        # 加上 Stage 2 的精細位移 (注意縮放倍率，你原始 code 是 512)
        off2_scaled = torch.stack([off2[...,0]*img_w/512, off2[...,1]*img_h/512], 3)
        mesh = ini_mesh + off2_scaled.reshape(batch_size, grid_h+1, grid_w+1, 2)
        
        # 2. 全局平移補償 (關鍵步驟)
        mesh_trans = torch.stack([mesh[..., 0] - x_min, mesh[..., 1] - y_min], 3)
        
        # 3. 歸一化網格以供 transformer 使用
        norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)
        norm_mesh = get_norm_mesh(mesh_trans, out_h, out_w)
        
        # 4. 執行 TPS 變換
        mask = torch.ones_like(img).to(self.device)
        combined = torch.cat([img + 1.0, mask], 1)
        tps_all = torch_tps_transform.transformer(combined, norm_mesh, norm_rigid_mesh, (int(out_h), int(out_w)))
        
        warped_img = tps_all[:, 0:3, ...] - 1.0
        warped_mask = tps_all[:, 3:6, ...]
        
        return warped_img, warped_mask



def process_scene(processed_dir, batch_value, encoder, wnet, cnet, scene_num, threshold=0.7):
    # 初始化：清空半處理資料夾
    first_round = True
    round_idx = 0
    masks = None
    while True:
        round_idx += 1
        path_processed = os.path.join(processed_dir, scene_num)
        print(path_processed)
        print(f"第{round_idx}輪處理! Threshold = {threshold}")
        if first_round:
            with torch.no_grad():
                pairs = compute_similarity_matrix(batch_value, encoder, mask=None)  # shape: (N, N)
            first_round =False
        else:
            batch_value = load_images_as_batch(data_path)
            masks = load_masks_as_batch(mask_path)
            print(f"masks.shape = {masks.shape}")
            with torch.no_grad():
                pairs = compute_similarity_matrix(batch_value, encoder, mask=masks )  # shape: (N, N)
        print(f"pairs:{pairs}")
        if pairs == None:
            print(f"處理完畢，無更多配對")
            break
        # sim_scores = (sim_scores + 1.0) / 2.0  
        # pairs = find_best_pairs_greedy(sim_scores, threshold)
        # print(pairs)
        clear_temp_dirs(path_processed)
        print(f"資料夾清理完畢!")
        batch_value = batch_value.squeeze(0)
        for idx, (idx1, idx2) in enumerate(pairs):
#==========================================Warp================================================================
            if masks != None:
                feature_mask1 = masks[idx1].unsqueeze(0)   # [1, 1, H, W]
                feature_mask2 = masks[idx2].unsqueeze(0)   # [1, 1, H, W]    
                if torch.cuda.is_available():
                    feature_mask1 = feature_mask1.cuda()
                    feature_mask2 = feature_mask2.cuda()
            else:
                feature_mask1 = None
                feature_mask2 = None
                
            path_warp1 = os.path.join(path_processed, 'warp1')
            path_warp2 = os.path.join(path_processed, 'warp2')
            path_mask1 = os.path.join(path_processed, 'mask1')
            path_mask2 = os.path.join(path_processed, 'mask2')
            path_learned_mask1 = os.path.join(path_processed, 'learned_mask1')
            path_learned_mask2 = os.path.join(path_processed, 'learned_mask2')
            path_final_mask = os.path.join(path_processed, 'final_mask')
            inpu1_tesnor = batch_value[idx1].unsqueeze(0) 
            inpu2_tesnor = batch_value[idx2].unsqueeze(0)
            if torch.cuda.is_available():
                inpu1_tesnor = inpu1_tesnor.cuda()
                inpu2_tesnor = inpu2_tesnor.cuda()
            with torch.no_grad():
                batch_out = wout_model(wnet, inpu1_tesnor, inpu2_tesnor, feature_mask1, feature_mask2)
            final_warp1 = batch_out['final_warp1']
            final_warp1_mask = batch_out['final_warp1_mask']
            final_warp2 = batch_out['final_warp2']
            final_warp2_mask = batch_out['final_warp2_mask']

            final_warp1 = ((final_warp1[0]+1)*127.5).cpu().detach().numpy().transpose(1,2,0)
            final_warp2 = ((final_warp2[0]+1)*127.5).cpu().detach().numpy().transpose(1,2,0)
            final_warp1_mask = final_warp1_mask[0].cpu().detach().numpy().transpose(1,2,0)
            final_warp2_mask = final_warp2_mask[0].cpu().detach().numpy().transpose(1,2,0)

            filename = str(idx+1).zfill(6) + ".jpg"
            # print(os.path.join(path_warp1, filename))
            cv2.imwrite(os.path.join(path_warp1, filename), final_warp1)
            cv2.imwrite(os.path.join(path_warp2, filename), final_warp2)
            cv2.imwrite(os.path.join(path_mask1, filename), final_warp1_mask * 255)
            cv2.imwrite(os.path.join(path_mask2, filename), final_warp2_mask * 255)
#===============================================================================================================            
#=================================================Composition===================================================
            warp1 = cv2.imread(os.path.join(path_warp1, filename))
            warp1 = warp1.astype(dtype=np.float32)
            warp1 = (warp1 / 127.5) - 1.0
            warp1 = np.transpose(warp1, [2, 0, 1])

            # load image2
            warp2 = cv2.imread(os.path.join(path_warp2, filename))
            warp2 = warp2.astype(dtype=np.float32)
            warp2 = (warp2 / 127.5) - 1.0
            warp2 = np.transpose(warp2, [2, 0, 1])

            # load mask1
            mask1 = cv2.imread(os.path.join(path_mask1, filename))
            mask1 = mask1.astype(dtype=np.float32)
            mask1 = np.expand_dims(mask1[:,:,0], 2) / 255
            mask1 = np.transpose(mask1, [2, 0, 1])

            # load mask2
            mask2 = cv2.imread(os.path.join(path_mask2, filename))
            mask2 = mask2.astype(dtype=np.float32)
            mask2 = np.expand_dims(mask2[:,:,0], 2) / 255
            mask2 = np.transpose(mask2, [2, 0, 1])

            # convert to tensor
            warp1_tensor = torch.tensor(warp1).unsqueeze(0)
            warp2_tensor = torch.tensor(warp2).unsqueeze(0)
            mask1_tensor = torch.tensor(mask1).unsqueeze(0)
            mask2_tensor = torch.tensor(mask2).unsqueeze(0)

            if torch.cuda.is_available():
                warp1_tensor = warp1_tensor.cuda()
                warp2_tensor = warp2_tensor.cuda()
                mask1_tensor = mask1_tensor.cuda()
                mask2_tensor = mask2_tensor.cuda()
                
            with torch.no_grad():
                batch_out = cout_model(cnet, warp1_tensor, warp2_tensor, mask1_tensor, mask2_tensor)

            stitched_image = batch_out['stitched_image']
            learned_mask1 = batch_out['learned_mask1']
            learned_mask2 = batch_out['learned_mask2']

            stitched_image = ((stitched_image[0]+1)*127.5).cpu().detach().numpy().transpose(1,2,0)
            learned_mask1 = (learned_mask1[0]*255).cpu().detach().numpy()
            learned_mask2 = (learned_mask2[0]*255).cpu().detach().numpy()    

            mask1_bool = learned_mask1 > 0
            mask2_bool = learned_mask2 > 0
            
            geo_mask = (~mask1_bool) & (~mask2_bool)
            gray = stitched_image.mean(axis=2)
            content_mask = gray < 3

            final_mask = (geo_mask | content_mask).astype(np.float32)*255
            # final_mask = geo_mask.astype(np.float32)*255

            # final_mask = np.logical_and(learned_mask1 == 0, learned_mask2 == 0).astype(np.float32)*255
            final_mask = 255-final_mask
            # stitched_image = crop_non_black_region(stitched_image,final_mask)

            learned_mask1 = learned_mask1.transpose(1,2,0)
            learned_mask2 = learned_mask2.transpose(1,2,0)
            final_mask = final_mask.transpose(1,2,0)

            path = str(idx+1).zfill(6) + ".jpg"
            ave_path = os.path.join(path_processed, 'ave_fusion')
            ave_path = os.path.join(ave_path, path)
            path_learned_mask1 = os.path.join(path_learned_mask1, path)
            path_learned_mask2 = os.path.join(path_learned_mask2, path)
            path_final_mask = os.path.join(path_final_mask, path)
            print(f"composition_save_path : {ave_path}")
            cv2.imwrite(ave_path, stitched_image)
            cv2.imwrite(path_learned_mask1, learned_mask1)
            cv2.imwrite(path_learned_mask2, learned_mask2)
            cv2.imwrite(path_final_mask, final_mask)
        
        data_path = os.path.join(path_processed, 'ave_fusion')
        mask_path = os.path.join(path_processed, 'final_mask')
        torch.cuda.empty_cache()
        # break
    

def prepare_folders(semi_processed_path, scene_path):
    os.makedirs(semi_processed_path, exist_ok=True)
    sub_scenes = [d for d in os.listdir(scene_path) if os.path.isdir(os.path.join(scene_path, d))]
    sub_dirs = [
        'warp1', 'warp2', 'mask1', 'mask2', 
        'ave_fusion', 'learned_mask1', 'learned_mask2', 'final_mask'
    ]
    for item in sub_scenes:
        # 建立場景根目錄 (例如: semi_processed/scene_001)
        processed_subdir = os.path.join(semi_processed_path, item)
        
        for sub_dir in sub_dirs:
            target_path = os.path.join(processed_subdir, sub_dir)
            # exist_ok=True 代表資料夾若已存在，不會噴錯，也不需要額外寫 if check
            os.makedirs(target_path, exist_ok=True)
            
    print(f"成功初始化 {len(sub_scenes)} 個場景的儲存結構。")


def test(args):
    test_data = SceneDataset(data_path=args.test_path)
    test_loader = DataLoader(dataset=test_data, batch_size=args.batch_size, num_workers=1, shuffle=False, drop_last=False)
    stitcher = UDIS2_multi_stitching(embed_dim = args.embed_dim, 
                                     warp_model_path = args.warp_model_path, 
                                     comp_model_path = args.comp_model_path, 
                                     device='cuda')
    root_path = args.root_path
    scene_path = args.test_path
    semi_processed_path = os.path.join(root_path, 'semi-processed')
    prepare_folders(semi_processed_path, scene_path)
    print("##################start testing#######################")
    # 找 scene_path 底下所有資料夾（假設每個資料夾是不同場景）
    for images_idx, images in enumerate(test_loader):
        scene_idx = images_idx +1
        images = images.squeeze(0).cuda() 
        print(f"i = {images_idx} , batach_value.shape = {images.shape}")
        scene_num = 'scene' + str(scene_idx).zfill(4)
        print(f"開始處理場景{scene_num}")
        semi_processed_scene_path = os.path.join(semi_processed_path,scene_num)
        stitcher.stitch(images,semi_processed_path)
        print(f"場景{scene_idx}處理完畢!")
        torch.cuda.empty_cache()
    print("##################end testing#######################")
if __name__=="__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--root_path', type=str, default=r"D:\UDIS2")
    parser.add_argument('--test_path', type=str, default=r'D:\UDIS2\sorted_image_testing_set')  

    parser.add_argument('--embed_dim', type=int, default=256)  
    parser.add_argument('--warp_model_path', type=str, default=r'D:\UDIS2\Warp\stiched_model\epoch400_model.pth')  
    parser.add_argument('--comp_model_path', type=str, default=r'D:\UDIS2\Composition\model\epoch050_model.pth')  
    

    print('<==================== Loading data ===================>\n')

    args = parser.parse_args()
    print(args)
    test(args)



