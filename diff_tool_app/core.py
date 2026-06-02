"""核心邏輯模組"""
import os
import hashlib
import math
import numpy as np
import threading
import concurrent.futures
from PIL import Image

import diff_tool_core
rectpack = diff_tool_core.rectpack 

# Packing 排序演算法
ALL_SORTS = [
    rectpack.SORT_AREA, rectpack.SORT_PERI, rectpack.SORT_DIFF, 
    rectpack.SORT_SSIDE, rectpack.SORT_LSIDE, rectpack.SORT_RATIO, rectpack.SORT_NONE
]

# Packing 配置演算法
ALL_ALGO_NAMES = [
    "MaxRectsBl", "MaxRectsBssf", "MaxRectsBaf", "MaxRectsBlsf",
    "SkylineBl", "SkylineMwf", "SkylineMwfl",
    "SkylineBlWm", "SkylineMwfWm", "SkylineMwflWm",
    "GuillotineBssfSas", "GuillotineBssfLas", "GuillotineBssfSlas", "GuillotineBssfLlas", "GuillotineBssfMaxas", "GuillotineBssfMinas",
    "GuillotineBlsfSas", "GuillotineBlsfLas", "GuillotineBlsfSlas", "GuillotineBlsfLlas", "GuillotineBlsfMaxas", "GuillotineBlsfMinas",
    "GuillotineBafSas", "GuillotineBafLas", "GuillotineBafSlas", "GuillotineBafLlas", "GuillotineBafMaxas", "GuillotineBafMinas",
]

# Step 1: 預檢查 packing 可行性
def _pack_worker_step1(rects_input, max_size, algo_name, s_algo):
    try:
        p_algo = getattr(rectpack, algo_name)
        packer = rectpack.newPacker(
            mode=rectpack.PackingMode.Offline, 
            bin_algo=rectpack.PackingBin.BBF, 
            pack_algo=p_algo, 
            sort_algo=s_algo, 
            rotation=True
        )
        for w, h, rid in rects_input:
            packer.add_rect(w, h, rid)
            
        packer.add_bin(max_size, max_size)
        packer.pack()
        
        packed_rects = packer.rect_list()
        packed_indices = {r[5] for r in packed_rects}
        return (len(packed_indices), packed_indices)
    except Exception:
        return (-1, set())

def _pack_worker_step2(clean_rects, bin_w, bin_h, algo_name, s_algo):
    try:
        p_algo = getattr(rectpack, algo_name)
        packer = rectpack.newPacker(
            mode=rectpack.PackingMode.Offline, 
            bin_algo=rectpack.PackingBin.BBF, 
            pack_algo=p_algo, 
            sort_algo=s_algo, 
            rotation=True
        )
        for w, h, rid in clean_rects:
            packer.add_rect(w, h, rid)
            
        packer.add_bin(bin_w, bin_h)
        packer.pack()
        
        rects = packer.rect_list()
        if len(rects) == len(clean_rects):
            curr_max_x, curr_max_y = 0, 0
            for r in rects:
                curr_max_x = max(curr_max_x, r[1] + r[3])
                curr_max_y = max(curr_max_y, r[2] + r[4])
            
            real_area = curr_max_x * curr_max_y
            return (real_area, curr_max_x, curr_max_y, rects)
    except Exception:
        pass
    return (float('inf'), 0, 0, [])


class AssetManager:
    """資源管理器 - 管理差異碎片的資源"""
    def __init__(self):
        self.assets = {}
        self.asset_meta = {}
        self.raw_fragments = [] 
        
    def register_raw_fragment(self, img_arr, x, y, source_file):
        self.raw_fragments.append({
            "arr": img_arr,
            "x": x,
            "y": y,
            "source": source_file,
            "final_asset_id": None,
        })
        return len(self.raw_fragments) - 1

    def finalize_assets(self):
        for frag in self.raw_fragments:
            arr = frag['arr']
            if arr.shape[2] == 4:
                mask = arr[:, :, 3] == 0
                arr[mask] = 0

            img = Image.fromarray(arr)
            img_byte_arr = img.tobytes()
            md5 = hashlib.md5(img_byte_arr).hexdigest()
            
            if md5 not in self.assets:
                self.assets[md5] = img
                self.asset_meta[md5] = {"w": arr.shape[1], "h": arr.shape[0]}
            
            frag['final_asset_id'] = md5


class AtlasPacker:
    """
    基於 Rectpack 的圖集打包器 (雙重暴力版)
    Step 1: 暴力嘗試將盡可能多的圖片塞入標準頁面
    Step 2: 暴力嘗試縮小該頁面的畫布尺寸
    """
    def __init__(self, size=2048):
        self.max_size = size
        self.padding = 2
        self.alignment = 4

    def _align_up(self, val):
        val = int(max(1, val)) + self.padding
        if val % self.alignment == 0:
            return val
        return val + (self.alignment - (val % self.alignment))

    def pack(self, asset_manager, cancel_event=None):
        all_items = []
        for uid, img in asset_manager.assets.items():
            all_items.append({
                'uid': uid, 'w': img.width, 'h': img.height, 'img': img,
                'area': img.width * img.height
            })
        
        # 初始排序
        all_items.sort(key=lambda x: x['area'], reverse=True)
        
        atlas_pages = []
        page_idx = 0
        
        while all_items:
            if cancel_event and cancel_event.is_set(): raise InterruptedError()

            # Step 1: 盡全力把能塞的都塞進這一頁
            # 這裡會返回屬於這一頁的 items 列表，以及剩餘的 items
            packed_items, remaining_items = self._fill_one_standard_page(all_items, cancel_event)

            if not packed_items:
                print(f"Critical: Item {all_items[0]['uid']} too big for atlas!")
                all_items.pop(0) 
                continue

            # Step 2: 針對這一頁選定的 items，暴力尋找最小的畫布尺寸
            best_layout = self._optimize_page_layout(packed_items, cancel_event)
            
            if best_layout:
                page_img = self._render_page(best_layout, page_idx, asset_manager, packed_items)
                atlas_pages.append(page_img)
            else:
                print("Layout optimization failed.")

            all_items = remaining_items
            page_idx += 1

        return atlas_pages

    def _fill_one_standard_page(self, items, cancel_event=None):
        """Step 1: 多執行緒並行發送 196 種 (28*7) 打包策略"""
        rects_input = []
        for i, item in enumerate(items):
            rects_input.append((self._align_up(item['w']), self._align_up(item['h']), i))

        best_packed_indices = set()
        max_packed_count = -1
        
        # 使用多執行緒處理 Packing
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            for algo_name in ALL_ALGO_NAMES:
                for s_algo in ALL_SORTS:
                    futures.append(executor.submit(_pack_worker_step1, rects_input, self.max_size, algo_name, s_algo))

            for future in concurrent.futures.as_completed(futures):
                if cancel_event and cancel_event.is_set():
                    for f in futures: f.cancel()
                    raise InterruptedError()

                count, indices = future.result()
                # 如果已經達到完美塞入所有圖片，立即提早退出！
                if count == len(items):
                    best_packed_indices = indices
                    max_packed_count = count
                    for f in futures: f.cancel()  # 取消其他多餘任務
                    break 
                
                # 否則記錄塞最多的那個方案
                if count > max_packed_count:
                    max_packed_count = count
                    best_packed_indices = indices

        packed_items = [items[i] for i in range(len(items)) if i in best_packed_indices]
        remaining_items = [items[i] for i in range(len(items)) if i not in best_packed_indices]
        
        return packed_items, remaining_items

    def _optimize_page_layout(self, items, cancel_event=None):
        """Step 2: 窮舉畫布尺寸，並多執行緒尋找最小面積"""
        clean_rects = []
        total_item_area = 0
        max_item_w = 0
        max_item_h = 0
        
        for i, item in enumerate(items):
            aw = self._align_up(item['w'])
            ah = self._align_up(item['h'])
            total_item_area += aw * ah
            max_item_w = max(max_item_w, aw)
            max_item_h = max(max_item_h, ah)
            clean_rects.append((aw, ah, i))

        candidates = {self.max_size, max(max_item_w, max_item_h)}
        ideal_side = int(math.sqrt(total_item_area))
        for m in [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]:
            candidates.add(int(ideal_side * m))
        candidates.update([512, 1024, 2048, 4096])

        valid_constraints = []
        for v in candidates:
            if v % self.alignment != 0: v += (self.alignment - (v % self.alignment))
            if max(max_item_w, max_item_h) <= v <= self.max_size:
                valid_constraints.append(v)
        
        if not valid_constraints: valid_constraints = [self.max_size]

        # --- 暴力窮舉 ---
        best_result = None
        min_real_area = float('inf')

        # 同樣使用 ThreadPool，將任務推入背景計算
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            for constraint in sorted(list(set(valid_constraints))):
                bin_configs = [(constraint, self.max_size), (self.max_size, constraint)]
                for (bin_w, bin_h) in bin_configs:
                    for algo_name in ALL_ALGO_NAMES:
                        for s_algo in ALL_SORTS:
                            futures.append(executor.submit(_pack_worker_step2, clean_rects, bin_w, bin_h, algo_name, s_algo))

            for future in concurrent.futures.as_completed(futures):
                if cancel_event and cancel_event.is_set():
                    for f in futures: f.cancel()
                    raise InterruptedError()

                real_area, curr_max_x, curr_max_y, rects = future.result()
                if real_area < min_real_area:
                    min_real_area = real_area
                    best_result = {'w': curr_max_x, 'h': curr_max_y, 'rects': rects}
                elif real_area == min_real_area and best_result:
                    curr_diff = abs(curr_max_x - curr_max_y)
                    best_diff = abs(best_result['w'] - best_result['h'])
                    if curr_diff < best_diff:  # 面積一樣時，優先選擇接近正方形的比例
                        best_result = {'w': curr_max_x, 'h': curr_max_y, 'rects': rects}

        return best_result

    def _render_page(self, layout, page_idx, asset_manager, items_of_this_page):
        page_w, page_h = int(layout['w']), int(layout['h'])
        canvas = Image.new("RGBA", (page_w, page_h), (0, 0, 0, 0))
        
        for r in layout['rects']:
            x, y, packed_w, packed_h, rid = int(r[1]), int(r[2]), int(r[3]), int(r[4]), r[5]
            item = items_of_this_page[rid]
            img = item['img']
            uid = item['uid']
            
            orig_aligned_w = self._align_up(item['w'])
            
            if abs(packed_w - orig_aligned_w) > 2: 
                img = img.transpose(Image.ROTATE_90)
                asset_manager.asset_meta[uid]['rotated'] = True
            else:
                asset_manager.asset_meta[uid]['rotated'] = False
            
            canvas.paste(img, (x, y))
            
            meta = asset_manager.asset_meta[uid]
            meta['atlas_index'] = page_idx
            meta['atlas_x'] = x
            meta['atlas_y'] = y
            
        return canvas


class Processor:
    print_lock = threading.Lock()

    @staticmethod
    def calculate_similarity_metrics(arr1, arr2):
        """
        計算兩個指標：
        1. diff_ratio: 差異像素佔總像素的比例
        2. grid_coverage: 差異分佈的網格覆蓋率 (取代脆弱的 BBox)
        """
        if arr1.shape != arr2.shape: 
            return 1.0, 1.0
            
        # 1. 計算差異 Mask
        eq = np.all(arr1 == arr2, axis=2)
        if arr1.shape[2] == 4:
            both_trans = (arr1[:,:,3] == 0) & (arr2[:,:,3] == 0)
            diff_mask = ~(eq | both_trans)
        else:
            diff_mask = ~eq
            
        total_pixels = arr1.shape[0] * arr1.shape[1]
        diff_count = np.sum(diff_mask)
        
        if diff_count == 0:
            return 0.0, 0.0
            
        diff_ratio = diff_count / total_pixels
        
        # 2. 計算 Grid Coverage (網格覆蓋率)
        # 將 Mask 切分為 32x32 的小區塊，計算有多少區塊是活躍的
        BLOCK_SIZE = 32
        h, w = diff_mask.shape
        
        # 為了使用 reshape，我們需要 padding 到 block_size 的倍數
        pad_h = (BLOCK_SIZE - h % BLOCK_SIZE) % BLOCK_SIZE
        pad_w = (BLOCK_SIZE - w % BLOCK_SIZE) % BLOCK_SIZE
        
        if pad_h > 0 or pad_w > 0:
            padded_mask = np.pad(diff_mask, ((0, pad_h), (0, pad_w)), mode='constant')
        else:
            padded_mask = diff_mask

        # Reshape 成 (Row_Blocks, Block_H, Col_Blocks, Block_W)
        new_h, new_w = padded_mask.shape
        reshaped = padded_mask.reshape(new_h // BLOCK_SIZE, BLOCK_SIZE, new_w // BLOCK_SIZE, BLOCK_SIZE)
        
        # 檢查每個 Block 裡面是否有任何 True
        # axis=(1, 3) 代表在每個 32x32 的小塊內做 OR 運算
        block_activity = reshaped.any(axis=(1, 3))
        
        active_blocks = np.sum(block_activity)
        total_blocks = block_activity.size
        
        grid_coverage = active_blocks / total_blocks
        
        return diff_ratio, grid_coverage

    @staticmethod
    def analyze_fragment_redundancy(mgr, g_name):
        """
        [僅分析與列印]
        計算並分析圖集碎片間的「高相似度」重疊區域，評估進一步去重的潛力。
        """
        out_lines = []
        out_lines.append(f"\n{'='*20} [{g_name}] 碎片去重潛力分析報告 {'='*20}")
        
        unique_assets = {}
        for frag in mgr.raw_fragments:
            uid = frag['final_asset_id']
            if uid not in unique_assets:
                unique_assets[uid] = {
                    'arr': frag['arr'],
                    'x': frag['x'],
                    'y': frag['y'],
                    'w': frag['arr'].shape[1],
                    'h': frag['arr'].shape[0]
                }

        uids = list(unique_assets.keys())
        redundancy_data = []
        total_potential_saving_px = 0
        analyzed_pairs = 0

        for i in range(len(uids)):
            for j in range(i + 1, len(uids)):
                uid1, uid2 = uids[i], uids[j]
                a1 = unique_assets[uid1]
                a2 = unique_assets[uid2]

                ix = max(a1['x'], a2['x'])
                iy = max(a1['y'], a2['y'])
                ir = min(a1['x'] + a1['w'], a2['x'] + a2['w'])
                ib = min(a1['y'] + a1['h'], a2['y'] + a2['h'])
                iw = ir - ix
                ih = ib - iy

                if iw > 0 and ih > 0:
                    analyzed_pairs += 1
                    crop1 = a1['arr'][iy - a1['y']:iy - a1['y'] + ih, ix - a1['x']:ix - a1['x'] + iw]
                    crop2 = a2['arr'][iy - a2['y']:iy - a2['y'] + ih, ix - a2['x']:ix - a2['x'] + iw]

                    is_opaque1 = crop1[:, :, 3] > 0
                    is_opaque2 = crop2[:, :, 3] > 0
                    both_opaque = is_opaque1 & is_opaque2

                    if not np.any(both_opaque):
                        continue

                    identical_pixels_mask = np.all(crop1 == crop2, axis=2) & both_opaque
                    identical_count = np.sum(identical_pixels_mask)

                    if identical_count > 1000:
                        area1 = np.sum(a1['arr'][:, :, 3] > 0)
                        area2 = np.sum(a2['arr'][:, :, 3] > 0)
                        
                        sim1 = identical_count / area1 if area1 > 0 else 0
                        sim2 = identical_count / area2 if area2 > 0 else 0

                        if sim1 > 0.3 or sim2 > 0.3:
                            redundancy_data.append({
                                'uid1': uid1[:6], 
                                'uid2': uid2[:6],
                                'identical_px': identical_count,
                                'sim1': sim1, 
                                'sim2': sim2,
                                'overlap_size': f"{iw}x{ih}"
                            })
                            total_potential_saving_px += identical_count

        redundancy_data.sort(key=lambda x: x['identical_px'], reverse=True)
        
        out_lines.append(f"總共獨立碎片數: {len(uids)} | 發生重疊的配對數: {analyzed_pairs}")
        if not redundancy_data:
            out_lines.append(">> 沒有發現具備去重價值的高相似碎片配對。")
        else:
            out_lines.append(f">> 發現 {len(redundancy_data)} 對高相似度碎片！")
            out_lines.append(f">> 若進行二次拆分，預估可節省圖集空間: {total_potential_saving_px:,} px (約 {total_potential_saving_px/(1024*1024):.2f} MP)\n")
            out_lines.append(f"{'碎片A':<8} | {'碎片B':<8} | {'共同面積(px)':<12} | {'佔A比例':<8} | {'佔B比例':<8} | {'交集尺寸'}")
            out_lines.append("-" * 75)
            
            for data in redundancy_data[:15]:
                out_lines.append(f"{data['uid1']:<8} | {data['uid2']:<8} | {data['identical_px']:<14,} | {data['sim1']*100:>5.1f}% | {data['sim2']*100:>5.1f}% | {data['overlap_size']}")
                
        out_lines.append(f"{'='*60}\n")

        final_report = "\n".join(out_lines)
        with Processor.print_lock:
            print(final_report)

    @staticmethod
    def process_group_thread(g_name, file_paths, queue_ref, config, cancel_event, rust_abort_flag):
        try:
            mgr = AssetManager()
            results = {}
            base_imgs_map = {}
            file_paths.sort()
            pending_file_data = {}
            clusters = [] 
            
            # 從 UI 接收動態參數
            SAFE_MERGE_DIFF = float(config.get('safe_merge_diff', 0.30))
            CONDITIONAL_DIFF_LIMIT = float(config.get('cond_diff_limit', 0.50))
            CONDITIONAL_COVERAGE_LIMIT = float(config.get('cond_bbox_limit', 0.60))

            # 1. 智慧 Sub-base 分群
            for fpath in file_paths:
                filename = os.path.basename(fpath)
                target_img = Image.open(fpath).convert("RGBA")
                target_arr = np.array(target_img)
                
                best_cluster_idx = -1
                min_diff_found = 1.1 # 初始化一個大於 1.0 的值

                for idx, cluster in enumerate(clusters):
                    # 使用該組的第一張圖作為「錨點」進行比對
                    rep_arr = cluster['files'][0][1]
                    diff_ratio, grid_coverage = Processor.calculate_similarity_metrics(rep_arr, target_arr)
                    
                    is_compatible = False
                    
                    # 判斷是否符合合併條件
                    if diff_ratio <= SAFE_MERGE_DIFF:
                        is_compatible = True
                    elif diff_ratio <= CONDITIONAL_DIFF_LIMIT and grid_coverage <= CONDITIONAL_COVERAGE_LIMIT:
                        is_compatible = True
                    
                    # 如果符合條件，且比之前找到的組更像（diff 更小）
                    if is_compatible and diff_ratio < min_diff_found:
                        min_diff_found = diff_ratio
                        best_cluster_idx = idx
                
                if best_cluster_idx != -1:
                    clusters[best_cluster_idx]['files'].append((filename, target_arr))
                else:
                    clusters.append({'files': [(filename, target_arr)]})

            # 2. 處理每個群組
            for i, cluster in enumerate(clusters):
                if cancel_event.is_set():
                    raise InterruptedError("Aborted by User")

                files = cluster['files']
                all_arrs = [f[1] for f in files]
                
                try:
                    base_arr = diff_tool_core.compute_conservative_base(all_arrs)
                except Exception as e:
                    print(f"Rust base generation failed: {e}, falling back to single frame.")
                    base_arr = all_arrs[0]
                
                base_img = Image.fromarray(base_arr)
                
                if i == 0: 
                    base_name = f"Base_{g_name}_Main.webp"
                else: 
                    base_name = f"Base_{g_name}_Sub{i}.webp"
                
                base_imgs_map[base_name] = base_img
                results[base_name] = {"type": "base", "group": g_name, "layers": []}

                h_map, w_map = base_arr.shape[:2]
                heatmap = np.zeros((h_map, w_map), dtype=np.uint32)
                
                for t_arr in all_arrs:
                    if t_arr.shape != base_arr.shape: 
                        continue
                    diff_mask = np.any(t_arr != base_arr, axis=2)
                    heatmap[diff_mask] += 1

                max_frag = int(config.get('max_fragments', 5))
                small_thresh = int(config.get('small_threshold', 1000))
                edge_margin = int(config.get('edge_margin', 8))
                
                if small_thresh <= 0:
                    small_thresh = int(h_map * w_map * 0.001)

                def _process_single_target(fname, target_arr):
                    if target_arr.shape != base_arr.shape: 
                        return fname, None, None
                    try:
                        diff_full, rect_tuples = diff_tool_core.process_diff_and_find_fragments(
                            base_arr, target_arr, heatmap, max_frag, small_thresh, edge_margin, rust_abort_flag
                        )
                        return fname, diff_full, rect_tuples
                    except Exception as e:
                        print(f"Rust processing error on {fname}: {e}")
                        return fname, None, None

                # 建立執行緒池 (使用 CPU 核心數)
                max_workers = max(1, os.cpu_count() or 4)
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = [executor.submit(_process_single_target, fname, arr) for fname, arr in files]
                    
                    for future in concurrent.futures.as_completed(futures):
                        if cancel_event.is_set():
                            for f in futures: f.cancel()
                            raise InterruptedError("Aborted by User")
                        fname, diff_full, rect_tuples = future.result()
                        if diff_full is None:
                            continue
                            
                        fragments = []
                        for (rx, ry, rw, rh) in rect_tuples:
                            crop_arr = diff_full[ry:ry+rh, rx:rx+rw]
                            fragments.append({
                                "arr": crop_arr,
                                "x": rx,
                                "y": ry
                            })
                            
                        frag_indices = []
                        for frag in fragments:
                            # 集中在主執行緒寫入 mgr，避免 Thread-safety 問題
                            idx = mgr.register_raw_fragment(frag['arr'], frag['x'], frag['y'], fname)
                            frag_indices.append(idx)
                        
                        pending_file_data[fname] = {
                            'base': base_name,
                            'frag_indices': frag_indices
                        }

            # 3. 生成圖集
            mgr.finalize_assets()

            # --- [新增] 在此處呼叫碎片相似度分析，並將結果列印到控制台 ---
            try:
                Processor.analyze_fragment_redundancy(mgr, g_name)
            except Exception as analyze_err:
                print(f"Analysis Error: {analyze_err}")
            # -------------------------------------------------------------

            for fname, info in pending_file_data.items():
                layer_instructions = []
                for idx in info['frag_indices']:
                    frag_data = mgr.raw_fragments[idx]
                    layer_instructions.append({
                        "asset_id": frag_data['final_asset_id'],
                        "x": int(frag_data['x']),
                        "y": int(frag_data['y'])
                    })
                
                results[fname] = {
                    "type": "derived",
                    "base": info['base'],
                    "layers": layer_instructions
                }

            packer = AtlasPacker(2048)
            atlas_pages = packer.pack(mgr, cancel_event) 
            
            queue_ref.put(("done", g_name, {
                "mgr": mgr,
                "atlases": atlas_pages,
                "mapping": results,
                "base_map": base_imgs_map,
                "files": [os.path.basename(f) for f in file_paths]
            }))
            
        except InterruptedError as e:
            queue_ref.put(("error", g_name, "Aborted by User"))
        except Exception as e:
            queue_ref.put(("error", g_name, str(e)))
            import traceback
            traceback.print_exc()
