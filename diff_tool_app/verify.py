"""驗證引擎模組"""
import os
import queue
import numpy as np
from PIL import Image


class VerificationEngine:
    """驗證引擎"""
    
    @staticmethod
    def verify_group(g_name, processed_data, raw_file_paths, queue_ref):
        """驗證處理結果"""
        try:
            results = []
            path_map = {os.path.basename(p): p for p in raw_file_paths}
            
            mapping = processed_data['mapping']
            base_map = processed_data['base_map']
            atlases = processed_data['atlases']
            mgr = processed_data['mgr']
            
            for fname in processed_data['files']:
                if fname not in mapping: 
                    continue
                
                info = mapping[fname]
                target_path = path_map.get(fname)
                if not target_path: 
                    continue
                
                reconstructed_img = None
                
                if info['type'] == 'base':
                    base_name = info.get('base', fname) 
                    reconstructed_img = base_map.get(base_name)
                    if reconstructed_img:
                        reconstructed_img = reconstructed_img.copy()
                else:
                    base_name = info['base']
                    base_img = base_map.get(base_name)
                    
                    if base_img:
                        reconstructed_arr = np.array(base_img)
                        h_base, w_base = reconstructed_arr.shape[:2]
                        
                        for layer in info.get('layers', []):
                            asset_id = layer['asset_id']
                            meta = mgr.asset_meta.get(asset_id)
                            if not meta: 
                                continue
                            
                            atlas_idx = meta['atlas_index']
                            if atlas_idx < len(atlases):
                                atlas_img = atlases[atlas_idx]
                                ax, ay = meta['atlas_x'], meta['atlas_y']
                                is_rotated = meta.get('rotated', False)
                                
                                # 在图集中的裁切尺寸
                                crop_w = meta['h'] if is_rotated else meta['w']
                                crop_h = meta['w'] if is_rotated else meta['h']
                                
                                fragment = atlas_img.crop((ax, ay, ax+crop_w, ay+crop_h))
                                
                                # 如果素材被旋转存储，取出来后要转回来
                                if is_rotated:
                                    fragment = fragment.transpose(Image.ROTATE_270)
                                
                                frag_arr = np.array(fragment)
                                
                                lx, ly = layer['x'], layer['y']
                                fh, fw = frag_arr.shape[:2]
                                
                                if ly + fh > h_base or lx + fw > w_base:
                                    continue
                                
                                roi = reconstructed_arr[ly:ly+fh, lx:lx+fw]
                                update_mask = np.any(frag_arr != 0, axis=2)
                                roi[update_mask] = frag_arr[update_mask]
                                reconstructed_arr[ly:ly+fh, lx:lx+fw] = roi
                        
                        reconstructed_img = Image.fromarray(reconstructed_arr)

                # 与原始图片对比
                target_img = Image.open(target_path).convert("RGBA")
                
                stats = {
                    'filename': fname,
                    'group': g_name,
                    'passed': False,
                    'diff_count': 0,
                    'max_rgba': [0,0,0,0],
                    'mae': 0.0,
                    'msg': "",
                    'target_img': target_img,
                    'reconstructed_img': reconstructed_img,
                    'sample_diffs': [] 
                }
                
                if reconstructed_img is None:
                    stats['msg'] = "还原失败 (缺少 Base 或 数据)"
                elif reconstructed_img.size != target_img.size:
                    stats['msg'] = f"尺寸不符 ({reconstructed_img.size} vs {target_img.size})"
                else:
                    arr_rec = np.array(reconstructed_img, dtype=np.int16)
                    arr_tgt = np.array(target_img, dtype=np.int16)
                    
                    arr_rec[arr_rec[:, :, 3] == 0] = 0
                    arr_tgt[arr_tgt[:, :, 3] == 0] = 0
                    
                    diff = np.abs(arr_rec - arr_tgt)
                    total_pixels = diff.shape[0] * diff.shape[1]
                    pixel_diff_mask = np.any(diff > 0, axis=2)
                    diff_count = np.sum(pixel_diff_mask)
                    diff_percent = (diff_count / total_pixels) * 100
                    
                    stats['diff_count'] = int(diff_count)
                    stats['diff_percent'] = diff_percent
                    stats['total_pixels'] = total_pixels
                    
                    if diff_count == 0:
                        stats['passed'] = True
                        stats['msg'] = "完全一致"
                    else:
                        stats['max_rgba'] = np.max(diff, axis=(0, 1)).tolist()
                        stats['mae'] = np.mean(diff)
                        stats['msg'] = "存在差异"
                        
                        diff_coords = np.argwhere(pixel_diff_mask)
                        for y, x in diff_coords[:10]:
                            orig_px = arr_tgt[y, x].tolist()
                            recon_px = arr_rec[y, x].tolist()
                            delta = diff[y, x].tolist()
                            stats['sample_diffs'].append({
                                'x': int(x), 
                                'y': int(y),
                                'orig': orig_px,
                                'recon': recon_px,
                                'delta': delta
                            })
                
                results.append(stats)
            
            queue_ref.put(("verify_done", g_name, results))
            
        except Exception as e:
            print(f"Verification Error: {e}")
            import traceback
            traceback.print_exc()
            queue_ref.put(("verify_error", g_name, str(e)))
