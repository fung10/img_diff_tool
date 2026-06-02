use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cmp::{max, min};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use pyo3::exceptions::PyInterruptedError;

#[pyclass]
#[derive(Clone)]
pub struct AbortFlag {
    pub inner: Arc<AtomicBool>,
}

#[pymethods]
impl AbortFlag {
    #[new]
    pub fn new() -> Self {
        AbortFlag { inner: Arc::new(AtomicBool::new(false)) }
    }
    pub fn set(&self) {
        self.inner.store(true, Ordering::Relaxed);
    }
    pub fn clear(&self) {
        self.inner.store(false, Ordering::Relaxed);
    }
    pub fn is_set(&self) -> bool {
        self.inner.load(Ordering::Relaxed)
    }
}

#[derive(Clone, Copy)]
struct SendPtr<T>(*const T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    #[inline(always)]
    pub fn get(self) -> *const T {
        self.0
    }
}

const BFS_BLOCK: usize = 4;
const ERODE_ITERATIONS: usize = 2;
const EXPAND_MAIN: i32 = (ERODE_ITERATIONS + BFS_BLOCK + 6) as i32;

#[derive(Clone, Debug)]
pub struct Rect {
    pub x: i32, 
    pub y: i32, 
    pub w: i32, 
    pub h: i32,
    pub heat_sum: u64,
    pub pixel_count: u32,
}

impl Rect {
    #[allow(dead_code)]
    pub fn area(&self) -> i32 { 
        self.w * self.h 
    }
    
    pub fn avg_heat(&self) -> f32 {
        if self.pixel_count == 0 { 
            0.0 
        } else { 
            self.heat_sum as f32 / self.pixel_count as f32 
        }
    }
}

/// 处理差异并找到碎片
#[pyfunction]
#[pyo3(signature = (base_arr, target_arr, heatmap_arr, max_fragments, small_threshold, edge_margin, abort_flag=None))]
pub fn process_diff_and_find_fragments<'py>(
    py: Python<'py>,
    base_arr: PyReadonlyArray3<'py, u8>,
    target_arr: PyReadonlyArray3<'py, u8>,
    heatmap_arr: PyReadonlyArray2<'py, u32>,
    max_fragments: usize,
    small_threshold: i32,
    edge_margin: usize,
    abort_flag: Option<AbortFlag>,
) -> PyResult<(Bound<'py, PyArray3<u8>>, Vec<(i32, i32, i32, i32)>)> {
    
    let base_slice = base_arr.as_slice().expect("base_arr is not C-contiguous");
    let target_slice = target_arr.as_slice().expect("target_arr is not C-contiguous");
    let heatmap_slice = heatmap_arr.as_slice().expect("heatmap_arr is not C-contiguous");

    let base_ptr = SendPtr(base_slice.as_ptr());
    let target_ptr = SendPtr(target_slice.as_ptr());
    let heatmap_ptr = SendPtr(heatmap_slice.as_ptr());
    
    let base_shape = base_arr.as_array().shape().to_vec();
    let target_shape = target_arr.as_array().shape().to_vec();

    let flag_arc = abort_flag.map(|f| f.inner.clone());

    let (diff_vec, fragments, shape_h, shape_w, shape_c, is_aborted) = py.allow_threads(move || {
        if base_shape != target_shape {
            return (vec![], vec![], 0, 0, 0, false);
        }

        let h = target_shape[0];
        let w = target_shape[1];
        let c = target_shape[2];
        
        // 使用 .get() 強迫閉包捕獲整個安全的 SendPtr 結構
        let base = unsafe { numpy::ndarray::ArrayView3::from_shape_ptr([h, w, c], base_ptr.get()) };
        let target = unsafe { numpy::ndarray::ArrayView3::from_shape_ptr([h, w, c], target_ptr.get()) };
        let heatmap = unsafe { numpy::ndarray::ArrayView2::from_shape_ptr([h, w], heatmap_ptr.get()) };
        let mut diff_vec = vec![0u8; w * h * c];
        
        diff_vec.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let pixel_idx = x * c;
                let mut is_same = true;
                for k in 0..c {
                    if base[[y, x, k]] != target[[y, x, k]] {
                        is_same = false;
                        break;
                    }
                }
                if !is_same {
                    for k in 0..c { 
                        row[pixel_idx + k] = target[[y, x, k]]; 
                    }
                } else {
                    for k in 0..c { 
                        row[pixel_idx + k] = 0; 
                    }
                }
            }
        });

        let alpha_idx = if c == 4 { 3 } else { 0 }; 
        let mut mask = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * c + alpha_idx;
                if diff_vec[idx] > 0 { 
                    mask[y * w + x] = true; 
                }
            }
        }

        let res = split_into_fragments_logic(
            w, h, &mask, &heatmap, max_fragments, small_threshold, edge_margin, flag_arc.as_ref()
        );

        match res {
            Ok(frags) => (diff_vec, frags, h, w, c, false),
            Err(_) => (vec![], vec![], 0, 0, 0, true),
        }
    });

    if is_aborted {
        return Err(PyInterruptedError::new_err("Aborted by User inside Rust"));
    }

    if shape_h == 0 {
         let empty_arr = PyArray3::zeros(py, [1, 1, 4], false);
         return Ok((empty_arr, vec![]));
    }

    let flat_array = PyArray1::from_vec(py, diff_vec);
    let reshaped = flat_array.reshape([shape_h, shape_w, shape_c])?;
    let py_diff_array = reshaped.downcast::<PyArray3<u8>>()?.to_owned();

    Ok((py_diff_array, fragments))
}

/// 计算两张图片的差异比例
#[pyfunction]
pub fn calculate_diff_ratio(
    py: Python,
    base_arr: PyReadonlyArray3<u8>,
    target_arr: PyReadonlyArray3<u8>
) -> f32 {
    let base_slice = base_arr.as_slice().expect("base_arr is not C-contiguous");
    let target_slice = target_arr.as_slice().expect("target_arr is not C-contiguous");

    let base_ptr = SendPtr(base_slice.as_ptr());
    let target_ptr = SendPtr(target_slice.as_ptr());
    let base_shape = base_arr.as_array().shape().to_vec();
    let target_shape = target_arr.as_array().shape().to_vec();

    py.allow_threads(move || {
        if base_shape != target_shape { 
            return 1.0; 
        }
        let h = base_shape[0];
        let w = base_shape[1];
        let c = base_shape[2];
        
        let base = unsafe { numpy::ndarray::ArrayView3::from_shape_ptr([h, w, c], base_ptr.get()) };
        let target = unsafe { numpy::ndarray::ArrayView3::from_shape_ptr([h, w, c], target_ptr.get()) };
        let total_pixels = (w * h) as f32;
        let diff_pixels: usize = (0..h * w * c)
            .into_par_iter()
            .step_by(c)
            .map(|idx| {
                for k in 0..c {
                    let y = idx / (w * c);
                    let rem = idx % (w * c);
                    let x = rem / c;
                    if base[[y, x, k]] != target[[y, x, k]] { 
                        return 1; 
                    }
                }
                0
            })
            .sum();
        diff_pixels as f32 / total_pixels
    })
}

fn split_sparse_rects(
    rects: Vec<Rect>, 
    mask: &[bool], 
    heatmap: &numpy::ndarray::ArrayView2<u32>, 
    w: usize, 
    density_threshold: f32, 
    min_split_size: i32
) -> Vec<Rect> {
    let mut result = Vec::new();
    for r in rects {
        recursive_split(r, mask, heatmap, w, density_threshold, min_split_size, &mut result);
    }
    result
}

fn recursive_split(
    r: Rect, 
    mask: &[bool], 
    heatmap: &numpy::ndarray::ArrayView2<u32>, 
    w: usize, 
    threshold: f32, 
    min_size: i32, 
    out: &mut Vec<Rect>
) {
    let mut pixel_count = 0;
    for y in r.y..(r.y + r.h) {
        for x in r.x..(r.x + r.w) {
            if mask[(y as usize) * w + (x as usize)] { 
                pixel_count += 1; 
            }
        }
    }
    let area = r.w * r.h;
    let density = pixel_count as f32 / area as f32;

    if density >= threshold || r.w < min_size || r.h < min_size {
        out.push(r);
        return;
    }

    let (r1_opt, r2_opt) = if r.w > r.h {
        let mid = r.x + r.w / 2;
        (
            get_bounding_box(r.x, r.y, mid - r.x, r.h, mask, heatmap, w),
            get_bounding_box(mid, r.y, r.x + r.w - mid, r.h, mask, heatmap, w)
        )
    } else {
        let mid = r.y + r.h / 2;
        (
            get_bounding_box(r.x, r.y, r.w, mid - r.y, mask, heatmap, w),
            get_bounding_box(r.x, mid, r.w, r.y + r.h - mid, mask, heatmap, w)
        )
    };

    if let Some(sub_r1) = r1_opt { 
        recursive_split(sub_r1, mask, heatmap, w, threshold, min_size, out); 
    }
    if let Some(sub_r2) = r2_opt { 
        recursive_split(sub_r2, mask, heatmap, w, threshold, min_size, out); 
    }
}

fn get_bounding_box(
    x: i32, 
    y: i32, 
    w_scan: i32, 
    h_scan: i32, 
    mask: &[bool], 
    heatmap: &numpy::ndarray::ArrayView2<u32>, 
    img_w: usize
) -> Option<Rect> {
    let mut min_x = i32::MAX; 
    let mut max_x = i32::MIN;
    let mut min_y = i32::MAX; 
    let mut max_y = i32::MIN;
    let mut found = false;
    let mut heat_sum = 0u64;
    let mut pixel_count = 0u32;

    for cy in y..(y + h_scan) {
        for cx in x..(x + w_scan) {
            if mask[(cy as usize) * img_w + (cx as usize)] {
                found = true;
                heat_sum += heatmap[[cy as usize, cx as usize]] as u64;
                pixel_count += 1;
                
                if cx < min_x { 
                    min_x = cx; 
                }
                if cx > max_x { 
                    max_x = cx; 
                }
                if cy < min_y { 
                    min_y = cy; 
                }
                if cy > max_y { 
                    max_y = cy; 
                }
            }
        }
    }
    if found {
        Some(Rect { 
            x: min_x, 
            y: min_y, 
            w: max_x - min_x + 1, 
            h: max_y - min_y + 1,
            heat_sum, 
            pixel_count 
        })
    } else { 
        None 
    }
}

pub fn split_into_fragments_logic(
    w: usize, 
    h: usize, 
    input_mask: &[bool], 
    heatmap: &numpy::ndarray::ArrayView2<u32>,
    max_fragments: usize, 
    small_threshold: i32, 
    edge_margin: usize,
    abort_flag: Option<&Arc<AtomicBool>>,
) -> Result<Vec<(i32, i32, i32, i32)>, &'static str> {
    let mut processing_mask = input_mask.to_vec();
    if !processing_mask.iter().any(|&x| x) { 
        return Ok(vec![]); 
    }
    let mut edge_rects = Vec::new();

    let ranges = [
        (0, edge_margin, 0, w),           
        (h.saturating_sub(edge_margin), h, 0, w), 
        (0, h, 0, edge_margin),           
        (0, h, w.saturating_sub(edge_margin), w), 
    ];

    for &(y_start, y_end, x_start, x_end) in &ranges {
        if y_start >= y_end || x_start >= x_end { 
            continue; 
        }
        let mut min_x = i32::MAX; 
        let mut max_x = i32::MIN;
        let mut min_y = i32::MAX; 
        let mut max_y = i32::MIN;
        let mut found = false;
        for y in y_start..y_end {
            for x in x_start..x_end {
                let idx = y * w + x;
                if processing_mask[idx] {
                    found = true;
                    if (x as i32) < min_x { 
                        min_x = x as i32; 
                    }
                    if (x as i32) > max_x { 
                        max_x = x as i32; 
                    }
                    if (y as i32) < min_y { 
                        min_y = y as i32; 
                    }
                    if (y as i32) > max_y { 
                        max_y = y as i32; 
                    }
                }
            }
        }
        if found {
            edge_rects.push(Rect { 
                x: min_x, 
                y: min_y, 
                w: max_x - min_x + 1, 
                h: max_y - min_y + 1, 
                heat_sum: 0, 
                pixel_count: 0 
            });
            for y in y_start..y_end {
                for x in x_start..x_end { 
                    processing_mask[y * w + x] = false; 
                }
            }
        }
    }

    let mut core_mask = processing_mask.clone();
    for _ in 0..ERODE_ITERATIONS {
        let prev = core_mask.clone();
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let idx = y * w + x;
                if prev[idx] {
                    if !prev[idx - w] || !prev[idx + w] || !prev[idx - 1] || !prev[idx + 1] {
                        core_mask[idx] = false;
                    }
                }
            }
        }
    }

    let rects_pass1 = find_rects_grid(w, h, &core_mask, &processing_mask, heatmap, BFS_BLOCK, EXPAND_MAIN);
    let mut covered_mask = vec![false; w * h];
    for r in &rects_pass1 {
        let r_y_end = min(h as i32, r.y + r.h);
        let r_x_end = min(w as i32, r.x + r.w);
        for y in max(0, r.y)..r_y_end {
            for x in max(0, r.x)..r_x_end { 
                covered_mask[(y as usize) * w + (x as usize)] = true; 
            }
        }
    }

    let mut leftover_mask = vec![false; w * h];
    let mut has_leftover = false;
    for i in 0..w * h {
        if processing_mask[i] && !covered_mask[i] {
            leftover_mask[i] = true;
            has_leftover = true;
        }
    }

    let mut raw_rects = rects_pass1; 
    if has_leftover {
        let rects_pass2 = find_rects_grid(w, h, &leftover_mask, &leftover_mask, heatmap, 2, 2);
        raw_rects.extend(rects_pass2);
    }
    
    let body_rects = split_sparse_rects(raw_rects, input_mask, heatmap, w, 0.3, 32);
    
    if body_rects.is_empty() && !edge_rects.is_empty() {
        return Ok(edge_rects.into_iter().map(|r| (r.x, r.y, r.w, r.h)).collect());
    }

    if body_rects.is_empty() && edge_rects.is_empty() {
        let mut min_x = i32::MAX; 
        let mut max_x = i32::MIN;
        let mut min_y = i32::MAX; 
        let mut max_y = i32::MIN;
        let mut found = false;
        for y in 0..h {
            for x in 0..w {
                if input_mask[y * w + x] {
                    found = true;
                    if (x as i32) < min_x { 
                        min_x = x as i32; 
                    }
                    if (x as i32) > max_x { 
                        max_x = x as i32; 
                    }
                    if (y as i32) < min_y { 
                        min_y = y as i32; 
                    }
                    if (y as i32) > max_y { 
                        max_y = y as i32; 
                    }
                }
            }
        }
        if found {
            return Ok(vec![(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)]);
        } else {
            return Ok(vec![]);
        }
    }

    let mut final_tuples = merge_fragments_heatmap(body_rects, max_fragments, small_threshold, abort_flag)?;
    
    for r in edge_rects { 
        final_tuples.push((r.x, r.y, r.w, r.h)); 
    }
    Ok(final_tuples)
}

fn find_rects_grid(
    w: usize, 
    h: usize, 
    search_mask: &[bool], 
    content_mask: &[bool], 
    heatmap: &numpy::ndarray::ArrayView2<u32>, 
    block_size: usize, 
    expand: i32,
) -> Vec<Rect> {
    let grid_w = (w + block_size - 1) / block_size;
    let grid_h = (h + block_size - 1) / block_size;
    let mut grid = vec![false; grid_w * grid_h];
    let mut visited = vec![false; grid_w * grid_h];

    for y in 0..h {
        for x in 0..w {
            if search_mask[y * w + x] {
                grid[(y / block_size) * grid_w + (x / block_size)] = true;
            }
        }
    }

    let mut found_rects = Vec::new();
    let dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)];

    for r in 0..grid_h as i32 {
        for c in 0..grid_w as i32 {
            let idx = (r as usize) * grid_w + (c as usize);
            if grid[idx] && !visited[idx] {
                let mut min_r = r; 
                let mut max_r = r;
                let mut min_c = c; 
                let mut max_c = c;
                let mut q = Vec::new();
                q.push((r, c));
                visited[idx] = true;
                let mut head = 0;
                
                while head < q.len() {
                    let (curr_r, curr_c) = q[head];
                    head += 1;
                    if curr_r < min_r { 
                        min_r = curr_r; 
                    }
                    if curr_r > max_r { 
                        max_r = curr_r; 
                    }
                    if curr_c < min_c { 
                        min_c = curr_c; 
                    }
                    if curr_c > max_c { 
                        max_c = curr_c; 
                    }

                    for (dr, dc) in &dirs {
                        let nr = curr_r + dr;
                        let nc = curr_c + dc;
                        if nr >= 0 && nr < grid_h as i32 && nc >= 0 && nc < grid_w as i32 {
                            let n_idx = (nr as usize) * grid_w + (nc as usize);
                            if grid[n_idx] && !visited[n_idx] {
                                visited[n_idx] = true;
                                q.push((nr, nc));
                            }
                        }
                    }
                }

                let y1 = max(0, min_r * block_size as i32 - expand);
                let y2 = min(h as i32, (max_r + 1) * block_size as i32 + expand);
                let x1 = max(0, min_c * block_size as i32 - expand);
                let x2 = min(w as i32, (max_c + 1) * block_size as i32 + expand);

                if let Some(r) = get_bounding_box(x1, y1, x2 - x1, y2 - y1, content_mask, heatmap, w) {
                    found_rects.push(r);
                }
            }
        }
    }
    found_rects
}

pub fn merge_fragments_heatmap(
    mut rects: Vec<Rect>, 
    target_count: usize, 
    _small_threshold: i32,
    abort_flag: Option<&Arc<AtomicBool>>,
) -> Result<Vec<(i32, i32, i32, i32)>, &'static str> {
    if rects.is_empty() { return Ok(vec![]); }

    let base_fragment_cost = 3000.0; 
    let base_dist_weight = 12.0;

    loop {
        if let Some(flag) = abort_flag {
            if flag.load(Ordering::Relaxed) {
                return Err("Aborted by User");
            }
        }

        let current_count = rects.len();
        if current_count <= 1 { 
            break; 
        }

        let mut best_pair = None;
        let mut min_merge_cost = f32::MAX;
        
        let excess = if current_count > target_count {
            (current_count - target_count) as f32
        } else {
            0.0
        };

        let overhead_limit = if excess > 0.0 {
            base_fragment_cost + (excess.powf(3.0) * 1000.0)
        } else {
            base_fragment_cost
        };

        let panic_level = if excess > 5.0 { 2 } else if excess > 2.0 { 1 } else { 0 };
        let dist_weight = if panic_level == 2 { base_dist_weight * 0.3 } else { base_dist_weight };

        for i in 0..current_count {
            for j in (i + 1)..current_count {
                let r1 = &rects[i];
                let r2 = &rects[j];

                let heat1 = r1.avg_heat();
                let heat2 = r2.avg_heat();
                let heat_diff = (heat1 - heat2).abs();
                
                let mut heat_penalty = if heat_diff < 5.0 {
                    1.0 
                } else if heat_diff < 20.0 {
                    1.5 + (heat_diff / 10.0)
                } else {
                    2.0 + (heat_diff * heat_diff / 40.0)
                };

                if panic_level >= 2 {
                    heat_penalty = heat_penalty.min(1.1); 
                } else if panic_level == 1 {
                    heat_penalty = heat_penalty.min(1.5);
                }

                let new_x = min(r1.x, r2.x);
                let new_y = min(r1.y, r2.y);
                let new_w = max(r1.x + r1.w, r2.x + r2.w) - new_x;
                let new_h = max(r1.y + r1.h, r2.y + r2.h) - new_y;
                let area1 = (r1.w * r1.h) as f32;
                let area2 = (r2.w * r2.h) as f32;
                let new_area = (new_w * new_h) as f32;
                let waste = new_area - (area1 + area2);

                let dx = max(0, max(r1.x - (r2.x + r2.w), r2.x - (r1.x + r1.w)));
                let dy = max(0, max(r1.y - (r2.y + r2.h), r2.y - (r1.y + r1.h)));
                let distance = ((dx * dx + dy * dy) as f32).sqrt();

                let mut cost = waste + (distance * dist_weight);
                cost *= heat_penalty;

                if area1 < 1000.0 && area2 < 1000.0 && heat_penalty < 1.5 {
                    cost *= 0.6;
                }

                let ratio = if new_w > new_h { 
                    new_w as f32 / new_h as f32 
                } else { 
                    new_h as f32 / new_w as f32 
                };
                
                if ratio > 4.0 { 
                    cost *= 0.7; 
                }

                if panic_level == 0 && ratio < 1.5 && waste > 3000.0 { 
                    cost *= 1.5; 
                }

                if cost < min_merge_cost {
                    min_merge_cost = cost;
                    best_pair = Some((i, j));
                }
            }
        }

        match best_pair {
            Some((i, j)) => {
                if min_merge_cost < overhead_limit {
                    let r1 = &rects[i];
                    let r2 = &rects[j];
                    let new_x = min(r1.x, r2.x);
                    let new_y = min(r1.y, r2.y);
                    let new_w = max(r1.x + r1.w, r2.x + r2.w) - new_x;
                    let new_h = max(r1.y + r1.h, r2.y + r2.h) - new_y;
                    
                    let new_heat_sum = r1.heat_sum + r2.heat_sum;
                    let new_pixel_count = r1.pixel_count + r2.pixel_count;

                    let new_rect = Rect { 
                        x: new_x, 
                        y: new_y, 
                        w: new_w, 
                        h: new_h,
                        heat_sum: new_heat_sum, 
                        pixel_count: new_pixel_count
                    };

                    rects.remove(j);
                    rects.remove(i);
                    rects.push(new_rect);
                } else {
                    break;
                }
            },
            None => break,
        }
    }

    Ok(rects.into_iter().map(|r| (r.x, r.y, r.w, r.h)).collect())
}
