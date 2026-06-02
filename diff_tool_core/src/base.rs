use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray3};
use pyo3::prelude::*;
use rayon::prelude::*;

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

#[pyfunction]
pub fn compute_conservative_base<'py>(
    py: Python<'py>,
    images: Vec<PyReadonlyArray3<'py, u8>>,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    if images.is_empty() {
        return Ok(PyArray3::zeros(py, [1, 1, 4], false));
    }

    let first_view = images[0].as_array();
    let shape = first_view.shape();
    let h = shape[0];
    let w = shape[1];
    let c = shape[2];
    
    // 檢查尺寸是否一致
    for img in &images {
        if img.as_array().shape() != shape {
            return Ok(PyArray3::zeros(py, [1, 1, 4], false));
        }
    }

    // 優化：避免複製記憶體！利用 unsafe 指標突破 Send 限制，因為在 allow_threads 期間 Python 物件絕對存活
    let ptrs: Vec<SendPtr<u8>> = images.iter()
        .map(|img| SendPtr(img.as_slice().expect("Array must be C-contiguous").as_ptr()))
        .collect();

    // 釋放 Python GIL，讓其他 Group 也能同時運作
    let base_vec = py.allow_threads(move || {
        let mut base_vec = vec![0u8; w * h * c];
        
        // 重新在背景執行緒中透過指標建構唯讀的 ArrayView
        let mut views = Vec::with_capacity(ptrs.len());
        for ptr in &ptrs {
            // 使用 .get() 強迫閉包捕獲整個 SendPtr，而非解構出裸指標
            let view = unsafe { numpy::ndarray::ArrayView3::from_shape_ptr([h, w, c], ptr.get()) };
            views.push(view);
        }

        base_vec.par_chunks_exact_mut(w * c).enumerate().for_each(|(y, row)| {
            for x in 0..w {
                let pixel_idx = x * c;
                
                // --- A. 检查透明度交集 ---
                let mut all_opaque = true;
                for v in &views {
                    if c == 4 && v[[y, x, 3]] < 250 {
                        all_opaque = false;
                        break;
                    }
                }

                if !all_opaque {
                    for k in 0..c { 
                        row[pixel_idx + k] = 0; 
                    }
                } else {
                    // --- B. 计算众数 (Mode) ---
                    let mut candidates: Vec<[u8; 3]> = Vec::with_capacity(views.len());
                    for v in &views {
                        candidates.push([v[[y, x, 0]], v[[y, x, 1]], v[[y, x, 2]]]);
                    }
                    
                    candidates.sort_unstable();

                    let mut best_color = candidates[0];
                    let mut max_count = 1;
                    let mut current_color = candidates[0];
                    let mut current_count = 1;

                    for i in 1..candidates.len() {
                        if candidates[i] == current_color {
                            current_count += 1;
                        } else {
                            if current_count > max_count {
                                max_count = current_count;
                                best_color = current_color;
                            }
                            current_color = candidates[i];
                            current_count = 1;
                        }
                    }
                    if current_count > max_count {
                        best_color = current_color;
                    }

                    row[pixel_idx] = best_color[0];
                    row[pixel_idx + 1] = best_color[1];
                    row[pixel_idx + 2] = best_color[2];
                    if c == 4 {
                        row[pixel_idx + 3] = 255;
                    }
                }
            }
        });

        // --- C. 安全扩张 (Dilation) ---
        if c == 4 {
            let original_base = base_vec.clone();
            for y in 1..h - 1 {
                for x in 1..w - 1 {
                    let idx = (y * w + x) * c + 3; // Alpha
                    if original_base[idx] == 255 {
                        let up = ((y - 1) * w + x) * c + 3;
                        let down = ((y + 1) * w + x) * c + 3;
                        let left = (y * w + (x - 1)) * c + 3;
                        let right = (y * w + (x + 1)) * c + 3;

                        if original_base[up] == 0 || original_base[down] == 0 || 
                           original_base[left] == 0 || original_base[right] == 0 {
                            let p_idx = (y * w + x) * c;
                            base_vec[p_idx] = 0;
                            base_vec[p_idx + 1] = 0;
                            base_vec[p_idx + 2] = 0;
                            base_vec[p_idx + 3] = 0;
                        }
                    }
                }
            }
        }
        base_vec
    });

    // 重新回到 Python 環境，轉換回 Numpy Array
    let flat_array = PyArray1::from_vec(py, base_vec);
    let reshaped = flat_array.reshape([h, w, c])?;
    let py_base_array = reshaped.downcast::<PyArray3<u8>>()?.to_owned();

    Ok(py_base_array)
}
