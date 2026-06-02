mod base;
mod fragment;
pub mod rectpack;

use pyo3::prelude::*;

// 重新导出公共函数，供 Python 模块使用
pub use base::compute_conservative_base;
pub use fragment::{process_diff_and_find_fragments, calculate_diff_ratio, AbortFlag};

/// PyO3 模块定义
#[pymodule]
fn diff_tool_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    // 导出 Base 生成函数
    m.add_function(wrap_pyfunction!(compute_conservative_base, m)?)?;
    
    // 导出碎片处理和计算函数
    m.add_function(wrap_pyfunction!(process_diff_and_find_fragments, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_diff_ratio, m)?)?;
    
    m.add_class::<AbortFlag>()?;

    // 建立並註冊 rectpack 作為子模組 (Submodule)
    let rectpack_mod = pyo3::types::PyModule::new(py, "rectpack")?;
    rectpack::init_rectpack_module(py, &rectpack_mod)?;
    m.add_submodule(&rectpack_mod)?;
    
    Ok(())
}
