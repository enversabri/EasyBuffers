mod seqlock;
mod spmc;

use pyo3::prelude::*;

#[pymodule]
fn easy_buffers(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<seqlock::PySeqlockBuffer>()?;
    m.add_class::<spmc::PySpmcBuffer>()?;
    m.add_class::<spmc::PySpmcViewGuard>()?;
    Ok(())
}
