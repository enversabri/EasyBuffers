use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::time::Duration;

use crate::buffers::spmc_buffer::{SpmcBuffer, SpmcViewGuard};
use crate::dtype::DType;

#[pyclass(name = "SpmcViewGuard", unsendable)]
pub struct PySpmcViewGuard {
    inner: SpmcViewGuard,
    active_exports: usize,
    exit_requested: bool,
}

#[pymethods]
impl PySpmcViewGuard {
    #[getter]
    fn data_bytes(&self) -> usize {
        self.inner.data_bytes
    }

    #[getter]
    fn generation(&self) -> u64 {
        self.inner.generation
    }

    #[getter]
    fn timestamp(&self) -> f64 {
        self.inner.timestamp
    }

    #[getter]
    fn frame_id(&self) -> u64 {
        self.inner.frame_id
    }

    unsafe fn __getbuffer__(
        slf: &Bound<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyRuntimeError::new_err("View is null"));
        }

        let mut guard = slf.borrow_mut();
        if guard.inner.is_released() {
            return Err(PyRuntimeError::new_err("SpmcViewGuard serbest bırakılmış!"));
        }
        if guard.exit_requested && guard.active_exports == 0 {
            return Err(PyRuntimeError::new_err(
                "SpmcViewGuard context dışına çıkmış!",
            ));
        }

        let rc = unsafe {
            pyo3::ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr() as *mut pyo3::ffi::PyObject,
                guard.inner.as_ptr() as *mut std::os::raw::c_void,
                guard.inner.data_bytes as isize,
                1,
                flags,
            )
        };
        if rc != 0 {
            return Err(PyErr::fetch(slf.py()));
        }
        guard.active_exports += 1;
        Ok(())
    }

    unsafe fn __releasebuffer__(slf: &Bound<'_, Self>, _view: *mut pyo3::ffi::Py_buffer) {
        let mut guard = slf.borrow_mut();
        if guard.active_exports > 0 {
            guard.active_exports -= 1;
        }
        if guard.exit_requested && guard.active_exports == 0 {
            guard.inner.release();
        }
    }

    fn __enter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    #[pyo3(signature = (_exc_type=None, _exc_val=None, _tb=None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        self.exit_requested = true;
        // Delay releasing the slot if any NumPy/memoryview buffer export is still alive.
        if self.active_exports == 0 {
            self.inner.release();
        }
        false
    }
}

#[pyclass(name = "SpmcBuffer")]
pub struct PySpmcBuffer {
    inner: SpmcBuffer,
}

#[pymethods]
impl PySpmcBuffer {
    #[new]
    #[pyo3(signature = (name, shape=None, dtype_num=None, slot_count=5, create=false))]
    fn new(
        name: String,
        shape: Option<(u32, u32, u16)>,
        dtype_num: Option<i32>,
        slot_count: usize,
        create: bool,
    ) -> PyResult<Self> {
        let dtype = match dtype_num {
            Some(num) => Some(DType::from_numpy_num(num).map_err(PyValueError::new_err)?),
            None => None,
        };

        let inner = SpmcBuffer::new(name, shape, dtype, slot_count, create)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (array))]
    fn write(&mut self, py: Python<'_>, array: &Bound<'_, PyUntypedArray>) -> PyResult<bool> {
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "NumPy dizisi C-contiguous olmak zorundadır!",
            ));
        }

        let nbytes = array.len() * array.dtype().itemsize();
        let array_ptr = array.as_array_ptr();
        let src_ptr = unsafe { (*array_ptr).fields.data as *const u8 };
        let slice = unsafe { std::slice::from_raw_parts(src_ptr, nbytes) };

        let ok = py.detach(|| self.inner.write(slice))?;
        Ok(ok)
    }

    #[pyo3(signature = (timeout_ms=0.0))]
    fn try_get_view(&self, py: Python<'_>, timeout_ms: f64) -> PyResult<Option<PySpmcViewGuard>> {
        if !timeout_ms.is_finite() || timeout_ms < 0.0 {
            return Err(PyValueError::new_err(
                "timeout_ms sonlu ve negatif olmayan bir değer olmalıdır!",
            ));
        }
        let timeout = Duration::from_secs_f64(timeout_ms / 1000.0);
        let inner = py.detach(|| self.inner.try_get_view(timeout))?;
        Ok(inner.map(|guard| PySpmcViewGuard {
            inner: guard,
            active_exports: 0,
            exit_requested: false,
        }))
    }

    fn get_view(&self, py: Python<'_>) -> PyResult<PySpmcViewGuard> {
        let inner = py.detach(|| self.inner.get_view())?;
        Ok(PySpmcViewGuard {
            inner,
            active_exports: 0,
            exit_requested: false,
        })
    }

    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    #[getter]
    fn bytes(&self) -> usize {
        self.inner.data_bytes()
    }

    fn close(&mut self) {
        self.inner.close();
    }

    fn unlink(&self) -> PyResult<()> {
        Ok(self.inner.unlink()?)
    }
}
