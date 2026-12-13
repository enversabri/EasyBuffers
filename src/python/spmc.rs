use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::buffers::spmc_buffer::{SpmcBuffer, SpmcViewGuard};
use crate::dtype::DType;

#[pyclass(name = "SpmcViewGuard", unsendable)]
pub struct PySpmcViewGuard {
    inner: SpmcViewGuard,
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

        let guard = slf.borrow();
        if guard.inner.is_released() {
            return Err(PyRuntimeError::new_err("SpmcViewGuard serbest bırakılmış!"));
        }

        unsafe {
            pyo3::ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr() as *mut pyo3::ffi::PyObject,
                guard.inner.as_ptr() as *mut std::os::raw::c_void,
                guard.inner.data_bytes as isize,
                1,
                flags,
            );
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(_slf: &Bound<'_, Self>, _view: *mut pyo3::ffi::Py_buffer) {}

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
        self.inner.release();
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

    fn get_view(&self, py: Python<'_>) -> PySpmcViewGuard {
        let inner = py.detach(|| self.inner.get_view());
        PySpmcViewGuard { inner }
    }

    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    #[getter]
    fn bytes(&self) -> usize {
        self.inner.data_bytes()
    }

    fn unlink(&self) -> PyResult<()> {
        Ok(self.inner.unlink()?)
    }
}
