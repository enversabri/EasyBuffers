use numpy::{PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::time::Duration;

use crate::buffers::seqlock_buffer::SeqlockBuffer;
use crate::dtype::DType;

#[pyclass(name = "SeqlockBuffer")]
pub struct PySeqlockBuffer {
    inner: SeqlockBuffer,
}

#[pymethods]
impl PySeqlockBuffer {
    #[new]
    #[pyo3(signature = (name, shape=None, dtype_num=None, create=false))]
    fn new(
        name: String,
        shape: Option<(u32, u32, u16)>,
        dtype_num: Option<i32>,
        create: bool,
    ) -> PyResult<Self> {
        let dtype = match dtype_num {
            Some(num) => Some(DType::from_numpy_num(num).map_err(PyValueError::new_err)?),
            None => None,
        };

        let inner = SeqlockBuffer::new(name, shape, dtype, create)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (array))]
    fn write(&mut self, py: Python<'_>, array: &Bound<'_, PyUntypedArray>) -> PyResult<()> {
        if !array.is_c_contiguous() {
            return Err(PyValueError::new_err("Veri C-contiguous olmak zorundadır!"));
        }

        let nbytes = array.len() * array.dtype().itemsize();
        let array_ptr = array.as_array_ptr();
        let src_ptr = unsafe { (*array_ptr).fields.data as *const u8 };
        let slice = unsafe { std::slice::from_raw_parts(src_ptr, nbytes) };

        py.detach(|| self.inner.write(slice))?;
        Ok(())
    }

    #[pyo3(signature = (out_array))]
    fn try_read(&self, out_array: &Bound<'_, PyUntypedArray>) -> PyResult<bool> {
        if !out_array.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "Çıktı C-contiguous olmak zorundadır!",
            ));
        }
        let array_ptr = out_array.as_array_ptr();
        if unsafe { (*array_ptr).fields.flags & numpy::npyffi::NPY_ARRAY_WRITEABLE } == 0 {
            return Err(PyValueError::new_err(
                "Çıktı dizisi yazılabilir (writeable) olmak zorundadır!",
            ));
        }

        let nbytes = out_array.len() * out_array.dtype().itemsize();
        let dest_ptr = unsafe { (*array_ptr).fields.data as *mut u8 };
        let out_slice = unsafe { std::slice::from_raw_parts_mut(dest_ptr, nbytes) };

        let ok = self.inner.try_read(out_slice)?;
        Ok(ok)
    }

    #[pyo3(signature = (out_array, timeout_ms=1000.0))]
    fn read(
        &self,
        py: Python<'_>,
        out_array: &Bound<'_, PyUntypedArray>,
        timeout_ms: f64,
    ) -> PyResult<bool> {
        if !out_array.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "Çıktı C-contiguous olmak zorundadır!",
            ));
        }
        if !timeout_ms.is_finite() || timeout_ms < 0.0 {
            return Err(PyValueError::new_err(
                "timeout_ms sonlu ve negatif olmayan bir değer olmalıdır!",
            ));
        }

        let array_ptr = out_array.as_array_ptr();
        if unsafe { (*array_ptr).fields.flags & numpy::npyffi::NPY_ARRAY_WRITEABLE } == 0 {
            return Err(PyValueError::new_err(
                "Çıktı dizisi yazılabilir (writeable) olmak zorundadır!",
            ));
        }

        let nbytes = out_array.len() * out_array.dtype().itemsize();
        let dest_ptr = unsafe { (*array_ptr).fields.data as *mut u8 };
        let out_slice = unsafe { std::slice::from_raw_parts_mut(dest_ptr, nbytes) };
        let timeout = Duration::from_secs_f64(timeout_ms / 1000.0);

        let ok = py.detach(|| self.inner.read(out_slice, timeout))?;
        Ok(ok)
    }

    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    #[getter]
    fn shape(&self) -> PyResult<(u32, u32, u16)> {
        Ok(self.inner.shape()?)
    }

    #[getter]
    fn width(&self) -> PyResult<u32> {
        Ok(self.inner.width()?)
    }

    #[getter]
    fn height(&self) -> PyResult<u32> {
        Ok(self.inner.height()?)
    }

    #[getter]
    fn channels(&self) -> PyResult<u16> {
        Ok(self.inner.channels()?)
    }

    #[getter]
    fn bytes(&self) -> PyResult<usize> {
        Ok(self.inner.bytes()?)
    }

    fn timestamp(&self) -> PyResult<f64> {
        Ok(self.inner.timestamp()?)
    }

    fn sequence(&self) -> PyResult<u64> {
        Ok(self.inner.sequence()?)
    }

    fn is_alive(&self, max_delay_secs: f64) -> PyResult<bool> {
        Ok(self.inner.is_alive(max_delay_secs)?)
    }

    fn close(&mut self) {
        self.inner.close();
    }

    fn unlink(&self) -> PyResult<()> {
        Ok(self.inner.unlink()?)
    }
}
