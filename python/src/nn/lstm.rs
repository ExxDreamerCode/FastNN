//! LSTM — single-layer unidirectional LSTM.

use pyo3::prelude::*;

use crate::param::Param;
use crate::tensor::Tensor;
use ::fastnn::nn::{LSTM as RustLSTM, Module};

/// Single-layer unidirectional LSTM over `[batch, sequence, input_size]`.
#[pyclass]
pub struct LSTM {
    pub(crate) inner: RustLSTM,
}

#[pymethods]
impl LSTM {
    #[new]
    pub fn new(input_size: usize, hidden_size: usize) -> Self {
        Self {
            inner: RustLSTM::new(input_size, hidden_size),
        }
    }

    /// Run over `[batch, sequence, input_size]`, returning `(output, h, c)`.
    /// `initial_h` and `initial_c` are optional `[batch, hidden_size]`.
    #[pyo3(signature = (x, initial_h=None, initial_c=None))]
    pub fn run(
        &self,
        x: &Tensor,
        initial_h: Option<&Tensor>,
        initial_c: Option<&Tensor>,
    ) -> PyResult<(Tensor, Tensor, Tensor)> {
        let zero_state = |state: &Tensor| {
            ::fastnn::tensor::Tensor::zeros(state.inner.shape()).to(state.inner.device())
        };
        let initial_h_zero;
        let initial_c_zero;
        let initial = match (initial_h, initial_c) {
            (Some(h), Some(c)) => Some((&h.inner, &c.inner)),
            (Some(h), None) => {
                initial_c_zero = zero_state(h);
                Some((&h.inner, &initial_c_zero))
            }
            (None, Some(c)) => {
                initial_h_zero = zero_state(c);
                Some((&initial_h_zero, &c.inner))
            }
            (None, None) => None,
        };
        let (out, h, c) = self.inner.run(&x.inner, initial);
        Ok((
            Tensor { inner: out },
            Tensor { inner: h },
            Tensor { inner: c },
        ))
    }

    /// Forward: returns only the output tensor.
    pub fn forward(&self, x: &Tensor) -> PyResult<Tensor> {
        Ok(Tensor {
            inner: self.inner.forward(&x.inner),
        })
    }

    /// Learnable parameters.
    pub fn parameters(&self, py: Python) -> PyResult<Vec<Py<Param>>> {
        self.inner
            .named_parameters()
            .into_iter()
            .map(|(_, p)| Py::new(py, Param { inner: p }))
            .collect()
    }

    /// Named learnable parameters, preserving the Rust layer's parameter names.
    pub fn named_parameters(&self, py: Python) -> PyResult<Vec<(String, Py<Param>)>> {
        self.inner
            .named_parameters()
            .into_iter()
            .map(|(name, p)| Ok((name, Py::new(py, Param { inner: p })?)))
            .collect()
    }

    /// Training mode.
    pub fn train(&self) {
        self.inner.train();
    }

    /// Inference mode.
    pub fn eval(&self) {
        self.inner.eval();
    }

    /// Move all parameters to `device` ("cpu" or "cuda:{i}").
    pub fn to(&self, device: &str) -> PyResult<()> {
        use crate::tensor::parse_device;
        let dev = parse_device(device)?;
        for (_, p) in self.inner.named_parameters() {
            p.set_value(p.value().to(dev));
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        "LSTM".to_string()
    }
}
