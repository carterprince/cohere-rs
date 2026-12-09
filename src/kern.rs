//! Launching our own PTX kernels on candle's CUDA stream, reading / writing candle tensors in place.

use anyhow::{bail, Result};
use candle_core::cuda::cudarc::driver::{CudaFunction, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use candle_core::cuda::{CudaDevice, CudaStorage, CudaStorageSlice};
use candle_core::{op::BackpropOp, Device, Shape, Storage, Tensor};
use std::collections::HashMap;
use std::sync::Arc;

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));
const NAMES: &[&str] = &[
    "conv0_silu",
    "dwconv2d_s2",
    "bias_silu_rows",
    "sub_flatten",
    "add_rms",
    "embed_rms",
    "swiglu",
    "glu_dwconv_bn_silu",
    "head_prep",
    "attention",
    "argmax_step",
    "seed",
];

pub enum A {
    P(u64),
    I(i32),
    F(f32),
}

pub struct Kern {
    pub blas: Arc<candle_core::cuda::cudarc::cublas::CudaBlas>,
    dev: CudaDevice,
    stream: Arc<CudaStream>,
    funcs: HashMap<&'static str, CudaFunction>,
}

impl Kern {
    pub fn new(dev: &Device) -> Result<Self> {
        let Device::Cuda(dev) = dev else { bail!("custom kernels need CUDA") };
        // One stream, so cross-stream event bookkeeping on every buffer access is pure overhead.
        unsafe { dev.disable_event_tracking() };
        let mut funcs = HashMap::new();
        for &n in NAMES {
            funcs.insert(n, dev.get_or_load_custom_func(n, "cohere", PTX)?.into_cuda_function());
        }
        Ok(Self { blas: dev.cublas_handle(), dev: dev.clone(), stream: dev.cuda_stream(), funcs })
    }

    /// Uninitialized f32 tensor.
    pub fn empty<S: Into<Shape>>(&self, shape: S) -> Result<Tensor> {
        let shape = shape.into();
        let s = unsafe { self.dev.alloc::<f32>(shape.elem_count())? };
        let st = Storage::Cuda(CudaStorage { slice: CudaStorageSlice::F32(s), device: self.dev.clone() });
        Ok(Tensor::from_storage(st, shape, BackpropOp::none(), false))
    }

    /// Device address of a contiguous f32 / u32 tensor's first element.
    pub fn ptr(&self, t: &Tensor) -> Result<u64> {
        let (st, l) = t.storage_and_layout();
        if !l.is_contiguous() {
            bail!("kernel input must be contiguous: {:?}", t.shape());
        }
        let Storage::Cuda(cs) = &*st else { bail!("not a CUDA tensor") };
        let (base, _g) = match &cs.slice {
            CudaStorageSlice::F32(s) => s.device_ptr(&self.stream),
            CudaStorageSlice::U32(s) => s.device_ptr(&self.stream),
            CudaStorageSlice::F16(s) => {
                let (p, g) = s.device_ptr(&self.stream);
                drop(g);
                return Ok(p + 2 * l.start_offset() as u64);
            }
            _ => bail!("unsupported dtype {:?}", t.dtype()),
        };
        Ok(base + 4 * l.start_offset() as u64)
    }

    pub fn launch(&self, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        let f = &self.funcs[name];
        let mut b = self.stream.launch_builder(f);
        for a in args {
            match a {
                A::P(p) => b.arg(p),
                A::I(i) => b.arg(i),
                A::F(x) => b.arg(x),
            };
        }
        let cfg = LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: smem };
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Uninitialized f16 tensor.
    pub fn empty16<S: Into<Shape>>(&self, shape: S) -> Result<Tensor> {
        let shape = shape.into();
        let s = unsafe { self.dev.alloc::<half::f16>(shape.elem_count())? };
        let st = Storage::Cuda(CudaStorage { slice: CudaStorageSlice::F16(s), device: self.dev.clone() });
        Ok(Tensor::from_storage(st, shape, BackpropOp::none(), false))
    }

    /// out[rows, n] (f32) = x[rows, k] (f16) . w[n, k]^T (f16), f32 accumulation on tensor cores.
    pub fn gemm16(&self, x: &Tensor, rows: usize, w: &Tensor) -> Result<Tensor> {
        use candle_core::cuda::cudarc::cublas::{result, sys};
        let (n, k) = w.dims2()?;
        let out = self.empty((1, rows, n))?;
        let (alpha, beta) = (1.0f32, 0.0f32);
        unsafe {
            result::gemm_ex(
                *self.blas.handle(),
                sys::cublasOperation_t::CUBLAS_OP_T,
                sys::cublasOperation_t::CUBLAS_OP_N,
                n as i32,
                rows as i32,
                k as i32,
                &alpha as *const f32 as *const _,
                self.ptr(w)? as *const _,
                sys::cudaDataType::CUDA_R_16F,
                k as i32,
                self.ptr(x)? as *const _,
                sys::cudaDataType::CUDA_R_16F,
                k as i32,
                &beta as *const f32 as *const _,
                self.ptr(&out)? as *mut _,
                sys::cudaDataType::CUDA_R_32F,
                n as i32,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )?;
        }
        Ok(out)
    }

    /// Uninitialized u32 tensor.
    pub fn empty_u32<S: Into<Shape>>(&self, shape: S) -> Result<Tensor> {
        let shape = shape.into();
        let s = unsafe { self.dev.alloc::<u32>(shape.elem_count())? };
        let st = Storage::Cuda(CudaStorage { slice: CudaStorageSlice::U32(s), device: self.dev.clone() });
        Ok(Tensor::from_storage(st, shape, BackpropOp::none(), false))
    }

    /// 1-D elementwise launch over n items.
    pub fn launch1(&self, name: &str, n: usize, args: &[A]) -> Result<()> {
        self.launch(name, ((n as u32).div_ceil(256), 1, 1), 256, 0, args)
    }
}

