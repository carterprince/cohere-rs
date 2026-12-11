//! Minimal Vulkan compute harness: one device, one queue, buffers addressed by raw GPU pointers
//! (buffer device address) passed through push constants, so shaders need no descriptor sets.

use anyhow::{anyhow, bail, Context, Result};
use ash::vk;
use std::collections::HashMap;
use std::ffi::CStr;

pub mod bench;
pub mod engine;

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));

pub struct Buf {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub addr: u64,
    pub ptr: *mut u8,
    pub size: usize,
}

impl Buf {
    pub fn slice<T: Copy>(&self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.size / std::mem::size_of::<T>()) }
    }
}

/// A sub-allocation: device address + host mapping of `size` bytes.
#[derive(Clone, Copy, Debug)]
pub struct Mem {
    pub addr: u64,
    pub ptr: *mut u8,
    pub size: usize,
}

impl Mem {
    pub fn slice<T: Copy>(&self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.size / std::mem::size_of::<T>()) }
    }
    /// Address `bytes` into the allocation.
    pub fn at(&self, bytes: usize) -> u64 {
        self.addr + bytes as u64
    }
    pub fn write<T: Copy>(&self, data: &[T]) {
        let n = std::mem::size_of_val(data);
        assert!(n <= self.size, "write past the end of a buffer");
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, self.ptr, n) };
    }
}

/// Bump allocator over large device buffers (Vulkan allocations are few and slow).
pub struct Arena {
    chunks: Vec<Buf>,
    used: usize,
    chunk: usize,
}

impl Arena {
    /// GPU memory held (whole chunks).
    pub fn bytes(&self) -> usize {
        self.chunks.iter().map(|c| c.size).sum()
    }
    pub fn new(chunk: usize) -> Self {
        Self { chunks: vec![], used: 0, chunk }
    }
    pub fn alloc(&mut self, ctx: &Ctx, size: usize) -> Result<Mem> {
        let size = size.max(16).div_ceil(256) * 256;
        let fits = self.chunks.last().is_some_and(|c| self.used + size <= c.size);
        if !fits {
            self.chunks.push(ctx.alloc(size.max(self.chunk))?);
            self.used = 0;
        }
        let c = self.chunks.last().unwrap();
        let m = Mem { addr: c.addr + self.used as u64, ptr: unsafe { c.ptr.add(self.used) }, size };
        self.used += size;
        Ok(m)
    }
    pub fn free(&mut self, ctx: &Ctx) {
        for c in self.chunks.drain(..) {
            ctx.free(c);
        }
        self.used = 0;
    }
}

pub struct Ctx {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub dev: ash::Device,
    pub queue: vk::Queue,
    pool: vk::CommandPool,
    mem_type: u32,
    layout: vk::PipelineLayout,
    pipes: HashMap<&'static str, vk::Pipeline>,
    pub ts_period_ns: f64,
    pub name: String,
    /// COHERE_VKPROF: per-kernel GPU time (us) and count, accumulated over every submitted buffer.
    pub prof: Option<std::cell::RefCell<HashMap<String, (f64, usize)>>>,
}

impl Ctx {
    pub fn new() -> Result<Self> {
        unsafe {
            let entry = ash::Entry::load()?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
            // Prefer a real GPU (integrated or discrete) over software rasterizers.
            let pds = instance.enumerate_physical_devices()?;
            let rank = |pd: &vk::PhysicalDevice| match instance.get_physical_device_properties(*pd).device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                _ => 2,
            };
            let pd = *pds.iter().min_by_key(|p| rank(p)).context("no Vulkan device")?;
            let props = instance.get_physical_device_properties(pd);
            let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
            let qf = instance
                .get_physical_device_queue_family_properties(pd)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .context("no compute queue")? as u32;

            let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .buffer_device_address(true)
                .shader_float16(true)
                .shader_int8(true)
                .storage_buffer8_bit_access(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true)
                .shader_integer_dot_product(true);
            let base = vk::PhysicalDeviceFeatures::default().shader_int64(true);
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
            let dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_features(&base)
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            let dev = instance.create_device(pd, &dci, None)?;
            let queue = dev.get_device_queue(qf, 0);
            let pool = dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(qf).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;

            // One memory type for everything: device-local and host-visible (unified memory on
            // integrated GPUs, ReBAR on discrete ones), else plain host-visible.
            let mp = instance.get_physical_device_memory_properties(pd);
            let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let types = &mp.memory_types[..mp.memory_type_count as usize];
            let heap_size = |t: &vk::MemoryType| mp.memory_heaps[t.heap_index as usize].size;
            let mem_type = types
                .iter()
                .enumerate()
                .filter(|(_, t)| t.property_flags.contains(want | vk::MemoryPropertyFlags::DEVICE_LOCAL))
                .max_by_key(|(_, t)| heap_size(t))
                .filter(|(_, t)| heap_size(t) >= 2 << 30)
                .or_else(|| types.iter().enumerate().find(|(_, t)| t.property_flags.contains(want)))
                .context("no host-visible memory")?
                .0 as u32;

            // The encoder GEMMs in 32-wide subgroups where the device allows (RDNA: wave32, ~3% faster
            // there than the driver's default wave64; slower for the other kernels).
            let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
            instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut p13));
            let sg32 = p13.min_subgroup_size <= 32
                && 32 <= p13.max_subgroup_size
                && p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
            let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
            let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pcr), None)?;
            let mut pipes = HashMap::new();
            for (n, spv) in SHADERS {
                let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))?;
                let module = dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
                let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
                let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
                if sg32 && n.starts_with("gemm_q") {
                    stage = stage.push_next(&mut req);
                }
                let ci = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
                let p = dev.create_compute_pipelines(vk::PipelineCache::null(), &ci, None).map_err(|(_, e)| anyhow!("pipeline {n}: {e}"))?[0];
                dev.destroy_shader_module(module, None);
                pipes.insert(*n, p);
            }
            Ok(Self {
                _entry: entry,
                instance,
                dev,
                queue,
                pool,
                mem_type,
                layout,
                pipes,
                ts_period_ns: props.limits.timestamp_period as f64,
                name,
                prof: std::env::var_os("COHERE_VKPROF").map(|_| Default::default()),
            })
        }
    }

    pub fn alloc(&self, size: usize) -> Result<Buf> {
        unsafe {
            let size = size.max(16);
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let buffer = self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size as u64).usage(usage), None)?;
            let req = self.dev.get_buffer_memory_requirements(buffer);
            if req.memory_type_bits & (1 << self.mem_type) == 0 {
                bail!("buffer can't use the chosen memory type");
            }
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(self.mem_type).push_next(&mut flags);
            let memory = self.dev.allocate_memory(&ai, None)?;
            self.dev.bind_buffer_memory(buffer, memory, 0)?;
            let ptr = self.dev.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())? as *mut u8;
            let addr = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            Ok(Buf { buffer, memory, addr, ptr, size })
        }
    }

    pub fn free(&self, b: Buf) {
        unsafe {
            self.dev.destroy_buffer(b.buffer, None);
            self.dev.free_memory(b.memory, None);
        }
    }

    pub fn cmd(&self) -> Result<Cmd<'_>> {
        unsafe {
            let cb = self.dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1).level(vk::CommandBufferLevel::PRIMARY),
            )?[0];
            self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())?;
            let prof = match self.prof {
                Some(_) => {
                    let qp = self.timestamps(8192)?;
                    self.dev.cmd_reset_query_pool(cb, qp, 0, 8192);
                    self.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 0);
                    Some((qp, std::cell::RefCell::new(Vec::new())))
                }
                None => None,
            };
            Ok(Cmd { ctx: self, cb, prof, tag: std::cell::Cell::new("") })
        }
    }

    pub fn print_prof(&self) {
        if let Some(p) = &self.prof {
            let p = p.borrow();
            let total: f64 = p.values().map(|v| v.0).sum();
            let mut v: Vec<_> = p.iter().collect();
            v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
            for (k, (us, n)) in v {
                eprintln!("{:>10.1} ms {:5.1}% {:8} x {:7.1} us  {k}", us / 1e3, 100.0 * us / total, n, us / *n as f64);
            }
        }
    }

    pub fn timestamps(&self, n: u32) -> Result<vk::QueryPool> {
        Ok(unsafe { self.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(n), None)? })
    }

    pub fn read_timestamps(&self, qp: vk::QueryPool, n: u32) -> Result<Vec<f64>> {
        let mut v = vec![0u64; n as usize];
        unsafe { self.dev.get_query_pool_results(qp, 0, &mut v, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)? };
        Ok(v.iter().map(|&t| t as f64 * self.ts_period_ns / 1e3).collect()) // microseconds
    }
}

impl Drop for Ctx {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device_wait_idle();
            for p in self.pipes.values() {
                self.dev.destroy_pipeline(*p, None);
            }
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Push-constant builder: 8-byte pointers, 4-byte ints/floats, std430-style alignment.
#[derive(Default)]
pub struct Pc(Vec<u8>);

impl Pc {
    pub fn p(mut self, a: u64) -> Self {
        while self.0.len() % 8 != 0 {
            self.0.push(0);
        }
        self.0.extend_from_slice(&a.to_le_bytes());
        self
    }
    pub fn i(mut self, v: i32) -> Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f(mut self, v: f32) -> Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
}

pub struct Cmd<'a> {
    ctx: &'a Ctx,
    pub cb: vk::CommandBuffer,
    prof: Option<(vk::QueryPool, std::cell::RefCell<Vec<String>>)>,
    tag: std::cell::Cell<&'static str>,
}

impl<'a> Cmd<'a> {
    /// Dispatch `name` and make its writes visible to the next dispatch.
    pub fn dispatch(&self, name: &str, groups: (u32, u32, u32), pc: Pc) -> &Self {
        let d = &self.ctx.dev;
        assert!(pc.0.len() <= 128, "push constants for {name} exceed 128 bytes");
        unsafe {
            d.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::COMPUTE, self.ctx.pipes[name]);
            d.cmd_push_constants(self.cb, self.ctx.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc.0);
            d.cmd_dispatch(self.cb, groups.0, groups.1, groups.2);
            if let Some((qp, names)) = &self.prof {
                let mut names = names.borrow_mut();
                names.push(format!("{}{name}", self.tag.get()));
                d.cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, names.len() as u32);
            }
            let mb = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            d.cmd_pipeline_barrier(
                self.cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
        self
    }

    /// Profiling label prefix for the following dispatches.
    pub fn tag(&self, t: &'static str) {
        self.tag.set(t);
    }

    pub fn reset_ts(&self, qp: vk::QueryPool, n: u32) {
        unsafe { self.ctx.dev.cmd_reset_query_pool(self.cb, qp, 0, n) };
    }

    pub fn ts(&self, qp: vk::QueryPool, i: u32) {
        unsafe { self.ctx.dev.cmd_write_timestamp(self.cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, i) };
    }

    /// End, submit, wait, free.
    pub fn run(self) -> Result<()> {
        let r = self.finish()?;
        r.submit_wait()
    }

    /// End recording; the result can be submitted any number of times.
    pub fn finish(self) -> Result<Rec<'a>> {
        let d = &self.ctx.dev;
        unsafe {
            d.end_command_buffer(self.cb)?;
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let prof = self.prof.map(|(qp, n)| (qp, n.into_inner()));
            Ok(Rec { ctx: self.ctx, cb: self.cb, fence, prof })
        }
    }
}

pub struct Rec<'a> {
    ctx: &'a Ctx,
    cb: vk::CommandBuffer,
    fence: vk::Fence,
    prof: Option<(vk::QueryPool, Vec<String>)>,
}

impl Rec<'_> {
    pub fn submit_wait(&self) -> Result<()> {
        let d = &self.ctx.dev;
        unsafe {
            let cbs = [self.cb];
            d.queue_submit(self.ctx.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], self.fence)?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
            d.reset_fences(&[self.fence])?;
        }
        if let (Some((qp, names)), Some(acc)) = (&self.prof, &self.ctx.prof) {
            let t = self.ctx.read_timestamps(*qp, names.len() as u32 + 1)?;
            let mut acc = acc.borrow_mut();
            for (i, n) in names.iter().enumerate() {
                let e = acc.entry(n.clone()).or_default();
                e.0 += t[i + 1] - t[i];
                e.1 += 1;
            }
        }
        Ok(())
    }
}

impl Drop for Rec<'_> {
    fn drop(&mut self) {
        unsafe {
            self.ctx.dev.destroy_fence(self.fence, None);
            self.ctx.dev.free_command_buffers(self.ctx.pool, &[self.cb]);
            if let Some((qp, _)) = &self.prof {
                self.ctx.dev.destroy_query_pool(*qp, None);
            }
        }
    }
}
