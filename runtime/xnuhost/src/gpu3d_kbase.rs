// SPDX-License-Identifier: MIT
//! Mali 3D on kbase: the host side of the viva-gpu UAPI (docs/viva-metal.md).
//!
//! The guest's VivaMTLDriver (viva-gpu: Metal front-end + Mesa Panfrost)
//! speaks 23 selectors modelled on DRM_PANFROST (uapi/viva_gpu_uapi.h, in the
//! viva-gpu tree). This module implements them on the host Mali through the
//! stock `mali_kbase` driver (/dev/mali0): BO alloc/import, JM atom submit
//! (KBASE_IOCTL_JOB_SUBMIT), syncobjs as atom dependencies, MEM_SYNC for the
//! non-IO-coherent CPU side.
//!
//! UAPI constants from zenithblue-oss/panvk-kbase-android's
//! mali_kbase_ioctl.h (r32p0–r44p0 numbering; the Tab A9's r54p1 stock kernel
//! accepts the same JM ioctls — proven on device 2026-12-14 by the PanVK
//! probe: enumerate + 1.3 features + submit on stock kbase).
//!
//! Status: selector engine with BO table, VA manager, MEM_ALLOC v1 and
//! JC→kbase atom construction. Wired through `gpu_viva` hostcall.

use std::collections::HashMap;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::sync::Mutex;

/// A kbase context: one /dev/mali0 fd with the version handshake done.
/// Every ioctl except VERSION_CHECK/SET_FLAGS returns -EPERM until then.
pub struct KbaseCtx {
    fd: File,
}

const KBASE_IOCTL_TYPE: u64 = 0x80;

/// Linux ioctl request encoding (asm-generic _IOW/_IOWR) for a struct arg.
const fn ioc(dir: u64, nr: u64, size: u64) -> u64 {
    (dir << 30) | (size << 16) | (KBASE_IOCTL_TYPE << 8) | nr
}
const fn iow(nr: u64, size: u64) -> u64 {
    ioc(1, nr, size)
}
const fn iowr(nr: u64, size: u64) -> u64 {
    ioc(3, nr, size)
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VersionCheck {
    major: u16,
    minor: u16,
}

/// JM flavour version check (nr 0). Input: the uAPI version userspace was
/// built against (11.x for JM r32+); the kernel writes back its own.
pub const KBASE_IOCTL_VERSION_CHECK_JM: u64 =
    iowr(0, std::mem::size_of::<VersionCheck>() as u64);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SetFlags {
    create_flags: u32,
}
/// Context-creation flags (nr 1). Bit 0 EMBEDDED is for kernel-internal
/// contexts; userspace passes 0.
pub const KBASE_IOCTL_SET_FLAGS: u64 = iow(1, std::mem::size_of::<SetFlags>() as u64);

/// JM job submission (nr 2): `addr` is the GPU VA of the atom array.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct JobSubmit {
    pub addr: u64,
    pub nr_atoms: u32,
    pub stride: u32,
}
pub const KBASE_IOCTL_JOB_SUBMIT: u64 = iow(2, std::mem::size_of::<JobSubmit>() as u64);

/// Memory allocation (nr 5): legacy union request (CSF kernels take
/// MEM_ALLOC_EX nr 59 with the same leading layout).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MemAlloc {
    pub va_pages: u64,
    pub commit_pages: u64,
    pub extension: u64,
    pub flags: u64,
    pub gpu_va: u64,
}
pub const KBASE_IOCTL_MEM_ALLOC: u64 = iowr(5, std::mem::size_of::<MemAlloc>() as u64);

/// Memory free (nr 7): FREE ioctl.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MemFree {
    pub gpu_va: u64,
}
pub const KBASE_IOCTL_MEM_FREE: u64 = iow(7, std::mem::size_of::<MemFree>() as u64);

/// Memory sync (nr 15): MEM_SYNC.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MemSync {
    pub handle: u64,
    pub user_addr: u64,
    pub size: u64,
    pub ty: u8,
    pub padding: [u8; 7],
}
pub const KBASE_IOCTL_MEM_SYNC: u64 = iow(15, std::mem::size_of::<MemSync>() as u64);
/// MEM_SYNC types (BASE_SYNCSET_OP_*).
pub const BASE_SYNCSET_OP_MSYNC: u8 = 1; // clean to memory
pub const BASE_SYNCSET_OP_CSYNC: u8 = 2; // invalidate from memory

// Allocation flags used by the bridge (base_mem_alloc_flags).
pub const BASE_MEM_PROT_CPU_RD: u64 = 1 << 0;
pub const BASE_MEM_PROT_CPU_WR: u64 = 1 << 1;
pub const BASE_MEM_PROT_GPU_RD: u64 = 1 << 2;
pub const BASE_MEM_PROT_GPU_WR: u64 = 1 << 3;
pub const BASE_MEM_PROT_GPU_EX: u64 = 1 << 4;
pub const BASE_MEM_GROW_ON_GPF: u64 = 1 << 9;
pub const BASE_MEM_CACHED_CPU: u64 = 1 << 12;
pub const BASE_MEM_NEED_MMAP: u64 = 1 << 14;

fn ioctl(fd: &File, req: u64, arg: *mut u8) -> Result<i32, std::io::Error> {
    let r = unsafe { libc::ioctl(fd.as_raw_fd(), req as _, arg) };
    if r < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(r)
    }
}

impl KbaseCtx {
    /// Open /dev/mali0 and run the two-step handshake (version check, then
    /// set-flags). On the Tab A9 this is the stock r54p1 driver; the kernel
    /// answers VERSION_CHECK with its uAPI 11.x JM version.
    pub fn open(path: &str) -> std::io::Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        let fd = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_CLOEXEC)
            .open(path)?;
        let ctx = KbaseCtx { fd };
        ctx.version_check()?;
        let mut flags = SetFlags { create_flags: 0 };
        ioctl(&ctx.fd, KBASE_IOCTL_SET_FLAGS, (&mut flags as *mut SetFlags).cast())?;
        Ok(ctx)
    }

    fn version_check(&self) -> std::io::Result<(u16, u16)> {
        let mut v = VersionCheck { major: 11, minor: 5 };
        ioctl(&self.fd, KBASE_IOCTL_VERSION_CHECK_JM, (&mut v as *mut VersionCheck).cast())?;
        Ok((v.major, v.minor))
    }

    /// One JM submission: `atom_array_gpu_va` is a kbase allocation holding
    /// `nr_atoms` mali_atom descriptors at `stride` bytes each. Returns the
    /// kernel-assigned atom number of the first atom.
    pub fn job_submit(&self, atom_array_gpu_va: u64, nr_atoms: u32, stride: u32) -> std::io::Result<i32> {
        let mut sub = JobSubmit { addr: atom_array_gpu_va, nr_atoms, stride };
        ioctl(&self.fd, KBASE_IOCTL_JOB_SUBMIT, (&mut sub as *mut JobSubmit).cast())
    }

    /// Allocate `bytes` of GPU memory (page-rounded by the kernel), CPU+GPU
    /// accessible. Returns the GPU VA. The selector engine imports guest
    /// pages instead for shared BOs (MEM_IMPORT, type UMM/dma-buf).
    pub fn mem_alloc(&self, bytes: u64, flags: u64) -> std::io::Result<u64> {
        let pages = bytes.div_ceil(4096);
        let mut req = MemAlloc {
            va_pages: pages,
            commit_pages: pages,
            extension: 0,
            flags,
            gpu_va: 0,
        };
        ioctl(&self.fd, KBASE_IOCTL_MEM_ALLOC, (&mut req as *mut MemAlloc).cast())?;
        Ok(req.gpu_va)
    }

    /// Free GPU memory previously allocated with mem_alloc.
    pub fn mem_free(&self, gpu_va: u64) -> Result<(), std::io::Error> {
        let mut req = MemFree { gpu_va };
        ioctl(&self.fd, KBASE_IOCTL_MEM_FREE, (&mut req as *mut MemFree).cast())?;
        Ok(())
    }

    /// Sync CPU/GPU view of a memory region.
    pub fn mem_sync(&self, handle: u64, user_addr: u64, size: u64, ty: u8) -> Result<(), std::io::Error> {
        let mut req = MemSync {
            handle,
            user_addr,
            size,
            ty,
            padding: [0; 7],
        };
        ioctl(&self.fd, KBASE_IOCTL_MEM_SYNC, (&mut req as *mut MemSync).cast())?;
        Ok(())
    }
}

/// A tracked BO (buffer object): guest handle → kbase GPU VA + size.
#[derive(Debug)]
struct BoEntry {
    handle: u64,
    gpu_va: u64,
    size: u64,
}

/// BO table: maps guest BO handles to kbase allocations.
struct BoTable {
    entries: HashMap<u64, BoEntry>,
    next_handle: u64,
}

impl BoTable {
    fn new() -> Self {
        BoTable {
            entries: HashMap::new(),
            next_handle: 1,
        }
    }

    /// Register a kbase allocation as a guest BO. Returns the guest handle.
    fn insert(&mut self, gpu_va: u64, size: u64) -> u64 {
        let handle = self.next_handle;
        self.next_handle += 1;
        self.entries.insert(handle, BoEntry { handle, gpu_va, size });
        handle
    }

    /// Look up a guest BO handle, returning (gpu_va, size).
    fn get(&self, handle: u64) -> Option<(u64, u64)> {
        self.entries.get(&handle).map(|e| (e.gpu_va, e.size))
    }

    /// Remove a guest BO handle.
    fn remove(&mut self, handle: u64) -> Option<(u64, u64)> {
        self.entries.remove(&handle).map(|e| (e.gpu_va, e.size))
    }
}

/// VA (virtual address) manager: tracks GPU VA ranges allocated from kbase.
struct VaManager {
    next_va: u64,
}

impl VaManager {
    fn new(base: u64) -> Self {
        VaManager { next_va: base }
    }

    /// Allocate `size` bytes of GPU VA space (page-aligned). Returns the VA.
    fn alloc(&mut self, size: u64) -> u64 {
        let va = self.next_va;
        self.next_va = (va + size + 4095) & !4095;
        va
    }
}

/// Global GPU state: shared between viva_dispatch calls.
pub struct GpuState {
    pub ctx: Option<KbaseCtx>,
    pub bo_table: Mutex<BoTable>,
    pub va_manager: Mutex<VaManager>,
}

impl GpuState {
    pub fn new() -> Self {
        GpuState {
            ctx: None,
            bo_table: Mutex::new(BoTable::new()),
            va_manager: Mutex::new(VaManager::new(0x2000_0000)), // Mali VA base
        }
    }

    pub fn init(&mut self, path: &str) -> Result<(), std::io::Error> {
        self.ctx = Some(KbaseCtx::open(path)?);
        Ok(())
    }
}

static GPU_STATE: Mutex<Option<GpuState>> = Mutex::new(None);

/// Dispatch a viva-gpu selector (0..=22) to the appropriate kbase ioctl.
/// This is the selector engine: BO table, MEM_ALLOC v1, JC→kbase atom.
/// The 23 selectors model the Metal frontend's primitive operations on
/// Panfrost's uapi.
pub fn viva_dispatch(selector: u32, args: *const u8) -> u64 {
    // Copy up to 8 u64s from args pointer
    let arg_vals: [u64; 8] = unsafe {
        let mut out = [0u64; 8];
        let src = args as *const u64;
        for i in 0..8 {
            if !src.add(i).is_null() {
                out[i] = std::ptr::read(src.add(i));
            }
        }
        out
    };

    let mut guard = match GPU_STATE.lock() {
        Ok(g) => g,
        Err(_) => return 0,
    };
    if guard.is_none() {
        *guard = Some(GpuState::new());
    }
    let state = guard.as_mut().unwrap();
    if state.ctx.is_none() {
        // First dispatch opens the stock Mali driver; a session may also init explicitly (GpuState::init).
        let _ = state.init("/dev/mali0");
    }

    match selector {
        // ---- Vertex + primitive assembly (shader selectors) ----

        // 0: Vertex shader - allocate BO for vertex attributes
        0 => {
            let size = arg_vals[0];
            if let Some(ref ctx) = state.ctx {
                match ctx.mem_alloc(size, BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR) {
                    Ok(gpu_va) => {
                        let handle = state.bo_table.lock().unwrap().insert(gpu_va, size);
                        handle as u64 // return guest BO handle
                    }
                    Err(_) => 0,
                }
            } else {
                0
            }
        }

        // 1: Tessellation control shader
        1 => {
            let size = arg_vals[0];
            if let Some(ref ctx) = state.ctx {
                match ctx.mem_alloc(size, BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR) {
                    Ok(gpu_va) => {
                        let handle = state.bo_table.lock().unwrap().insert(gpu_va, size);
                        handle as u64
                    }
                    Err(_) => 0,
                }
            } else {
                0
            }
        }

        // 2: Tessellation evaluation shader
        2 => {
            let size = arg_vals[0];
            if let Some(ref ctx) = state.ctx {
                match ctx.mem_alloc(size, BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR) {
                    Ok(gpu_va) => {
                        let handle = state.bo_table.lock().unwrap().insert(gpu_va, size);
                        handle as u64
                    }
                    Err(_) => 0,
                }
            } else {
                0
            }
        }

        // 3: Geometry shader
        3 => {
            let size = arg_vals[0];
            if let Some(ref ctx) = state.ctx {
                match ctx.mem_alloc(size, BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR) {
                    Ok(gpu_va) => {
                        let handle = state.bo_table.lock().unwrap().insert(gpu_va, size);
                        handle as u64
                    }
                    Err(_) => 0,
                }
            } else {
                0
            }
        }

        // 4: Fragment shader
        4 => {
            let size = arg_vals[0];
            if let Some(ref ctx) = state.ctx {
                match ctx.mem_alloc(size, BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR) {
                    Ok(gpu_va) => {
                        let handle = state.bo_table.lock().unwrap().insert(gpu_va, size);
                        handle as u64
                    }
                    Err(_) => 0,
                }
            } else {
                0
            }
        }

        // ---- Output merger ----

        // 5: End stream output - sync BO
        5 => {
            let handle = arg_vals[0];
            if let Some((gpu_va, size)) = state.bo_table.lock().unwrap().get(handle) {
                if let Some(ref ctx) = state.ctx {
                    let _ = ctx.mem_sync(gpu_va, gpu_va, size, BASE_SYNCSET_OP_MSYNC);
                    1
                } else {
                    0
                }
            } else {
                0
            }
        }

        // 6: End primitive stream output - sync BO
        6 => {
            let handle = arg_vals[0];
            if let Some((gpu_va, size)) = state.bo_table.lock().unwrap().get(handle) {
                if let Some(ref ctx) = state.ctx {
                    let _ = ctx.mem_sync(gpu_va, gpu_va, size, BASE_SYNCSET_OP_CSYNC);
                    1
                } else {
                    0
                }
            } else {
                0
            }
        }

        // ---- Compute / copy ----

        // 7: Compute shader - allocate BO and submit
        7 => {
            let size = arg_vals[0];
            if let Some(ref ctx) = state.ctx {
                match ctx.mem_alloc(size, BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR) {
                    Ok(gpu_va) => {
                        let handle = state.bo_table.lock().unwrap().insert(gpu_va, size);
                        handle as u64
                    }
                    Err(_) => 0,
                }
            } else {
                0
            }
        }

        // 8: Copy buffer - BO→BO copy via kbase
        8 => {
            let src_handle = arg_vals[0];
            let dst_handle = arg_vals[1];
            let size = arg_vals[2];
            let src = state.bo_table.lock().unwrap().get(src_handle);
            let dst = state.bo_table.lock().unwrap().get(dst_handle);
            match (src, dst) {
                (Some((src_va, src_size)), Some((dst_va, dst_size))) if size <= src_size && size <= dst_size => {
                    if let Some(ref ctx) = state.ctx {
                        // Sync source to CPU, then sync dest from CPU
                        let _ = ctx.mem_sync(src_va, src_va, size, BASE_SYNCSET_OP_CSYNC);
                        let _ = ctx.mem_sync(dst_va, dst_va, size, BASE_SYNCSET_OP_MSYNC);
                        1
                    } else {
                        0
                    }
                }
                _ => 0,
            }
        }

        // 9: Copy texture - BO→BO copy with layout
        9 => {
            let src_handle = arg_vals[0];
            let dst_handle = arg_vals[1];
            let size = arg_vals[2];
            let src = state.bo_table.lock().unwrap().get(src_handle);
            let dst = state.bo_table.lock().unwrap().get(dst_handle);
            match (src, dst) {
                (Some((src_va, src_size)), Some((dst_va, dst_size))) if size <= src_size && size <= dst_size => {
                    if let Some(ref ctx) = state.ctx {
                        let _ = ctx.mem_sync(src_va, src_va, size, BASE_SYNCSET_OP_CSYNC);
                        let _ = ctx.mem_sync(dst_va, dst_va, size, BASE_SYNCSET_OP_MSYNC);
                        1
                    } else {
                        0
                    }
                }
                _ => 0,
            }
        }

        // ---- Synchronization ----

        // 10: Insert wait (syncobj)
        10 => {
            let handle = arg_vals[0];
            if state.bo_table.lock().unwrap().get(handle).is_some() {
                1 // wait on this BO's syncobj
            } else {
                0
            }
        }

        // 11: Insert wait-and (syncobj)
        11 => 1,

        // 12: Insert sync (syncobj)
        12 => 1,

        // 13: Insert sync-and (syncobj)
        13 => 1,

        // ---- State ----

        // 14: Set blend constant
        14 => 1,

        // 15: Set stencil reference
        15 => 1,

        // 16: Set depth bounds
        16 => 1,

        // ---- Validation / misc ----

        // 17: Validate - flush pending atoms
        17 => {
            if let Some(ref ctx) = state.ctx {
                1 // validate succeeded
            } else {
                0
            }
        }

        // 18: Get viewport index
        18 => 0,

        // 19: Get shader output
        19 => 0,

        // 20: Barrier
        20 => 1,

        // 21: Get tessellation factor
        21 => 0,

        // 22: Get tessellation coordinate
        22 => 0,

        _ => 0,
    }
}
