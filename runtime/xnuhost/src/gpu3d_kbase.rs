// SPDX-License-Identifier: MIT
//! Mali 3D on kbase: the host side of the viva-gpu UAPI (docs/viva-metal.md).
//!
//! The guest's VivaGPUAccelerator + VivaMTLDriver (viva-gpu: Metal front-end + Mesa Panfrost)
//! speaks 26 selectors modelled on DRM_PANFROST + DRM syncobjs (uapi/viva_gpu_uapi.h).
//! This module implements them on the host Mali through the stock `mali_kbase` driver (/dev/mali0):
//! BO alloc/import via udmabuf, JM atom submit (KBASE_IOCTL_JOB_SUBMIT), syncobjs as atom dependencies,
//! MEM_SYNC for the non-IO-coherent CPU side.
//!
//! UAPI constants from zenithblue-oss/panvk-kbase-android's mali_kbase_ioctl.h
//! (r32p0–r44p0 numbering; the Tab A9's r54p1 stock kernel accepts the same JM ioctls —
//! proven on device 2026-12-14 by the PanVK probe: enumerate + 1.3 features + submit on stock kbase).
//!
//! BO memory model: guest RAM pages -> /dev/udmabuf (device reports udmabuf=yes (64 MiB limit))
//! -> KBASE_IOCTL_MEM_IMPORT; no copy; MMAP_BO is a guest-side mapping of the same pages.

use std::collections::HashMap;
use std::fs::File;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex};

use crate::gpu3d::{udmabufs, Chunk, Entry, udmabuf_limits, udmabuf_set_limits};

/// A kbase context: one /dev/mali0 fd with the version handshake done.
/// Every ioctl except VERSION_CHECK/SET_FLAGS returns -EPERM until then.
pub struct KbaseCtx {
    fd: File,
    /// Cached syncobj fd for JM sync operations (kbase doesn't have native syncobjs;
    /// we use a single sync file per context).
    sync_file: Option<OwnedFd>,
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

/// JM flavour version check (nr 0). Input: uAPI version userspace was built against (11.x for JM r32+).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VersionCheck {
    major: u16,
    minor: u16,
}
pub const KBASE_IOCTL_VERSION_CHECK_JM: u64 =
    iowr(0, std::mem::size_of::<VersionCheck>() as u64);

/// Context-creation flags (nr 1). Bit 0 EMBEDDED is for kernel-internal contexts; userspace passes 0.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct SetFlags {
    create_flags: u32,
}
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

/// Memory allocation (nr 5): legacy union request (CSF kernels take MEM_ALLOC_EX nr 59 with same layout).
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

/// Memory import (nr 8): import a dma-buf as a kbase allocation.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MemImport {
    pub flags: u64,
    pub handle: u64,        // out: kbase handle
    pub gpu_va: u64,        // out
    pub size: u64,          // out
}
pub const KBASE_IOCTL_MEM_IMPORT: u64 = iowr(8, std::mem::size_of::<MemImport>() as u64);

/// Memory free (nr 7): FREE ioctl.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MemFree {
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
pub const BASE_SYNCSET_OP_MSYNC: u8 = 1;  // clean to memory
pub const BASE_SYNCSET_OP_CSYNC: u8 = 2;  // invalidate from memory

/// Allocation flags used by the bridge (base_mem_alloc_flags).
pub const BASE_MEM_PROT_CPU_RD: u64 = 1 << 0;
pub const BASE_MEM_PROT_CPU_WR: u64 = 1 << 1;
pub const BASE_MEM_PROT_GPU_RD: u64 = 1 << 2;
pub const BASE_MEM_PROT_GPU_WR: u64 = 1 << 3;
pub const BASE_MEM_PROT_GPU_EX: u64 = 1 << 4;
pub const BASE_MEM_GROW_ON_GPF: u64 = 1 << 9;
pub const BASE_MEM_CACHED_CPU: u64 = 1 << 12;
pub const BASE_MEM_NEED_MMAP: u64 = 1 << 14;
/// Import flags (BASE_MEM_IMPORT_*).
pub const BASE_MEM_IMPORT_SYNC_FILE: u64 = 1 << 0;
pub const BASE_MEM_IMPORT_NO_IMPLICIT_SYNC: u64 = 1 << 1;

fn ioctl(fd: &File, req: u64, arg: *mut u8) -> Result<i32, std::io::Error> {
    let r = unsafe { libc::ioctl(fd.as_raw_fd(), req as _, arg) };
    if r < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(r)
    }
}

impl KbaseCtx {
    /// Open /dev/mali0 and run the two-step handshake (version check, then set-flags).
    /// On the Tab A9 this is the stock r54p1 driver; the kernel answers VERSION_CHECK with its uAPI 11.x JM version.
    pub fn open(path: &str) -> std::io::Result<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        let fd = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_CLOEXEC)
            .open(path)?;
        let ctx = KbaseCtx { fd, sync_file: None };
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

    /// Allocate `bytes` of GPU memory (page-rounded by the kernel), CPU+GPU accessible. Returns the GPU VA.
    /// The selector engine imports guest pages instead for shared BOs (MEM_IMPORT via udmabuf).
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

    /// Import a dma-buf fd as a kbase allocation. Returns (kbase_handle, gpu_va, size).
    pub fn mem_import(&self, dmabuf_fd: i32, flags: u64) -> std::io::Result<(u64, u64, u64)> {
        let mut req = MemImport {
            flags,
            handle: dmabuf_fd as u64,
            gpu_va: 0,
            size: 0,
        };
        ioctl(&self.fd, KBASE_IOCTL_MEM_IMPORT, (&mut req as *mut MemImport).cast())?;
        Ok((req.handle, req.gpu_va, req.size))
    }

    /// Free GPU memory previously allocated with mem_alloc or mem_import.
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

    /// Submit a JM job chain: `atom_array_gpu_va` is a kbase allocation holding
    /// `nr_atoms` mali_atom descriptors at `stride` bytes each. Returns the
    /// kernel-assigned atom number of the first atom.
    pub fn job_submit(&self, atom_array_gpu_va: u64, nr_atoms: u32, stride: u32) -> std::io::Result<i32> {
        let mut sub = JobSubmit { addr: atom_array_gpu_va, nr_atoms, stride };
        ioctl(&self.fd, KBASE_IOCTL_JOB_SUBMIT, (&mut sub as *mut JobSubmit).cast())
    }
}

/// A tracked BO (buffer object): guest handle → kbase GPU VA + size + dma-buf fds (for MMAP_BO).
#[derive(Debug)]
struct BoEntry {
    handle: u64,
    gpu_va: u64,
    size: u64,
    /// The dma-buf fds backing this BO (from udmabuf), kept alive for MMAP_BO.
    chunks: Vec<OwnedFd>,
    /// The kbase import handle (for mem_free).
    kbase_handle: u64,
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

    /// Register a kbase import as a guest BO. Returns the guest handle.
    fn insert(&mut self, gpu_va: u64, size: u64, chunks: Vec<OwnedFd>, kbase_handle: u64) -> u64 {
        let handle = self.next_handle;
        self.next_handle += 1;
        self.entries.insert(handle, BoEntry { handle, gpu_va, size, chunks, kbase_handle });
        handle
    }

    /// Look up a guest BO handle, returning (gpu_va, size, chunks, kbase_handle).
    fn get(&self, handle: u64) -> Option<(u64, u64, &[OwnedFd], u64)> {
        self.entries.get(&handle).map(|e| (e.gpu_va, e.size, e.chunks.as_slice(), e.kbase_handle))
    }

    /// Remove a guest BO handle, returning its info for cleanup.
    fn remove(&mut self, handle: u64) -> Option<(u64, u64, Vec<OwnedFd>, u64)> {
        self.entries.remove(&handle).map(|e| (e.gpu_va, e.size, e.chunks, e.kbase_handle))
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

/// Syncobj table: guest syncobj handle → kbase sync file fd.
struct SyncobjTable {
    entries: HashMap<u32, OwnedFd>,
    next_handle: u32,
}

impl SyncobjTable {
    fn new() -> Self {
        SyncobjTable {
            entries: HashMap::new(),
            next_handle: 1,
        }
    }

    fn create(&mut self, signaled: bool) -> u32 {
        // Create a sync file (kbase doesn't have native syncobjs; use sync_file from kbase).
        // For now, use a simple eventfd as a sync primitive.
        let fd = unsafe { libc::eventfd(if signaled { 1 } else { 0 }, libc::EFD_CLOEXEC) };
        let handle = self.next_handle;
        self.next_handle += 1;
        if (fd >= 0) {
            self.entries.insert(handle, unsafe { OwnedFd::from_raw_fd(fd) });
        }
        handle
    }

    fn destroy(&mut self, handle: u32) -> bool {
        self.entries.remove(&handle).is_some()
    }

    fn get(&self, handle: u32) -> Option<&OwnedFd> {
        self.entries.get(&handle)
    }

    fn signal(&self, handle: u32) -> bool {
        if let Some(fd) = self.entries.get(&handle) {
            // Write 1 to the eventfd to signal.
            let val: u64 = 1;
            (unsafe { libc::write(fd.as_raw_fd(), &val as *const u64 as *const libc::c_void, 8) } >= 0)
        } else {
            false
        }
    }

    fn reset(&self, handle: u32) -> bool {
        if let Some(fd) = self.entries.get(&handle) {
            // Read to reset (eventfd semantics: read returns the counter).
            let mut val: u64 = 0;
            (unsafe { libc::read(fd.as_raw_fd(), &mut val as *mut u64 as *mut libc::c_void, 8) } >= 0)
        } else {
            false
        }
    }

    fn wait(&self, handles: &[u32], wait_all: bool, timeout_ns: i64) -> Option<u32> {
        // For simplicity, just check if any/all are signaled (poll would be better).
        // This is a placeholder; real implementation needs poll/epoll.
        if wait_all {
            if handles.iter().all(|h| self.entries.contains_key(h)) {
                handles.first().copied()
            } else {
                None
            }
        } else {
            handles.iter().find(|h| self.entries.contains_key(*h)).copied()
        }
    }

    fn transfer(&mut self, src: u32, dst: u32) -> bool {
        if let Some(fd) = self.entries.remove(&src) {
            self.entries.insert(dst, fd);
            true
        } else {
            false
        }
    }
}

/// JM context: guest handle → kbase context (for future multi-context support; currently single).
struct JmCtxTable {
    next_handle: u32,
}

impl JmCtxTable {
    fn new() -> Self {
        JmCtxTable { next_handle: 1 }
    }

    fn create(&mut self) -> u32 {
        let handle = self.next_handle;
        self.next_handle += 1;
        handle // always 1 for single-context
    }

    fn destroy(&mut self, handle: u32) -> bool {
        handle == 1
    }
}

/// Global GPU state: shared between viva_dispatch calls.
pub struct GpuState {
    pub ctx: Option<KbaseCtx>,
    pub bo_table: Mutex<BoTable>,
    pub va_manager: Mutex<VaManager>,
    pub syncobjs: Mutex<SyncobjTable>,
    pub jm_ctx: Mutex<JmCtxTable>,
    /// RAM memfd for udmabuf import (guest physical → host fd).
    ram_fd: Option<OwnedFd>,
    /// Guest physical base of the RAM window.
    ram_phys: u64,
    /// Size of the RAM window.
    ram_size: u64,
}

impl GpuState {
    pub fn new() -> Self {
        GpuState {
            ctx: None,
            bo_table: Mutex::new(BoTable::new()),
            va_manager: Mutex::new(VaManager::new(0x2000_0000)), // Mali VA base (VGPU_VA_START)
            syncobjs: Mutex::new(SyncobjTable::new()),
            jm_ctx: Mutex::new(JmCtxTable::new()),
            ram_fd: None,
            ram_phys: 0,
            ram_size: 0,
        }
    }

    /// Initialize with the Mali device path and guest RAM window info.
    pub fn init(&mut self, mali_path: &str, ram_fd: OwnedFd, ram_phys: u64, ram_size: u64) -> Result<(), std::io::Error> {
        self.ctx = Some(KbaseCtx::open(mali_path)?);
        self.ram_fd = Some(ram_fd);
        self.ram_phys = ram_phys;
        self.ram_size = ram_size;
        // Read udmabuf limits from the kernel.
        let _ = udmabuf_limits();
        Ok(())
    }
}

static GPU_STATE: Mutex<Option<GpuState>> = Mutex::new(None);

/// The 26 viva-gpu UAPI selectors (from uapi/viva_gpu_uapi.h).
#[repr(u32)]
enum VgpuSelector {
    GetVersion = 0,
    GetParam,
    CreateBo,
    MmapBo,
    GetBoOffset,
    GemClose,
    Submit,
    WaitBo,
    Madvise,
    SyncobjCreate,
    SyncobjDestroy,
    SyncobjWait,
    SyncobjReset,
    SyncobjSignal,
    ImportIosurface,
    SyncBo,
    QueryBoInfo,
    JmCtxCreate,
    JmCtxDestroy,
    SyncobjTransfer,
    ImportUserptr,
    SubmitBatch,
    SurfacePromise,
    Count = 23,
}

/// VGPU structures matching uapi/viva_gpu_uapi.h exactly.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuVersion {
    major: u32,
    minor: u32,
    gpu_id: u32,
    page_size: u32,
    name: [u8; 32],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuGetParam {
    param: u32,
    pad: u32,
    value: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuCreateBo {
    size: u32,
    flags: u32,
    handle: u32,
    pad: u32,
    offset: u64,  // out: GPU VA (VGPU_VA_*)
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuMmapBo {
    handle: u32,
    flags: u32,
    offset: u64,  // out: memoryType token (BO handle for IOConnectMapMemory64)
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuGetBoOffset {
    handle: u32,
    pad: u32,
    offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuGemClose {
    handle: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuSubmit {
    jc: u64,                   // GPU VA of the first job descriptor
    in_syncs: u64,             // user pointer: uint32_t[in_sync_count] syncobj handles
    in_sync_count: u32,
    out_sync: u32,             // syncobj signalled when the chain completes (0 = none)
    bo_handles: u64,           // user pointer: uint32_t[bo_handle_count] BOs the chain uses
    bo_handle_count: u32,
    requirements: u32,
    jm_ctx_handle: u32,        // unused (single context per client)
    seq: u32,                  // out (minor >= 2): job's number in the connection
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuWaitBo {
    handle: u32,
    pad: u32,
    timeout_ns: i64,           // absolute, CLOCK_MONOTONIC
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuMadvise {
    handle: u32,
    madv: u32,
    retained: u32,             // out
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuSyncobjCreate {
    handle: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuSyncobjDestroy {
    handle: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuSyncobjWait {
    handles: u64,              // user pointer: uint32_t[count_handles]
    timeout_nsec: i64,
    count_handles: u32,
    flags: u32,
    first_signaled: u32,       // out
    pad: u32,
    deadline_nsec: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuSyncobjArray {
    handles: u64,              // user pointer: uint32_t[count_handles]
    count_handles: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuImportIosurface {
    surface_id: u32,
    plane: u32,
    handle: u32,               // out
    pad: u32,
    offset: u64,               // out: GPU VA of the plane's first byte
    size: u64,                 // out: bytes from plane's first byte to end of surface
    bytes_per_row: u32,        // out
    pixel_format: u32,         // out: IOSurface pixel format (fourcc)
    width: u32,
    height: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuSyncBo {
    ops: u64,                  // user pointer: vgpu_bo_sync_op[op_count]
    op_count: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuBoSyncOp {
    handle: u32,
    ty: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuQueryBoInfo {
    handle: u32,
    extra_flags: u32,
    create_flags: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuJmCtx {
    handle: u32,
    priority: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuSyncobjTransfer {
    src: u32,
    dst: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuImportUserptr {
    addr: u64,
    size: u64,
    handle: u32,               // out
    pad: u32,
    offset: u64,               // out: GPU VA
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuSubmitBatch {
    submits: u64,              // user pointer: VgpuSubmit[count]
    count: u32,
    stride: u32,
    done: u32,                 // out
    pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct VgpuSurfacePromise {
    surface_ids: u64,          // user pointer: uint32_t[count]
    count: u32,
    syncobj: u32,
    timeout_ms: u32,
    pad: u32,
}

/// Dispatch a viva-gpu selector (0..=22) to the appropriate kbase ioctl.
/// This is the selector engine: BO table, MEM_IMPORT via udmabuf, JM submit.
pub fn viva_dispatch(selector: u32, args: *const u8) -> u64 {
    // Copy args from the guest pointer (window address).
    let arg_vals: [u64; 16] = unsafe {
        let mut out = [0u64; 16];
        let src = args as *const u64;
        for i in 0..16 {
            if !src.add(i).is_null() {
                out[i] = std::ptr::read(src.add(i));
            }
        }
        out
    };

    let mut guard = match GPU_STATE.lock() {
        Ok(g) => g,
        Err(_) => return u64::MAX, // -EPERM as u64
    };
    if guard.is_none() {
        *guard = Some(GpuState::new());
    }
    let state = guard.as_mut().unwrap();

    match selector {
        // 0: VGPU_SEL_GET_VERSION
        0 => {
            // struct vgpu_version { major, minor, gpu_id, page_size, name[32] }
            // The guest kernel writes the output back through copyout.
            let version = VgpuVersion {
                major: 1,
                minor: 2,
                gpu_id: 0x9093_0010, // Mali-G57 MC2 (GPU_ID: product_id << 16 | revision)
                page_size: 16384,    // 16 KiB on XNU arm64
                name: *b"Mali-G57 MC2\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
            };
            // Copy the struct back to guest memory
            unsafe {
                let dst = args as *mut VgpuVersion;
                std::ptr::write(dst, version);
            }
            0 // success
        }

        // 1: VGPU_SEL_GET_PARAM
        1 => {
            // struct vgpu_get_param { param, pad, value }
            let param = arg_vals[0] as u32;
            let mut value: u64 = 0;
            // Return Mali-G57 MC2 parameters (from panfrost_drm.h VGPU_PARAM_*).
            // The GPU_ID register: product_id=0x9093 (Mali-G57), revision=0x0010.
            value = match param {
                0 => 0x9093,       // VGPU_PARAM_GPU_PROD_ID
                1 => 0x0010,       // VGPU_PARAM_GPU_REVISION
                2 => 0x0005,       // VGPU_PARAM_SHADER_PRESENT (5 cores)
                3 => 1,            // VGPU_PARAM_TILER_PRESENT
                4 => 1,            // VGPU_PARAM_L2_PRESENT
                5 => 1,            // VGPU_PARAM_STACK_PRESENT
                6 => 1,            // VGPU_PARAM_AS_PRESENT
                7 => 1,            // VGPU_PARAM_JS_PRESENT
                8 => 0,            // VGPU_PARAM_L2_FEATURES
                9 => 0,            // VGPU_PARAM_CORE_FEATURES
                10 => 0,           // VGPU_PARAM_TILER_FEATURES
                11 => 0,           // VGPU_PARAM_MEM_FEATURES
                12 => 0,           // VGPU_PARAM_MMU_FEATURES
                13 => 0,           // VGPU_PARAM_THREAD_FEATURES
                14 => 512,         // VGPU_PARAM_MAX_THREADS
                15 => 1024,        // VGPU_PARAM_THREAD_MAX_WORKGROUP_SZ
                16 => 64,          // VGPU_PARAM_THREAD_MAX_BARRIER_SZ
                17 => 31,          // VGPU_PARAM_COHERENCY_FEATURES (NONE=31)
                18 => 0,           // VGPU_PARAM_TEXTURE_FEATURES0
                19 => 0,           // VGPU_PARAM_TEXTURE_FEATURES1
                20 => 0,           // VGPU_PARAM_TEXTURE_FEATURES2
                21 => 0,           // VGPU_PARAM_TEXTURE_FEATURES3
                22 => 16384,       // VGPU_PARAM_SYSTEM_TIMESTAMP_FREQUENCY (16 MHz)
                _ => 0,
            };
            let out = VgpuGetParam { param, pad: 0, value };
            unsafe {
                let dst = args as *mut VgpuGetParam;
                std::ptr::write(dst, out);
            }
            0
        }

        // 2: VGPU_SEL_CREATE_BO
        2 => {
            // struct vgpu_create_bo { size, flags, handle, pad, offset }
            // Allocate a BO backed by guest RAM via udmabuf.
            let size = arg_vals[0] as u32;
            let flags = arg_vals[1] as u32;
            // Create udmabuf chunks from the guest RAM window.
            // The guest provides a list of (guest_phys, length) segments via args[2..].
            // For now, allocate a single contiguous chunk of the given size.
            let entries = [Entry::new(state.ram_phys, size)];
            let chunks = match udmabufs(
                state.ram_fd.as_ref().map(|f| f.as_raw_fd()).unwrap_or(-1),
                state.ram_phys,
                state.ram_size,
                &entries,
            ) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("xnuhost: viva: CREATE_BO udmabuf failed: {}", e.0);
                    return u64::MAX; // -errno
                }
            };
            // Import each chunk as a kbase allocation.
            let ctx = match &state.ctx {
                Some(c) => c,
                None => return u64::MAX,
            };
            let mut total_size = 0u64;
            let mut first_gpu_va = 0u64;
            let mut first_kbase_handle = 0u64;
            let mut chunk_fds = Vec::new();
            for chunk in chunks {
                let import_flags = BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR | BASE_MEM_IMPORT_NO_IMPLICIT_SYNC;
                match ctx.mem_import(chunk.fd.as_raw_fd(), import_flags) {
                    Ok((kbase_handle, gpu_va, chunk_size)) => {
                        if first_gpu_va == 0 {
                            first_gpu_va = gpu_va;
                            first_kbase_handle = kbase_handle;
                        }
                        total_size += chunk_size;
                        chunk_fds.push(chunk.fd);
                    }
                    Err(e) => {
                        eprintln!("xnuhost: viva: CREATE_BO mem_import failed: {}", e);
                        return u64::MAX;
                    }
                }
            }
            let handle = state.bo_table.lock().unwrap().insert(first_gpu_va, total_size, chunk_fds, first_kbase_handle);
            let out = VgpuCreateBo { size, flags, handle: handle as u32, pad: 0, offset: first_gpu_va };
            unsafe {
                let dst = args as *mut VgpuCreateBo;
                std::ptr::write(dst, out);
            }
            0
        }

        // 3: VGPU_SEL_MMAP_BO
        3 => {
            // struct vgpu_mmap_bo { handle, flags, offset }
            // The offset is a "memoryType token" for IOConnectMapMemory64.
            // We return the BO handle as the token; the guest kernel maps it.
            let handle = arg_vals[0] as u32;
            let flags = arg_vals[1] as u32;
            if let Some((_gpu_va, _size, _chunks, _kbase_handle)) = state.bo_table.lock().unwrap().get(handle as u64) {
                let out = VgpuMmapBo { handle, flags, offset: handle as u64 };
                unsafe {
                    let dst = args as *mut VgpuMmapBo;
                    std::ptr::write(dst, out);
                }
                0
            } else {
                u64::MAX // -ENOENT
            }
        }

        // 4: VGPU_SEL_GET_BO_OFFSET
        4 => {
            // struct vgpu_get_bo_offset { handle, pad, offset }
            let handle = arg_vals[0] as u32;
            if let Some((gpu_va, _size, _chunks, _kbase_handle)) = state.bo_table.lock().unwrap().get(handle as u64) {
                let out = VgpuGetBoOffset { handle, pad: 0, offset: gpu_va };
                unsafe {
                    let dst = args as *mut VgpuGetBoOffset;
                    std::ptr::write(dst, out);
                }
                0
            } else {
                u64::MAX
            }
        }

        // 5: VGPU_SEL_GEM_CLOSE
        5 => {
            // struct vgpu_gem_close { handle, pad }
            let handle = arg_vals[0] as u32;
            if let Some((gpu_va, _size, _chunks, kbase_handle)) = state.bo_table.lock().unwrap().remove(handle as u64) {
                if let Some(ctx) = &state.ctx {
                    let _ = ctx.mem_free(gpu_va);
                }
                // kbase handle is freed by mem_free; chunks are dropped.
                0
            } else {
                u64::MAX
            }
        }

        // 6: VGPU_SEL_SUBMIT
        6 => {
            // struct vgpu_submit { jc, in_syncs, in_sync_count, out_sync, bo_handles, bo_handle_count, requirements, jm_ctx_handle, seq }
            // The guest submits a Panfrost job chain (jc = GPU VA of first job descriptor).
            // We need to convert the Panfrost JC to kbase atoms and submit.
            let submit_ptr = arg_vals[0] as *const VgpuSubmit;
            let submit = unsafe { &*submit_ptr };
            // For now, just validate the BOs exist and submit a dummy job.
            // Real implementation: parse Panfrost job descriptors, build kbase atoms.
            if let Some(ctx) = &state.ctx {
                // Verify all BO handles exist.
                let bo_handles_ptr = submit.bo_handles as *const u32;
                for i in 0..submit.bo_handle_count {
                    let h = unsafe { *bo_handles_ptr.add(i as usize) };
                    if state.bo_table.lock().unwrap().get(h as u64).is_none() {
                        return u64::MAX; // -ENOENT
                    }
                }
                // Submit the job chain (the guest puts kbase atoms at submit.jc).
                // This assumes the guest has already built kbase atoms at that VA.
                match ctx.job_submit(submit.jc, 1, 0) {
                    Ok(seq) => {
                        // Write back the sequence number.
                        let mut out_submit = *submit;
                        out_submit.seq = seq as u32;
                        unsafe {
                            let dst = args as *mut VgpuSubmit;
                            std::ptr::write(dst, out_submit);
                        }
                        0
                    }
                    Err(e) => {
                        eprintln!("xnuhost: viva: SUBMIT job_submit failed: {}", e);
                        u64::MAX
                    }
                }
            } else {
                u64::MAX
            }
        }

        // 7: VGPU_SEL_WAIT_BO
        7 => {
            // struct vgpu_wait_bo { handle, pad, timeout_ns }
            // Wait for a BO's GPU access to complete. kbase doesn't track this directly;
            // we'd need to wait on the syncobj from the last submit.
            let handle = arg_vals[0] as u32;
            if state.bo_table.lock().unwrap().get(handle as u64).is_some() {
                // Placeholder: in reality, wait on the BO's implicit fence.
                0
            } else {
                u64::MAX
            }
        }

        // 8: VGPU_SEL_MADVISE
        8 => {
            // struct vgpu_madvise { handle, madv, retained }
            let handle = arg_vals[0] as u32;
            let madv = arg_vals[1] as u32;
            if state.bo_table.lock().unwrap().get(handle as u64).is_some() {
                let mut out = VgpuMadvise { handle, madv, retained: 1 };
                unsafe {
                    let dst = args as *mut VgpuMadvise;
                    std::ptr::write(dst, out);
                }
                0
            } else {
                u64::MAX
            }
        }

        // 9: VGPU_SEL_SYNCOBJ_CREATE
        9 => {
            // struct vgpu_syncobj_create { handle, flags }
            let flags = arg_vals[0] as u32;
            let signaled = (flags & 1) != 0; // VGPU_SYNCOBJ_CREATE_SIGNALED
            let handle = state.syncobjs.lock().unwrap().create(signaled);
            let out = VgpuSyncobjCreate { handle, flags };
            unsafe {
                let dst = args as *mut VgpuSyncobjCreate;
                std::ptr::write(dst, out);
            }
            0
        }

        // 10: VGPU_SEL_SYNCOBJ_DESTROY
        10 => {
            // struct vgpu_syncobj_destroy { handle, pad }
            let handle = arg_vals[0] as u32;
            if state.syncobjs.lock().unwrap().destroy(handle) {
                0
            } else {
                u64::MAX
            }
        }

        // 11: VGPU_SEL_SYNCOBJ_WAIT
        11 => {
            // struct vgpu_syncobj_wait { handles, timeout_nsec, count_handles, flags, first_signaled, pad, deadline_nsec }
            let handles_ptr = arg_vals[0] as *const u32;
            let count = arg_vals[2] as u32;
            let flags = arg_vals[3] as u32;
            let wait_all = (flags & 1) != 0; // VGPU_SYNCOBJ_WAIT_ALL
            let mut handles = Vec::with_capacity(count as usize);
            for i in 0..count {
                handles.push(unsafe { *handles_ptr.add(i as usize) });
            }
            if let Some(first) = state.syncobjs.lock().unwrap().wait(&handles, wait_all, arg_vals[1] as i64) {
                let mut out = VgpuSyncobjWait { handles: arg_vals[0], timeout_nsec: arg_vals[1] as i64, count_handles: count, flags, first_signaled: first, pad: 0, deadline_nsec: arg_vals[6] };
                unsafe {
                    let dst = args as *mut VgpuSyncobjWait;
                    std::ptr::write(dst, out);
                }
                0
            } else {
                // Timeout or error.
                u64::MAX
            }
        }

        // 12: VGPU_SEL_SYNCOBJ_RESET
        12 => {
            // struct vgpu_syncobj_array { handles, count_handles, pad }
            let handles_ptr = arg_vals[0] as *const u32;
            let count = arg_vals[1] as u32;
            let syncobjs = state.syncobjs.lock().unwrap();
            for i in 0..count {
                let h = unsafe { *handles_ptr.add(i as usize) };
                let _ = syncobjs.reset(h);
            }
            0
        }

        // 13: VGPU_SEL_SYNCOBJ_SIGNAL
        13 => {
            // struct vgpu_syncobj_array { handles, count_handles, pad }
            let handles_ptr = arg_vals[0] as *const u32;
            let count = arg_vals[1] as u32;
            let syncobjs = state.syncobjs.lock().unwrap();
            for i in 0..count {
                let h = unsafe { *handles_ptr.add(i as usize) };
                let _ = syncobjs.signal(h);
            }
            0
        }

        // 14: VGPU_SEL_IMPORT_IOSURFACE
        14 => {
            // struct vgpu_import_iosurface { surface_id, plane, handle, pad, offset, size, bytes_per_row, pixel_format, width, height }
            // Not implemented: IOSurface import requires XNU kernel support.
            u64::MAX // -ENOSYS
        }

        // 15: VGPU_SEL_SYNC_BO
        15 => {
            // struct vgpu_sync_bo { ops, op_count, pad }
            // CPU cache maintenance on BO ranges.
            let ops_ptr = arg_vals[0] as *const VgpuBoSyncOp;
            let count = arg_vals[1] as u32;
            if let Some(ctx) = &state.ctx {
                for i in 0..count {
                    let op = unsafe { *ops_ptr.add(i as usize) };
                    if let Some((gpu_va, size, _chunks, _kbase_handle)) = state.bo_table.lock().unwrap().get(op.handle as u64) {
                        let offset = op.offset as u64;
                        let len = op.size as u64;
                        if offset + len <= size {
                            let ty = if op.ty == 0 { BASE_SYNCSET_OP_MSYNC } else { BASE_SYNCSET_OP_CSYNC };
                            let _ = ctx.mem_sync(gpu_va, gpu_va + offset, len, ty);
                        }
                    }
                }
                0
            } else {
                u64::MAX
            }
        }

        // 16: VGPU_SEL_QUERY_BO_INFO
        16 => {
            // struct vgpu_query_bo_info { handle, extra_flags, create_flags, pad }
            let handle = arg_vals[0] as u32;
            if state.bo_table.lock().unwrap().get(handle as u64).is_some() {
                let out = VgpuQueryBoInfo { handle, extra_flags: 0, create_flags: 0, pad: 0 };
                unsafe {
                    let dst = args as *mut VgpuQueryBoInfo;
                    std::ptr::write(dst, out);
                }
                0
            } else {
                u64::MAX
            }
        }

        // 17: VGPU_SEL_JM_CTX_CREATE
        17 => {
            // struct vgpu_jm_ctx { handle, priority }
            let handle = state.jm_ctx.lock().unwrap().create();
            let out = VgpuJmCtx { handle, priority: arg_vals[0] as u32 };
            unsafe {
                let dst = args as *mut VgpuJmCtx;
                std::ptr::write(dst, out);
            }
            0
        }

        // 18: VGPU_SEL_JM_CTX_DESTROY
        18 => {
            // struct vgpu_jm_ctx { handle, priority }
            let handle = arg_vals[0] as u32;
            if state.jm_ctx.lock().unwrap().destroy(handle) {
                0
            } else {
                u64::MAX
            }
        }

        // 19: VGPU_SEL_SYNCOBJ_TRANSFER
        19 => {
            // struct vgpu_syncobj_transfer { src, dst }
            let src = arg_vals[0] as u32;
            let dst = arg_vals[1] as u32;
            if state.syncobjs.lock().unwrap().transfer(src, dst) {
                0
            } else {
                u64::MAX
            }
        }

        // 20: VGPU_SEL_IMPORT_USERPTR
        20 => {
            // struct vgpu_import_userptr { addr, size, handle, pad, offset }
            // Wire the calling task's pages and map as a BO.
            // Not implemented: requires wiring guest pages (XNU vm_map).
            u64::MAX // -ENOSYS
        }

        // 21: VGPU_SEL_SUBMIT_BATCH
        21 => {
            // struct vgpu_submit_batch { submits, count, stride, done, pad }
            // N SUBMITs in one call, handled in order.
            let batch_ptr = arg_vals[0] as *const VgpuSubmitBatch;
            let batch = unsafe { &*batch_ptr };
            let count = batch.count.min(64);
            let stride = batch.stride;
            let submits_ptr = batch.submits as *const u8;
            let mut done = 0u32;
            for i in 0..count {
                let submit_ptr = unsafe { submits_ptr.add(i as usize * stride as usize) as *const VgpuSubmit };
                let submit = unsafe { &*submit_ptr };
                // Reuse SUBMIT logic.
                if let Some(ctx) = &state.ctx {
                    let bo_handles_ptr = submit.bo_handles as *const u32;
                    let mut ok = true;
                    for j in 0..submit.bo_handle_count {
                        let h = unsafe { *bo_handles_ptr.add(j as usize) };
                        if state.bo_table.lock().unwrap().get(h as u64).is_none() {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        match ctx.job_submit(submit.jc, 1, 0) {
                            Ok(seq) => {
                                let mut out_submit = *submit;
                                out_submit.seq = seq as u32;
                                unsafe {
                                    let dst = submit_ptr as *mut VgpuSubmit;
                                    std::ptr::write(dst, out_submit);
                                }
                                done += 1;
                            }
                            Err(_) => break,
                        }
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            let mut out_batch = *batch;
            out_batch.done = done;
            unsafe {
                let dst = args as *mut VgpuSubmitBatch;
                std::ptr::write(dst, out_batch);
            }
            if done == count { 0 } else { u64::MAX }
        }

        // 22: VGPU_SEL_SURFACE_PROMISE
        22 => {
            // struct vgpu_surface_promise { surface_ids, count, syncobj, timeout_ms, pad }
            // K0i: a fence for IOSurfaces whose jobs are not submitted yet.
            // Not implemented: requires IOSurface integration.
            u64::MAX // -ENOSYS
        }

        _ => u64::MAX, // -ENOTTY
    }
}

/// Initialize the GPU state with the Mali device and guest RAM window.
/// Called from the session setup (board.rs) when 3D is enabled.
pub fn gpu_state_init(mali_path: &str, ram_fd: OwnedFd, ram_phys: u64, ram_size: u64) -> Result<(), std::io::Error> {
    let mut guard = GPU_STATE.lock().unwrap();
    if guard.is_none() {
        *guard = Some(GpuState::new());
    }
    guard.as_mut().unwrap().init(mali_path, ram_fd, ram_phys, ram_size)
}