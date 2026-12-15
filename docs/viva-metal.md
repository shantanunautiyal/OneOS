# Metal on the Mali (MediaTek) host: the viva path

Owner: gta9 (Galaxy Tab A9, SM-X115, MT8781V/CA, Mali-G57 MC2). Status: the host side is being written; the guest
side does not exist yet. Nothing in this file has run on a phone with a 3D device published.

## Why there is no Metal yet

`oneios-gpu: the host offers no 3D (features 0x100000000): display only` is accurate: nothing publishes a Metal
accelerator. The Adreno path (`gpu/OneiOSAdreno.cpp`, NativeAdreno over `droidvm_virtgpu_call`) needs Turnip, which
speaks the msm/KGSL protocol; this host has no KGSL. The A56's path needs an amdgpu render node. Mali needs its own
driver stack, and under xnuhost it cannot be the native one: the guest kernel is a user-space process, so it can
neither map the Mali's registers (`0x13000000`) nor touch the PMIC.

## The stack

```
iOS process: Metal
  -> VivaMTLDriver.bundle            viva-gpu: Metal front end + Mesa Panfrost (Valhall), built for iOS 16 arm64
     -> libdrm-xnu + vgpu            one selector per drm_panfrost_* / drm_syncobj_* ioctl
        -> VivaGPUAccelerator        the guest's own IOKit service (to write), client type 'vgpu'
           -> hostcall gpu_viva      xh_vector::gpu_viva(cpu, selector, &args)   (xnuhost-abi)
              -> gpu3d_kbase          xnuhost: the 26 selectors on the stock mali_kbase /dev/mali0
                 -> mali0            the Tab A9's r54p1 JM driver (enumerate/features/submit proven 2026-12-14)
```

`uapi/viva_gpu_uapi.h` (viva-gpu and open-mapple's `mapple_gpu_mali` ship the same header, both 26 selectors) is the
contract. Its semantics are Linux's `DRM_PANFROST_*`, so Mesa's Panfrost needs no driver-specific logic.

## The two sides

**Guest** (`kernel/patches/oneios-hosted/gpu/OneiOSViva.cpp`, not yet written). An `IOAcceleratorES` subclass named
`VivaGPUAccelerator` with `MetalPluginName = VivaMTLDriver`, and a user client of type `0x76677075` that forwards each
selector to `hosted_vector->gpu_viva`. Every pointer in the UAPI structures is a kernel (window) address, which the
host reads directly, so no copy is needed for the argument structures themselves.

**Host** (`runtime/xnuhost/src/gpu3d_kbase.rs`). The muscle: a kbase context per connection, a BO table, sync objects,
job submission, and the VA range `[32 MiB, 4 GiB)` the UAPI promises.

## BO memory: the part that decides whether this works at all

The native driver allocates BOs in the kernel and maps them into the caller. Hosted, the host's pages are not the
guest's, so the default is inverted:

1. the guest allocates the BO's pages in its own VM (wired) and keeps them;
2. it hands the host the pages (a kernel VA is a host address; guest RAM is the host process's memfd);
3. the host makes a udmabuf over those pages and imports it with `KBASE_IOCTL_MEM_IMPORT`, taking the GPU VA back;
4. `MMAP_BO` on the guest side is then a no-op: the pages it already has are the BO.

No copy and no `SYNC_BO` work in the common case — the same dma-buf trick `drm2kgsl` uses for KGSL. The fallback,
where `/dev/udmabuf` is missing or refuses (the Tab A9's kernel must be checked: `ls -l /dev/udmabuf`), is a host
kbase BO with the guest's bytes copied on `SYNC_BO`; correct, but a 8.8 MB frame costs two copies a frame.

## What to look for on a boot

- `oneios-gpu: DRM capset ... context type ...` is the Adreno/A56 chooser and does not apply to this path.
- Guest: `oneios-viva: VivaGPUAccelerator published (Mali-G57 MC2, 4 KiB pages)` and, per selector,
  `oneios-viva: GET_VERSION 1.2 gpu_id 0x90930010`.
- Host: `xnuhost I gpu: viva: kbase context, uAPI 11.x` and `viva: BO 7 imported, 512 KiB at 0x04000000`.
- iOS: the Metal device exists once `VivaMTLDriver.bundle` is in `/System/Library/Extensions` (the image's GPU addon,
  `0031-gpu-addon-mount.patch`), and a draw shows as `viva: submit seq N, 1 atom, JS0 4 KiB`.

## Reference implementations

- `Nik300/viva-gpu` — the userspace half we build; `vgpu/vgpu_oneios.c` is this port's back end.
- `open-mapple/mapple_gpu_mali` — the maintained fork: same UAPI, newer front end, and `driver/tests/` (`passbench`,
  `surftest`, `compute`, `ca`) plus `ios/vctl.m`, which run on the phone without SpringBoard.
- `open-mapple/xnu_kernel_mediatek_common` `iokit/Kernel/arm/MappleGPU.cpp` — the native Valhall job manager for
  MT6781 (same GPU family). Not usable hosted (real MMIO and PMIC writes), but the register-level reference.
