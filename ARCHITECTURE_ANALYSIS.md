# ROCm Architecture Deep Dive

**Analysis Date:** 2025-11-12
**Repository:** ROCm (Radeon Open Compute Platform)
**Purpose:** Comprehensive architectural analysis and component diagram

---

## Executive Summary

ROCm (Radeon Open Compute) is AMD's open-source GPU computing platform designed for high-performance computing (HPC), artificial intelligence (AI), machine learning (ML), and scientific computing. It provides a complete software stack from low-level hardware drivers to high-level framework integration.

### Key Characteristics:
- **Modular Architecture:** Clear separation across 6 layers (Hardware → OS → Runtime → Compiler → Libraries → Frameworks)
- **Monorepo Consolidation:** Core components organized in `rocm-systems` and `rocm-libraries`
- **Portability Focus:** HIP provides CUDA-compatible API for cross-platform development
- **Open Source:** MIT licensed with transparent development
- **Comprehensive Tooling:** Full suite of profilers, debuggers, and system management tools

---

## Complete Architecture Diagram

```
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                           FRAMEWORK & APPLICATION LAYER                                ┃
┃  ┌────────────┐  ┌──────────────┐  ┌────────────┐  ┌───────────┐  ┌──────────────┐   ┃
┃  │  PyTorch   │  │  TensorFlow  │  │    JAX     │  │  ONNX-RT  │  │ Custom Apps  │   ┃
┃  └──────┬─────┘  └──────┬───────┘  └─────┬──────┘  └─────┬─────┘  └──────┬───────┘   ┃
┃         │                │                 │               │               │           ┃
┗━━━━━━━━━┿━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━┿━━━━━━━━━━━┛
          │                │                 │               │               │
┏━━━━━━━━━┿━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━┿━━━━━━━━━━━┓
┃         ▼                ▼                 ▼               ▼               ▼           ┃
┃                              LIBRARIES LAYER (rocm-libraries)                          ┃
┃  ┌─────────────────────────────────────────────────────────────────────────────────┐  ┃
┃  │  ML & COMPUTER VISION                                                           │  ┃
┃  │  ┌─────────────┐ ┌──────────┐ ┌─────────┐ ┌────────────┐ ┌─────────────────┐  │  ┃
┃  │  │ Composable  │ │ MIGraphX │ │ MIOpen  │ │ MIVisionX  │ │  rocAL/rocDecode│  │  ┃
┃  │  │   Kernel    │ │ (Graph   │ │ (DNN)   │ │ (CV/ML)    │ │  rocJPEG/RPP    │  │  ┃
┃  │  └─────────────┘ └──────────┘ └─────────┘ └────────────┘ └─────────────────┘  │  ┃
┃  └─────────────────────────────────────────────────────────────────────────────────┘  ┃
┃  ┌─────────────────────────────────────────────────────────────────────────────────┐  ┃
┃  │  MATHEMATICAL LIBRARIES                                                         │  ┃
┃  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────────┐ ┌─────────┐ ┌────────┐ │  ┃
┃  │  │hipBLAS/  │ │hipBLASLt/│ │ hipFFT/  │ │ hipSOLVER/ │ │hipSPARSE│ │rocWMMA │ │  ┃
┃  │  │rocBLAS   │ │rocBLASLt │ │ rocFFT   │ │ rocSOLVER  │ │rocSPARSE│ │rocRAND │ │  ┃
┃  │  └────┬─────┘ └────┬─────┘ └────┬─────┘ └─────┬──────┘ └────┬────┘ └───┬────┘ │  ┃
┃  │       │            │             │             │             │           │      │  ┃
┃  │       └────────────┴─────────────┴─────────────┴─────────────┴───────────┘      │  ┃
┃  │                           │ (uses Tensile for GEMM)                              │  ┃
┃  └───────────────────────────┼──────────────────────────────────────────────────────┘  ┃
┃  ┌───────────────────────────┴──────────────────────────────────────────────────────┐  ┃
┃  │  PRIMITIVES & UTILITIES                                                          │  ┃
┃  │  ┌─────────┐ ┌──────────┐ ┌─────────┐ ┌───────────┐ ┌──────────────────────┐   │  ┃
┃  │  │rocPRIM  │ │rocThrust │ │ hipCUB  │ │hipTensor  │ │  rocALUTION/Tensile  │   │  ┃
┃  │  │(headers)│ │(parallel)│ │         │ │           │ │  half (precision)    │   │  ┃
┃  │  └─────────┘ └──────────┘ └─────────┘ └───────────┘ └──────────────────────┘   │  ┃
┃  └─────────────────────────────────────────────────────────────────────────────────┘  ┃
┃  ┌─────────────────────────────────────────────────────────────────────────────────┐  ┃
┃  │  COMMUNICATION LIBRARIES                                                        │  ┃
┃  │  ┌─────────────────────────────┐  ┌──────────────────────────────────────────┐ │  ┃
┃  │  │  RCCL (Multi-GPU/Node)      │  │  rocSHMEM (Intra-kernel OpenSHMEM)       │ │  ┃
┃  │  └─────────────────────────────┘  └──────────────────────────────────────────┘ │  ┃
┃  └─────────────────────────────────────────────────────────────────────────────────┘  ┃
┃                                       │ (all call into)                                ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                                        │
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                                       ▼                                                ┃
┃                    TOOLS LAYER (rocm-systems - monitoring/debugging)                  ┃
┃  ┌──────────────────────────────────┐  ┌──────────────────────────────────────────┐  ┃
┃  │  SYSTEM MANAGEMENT               │  │  PERFORMANCE PROFILING & ANALYSIS        │  ┃
┃  │  ┌─────────┐  ┌──────────────┐   │  │  ┌────────────┐  ┌────────────────────┐ │  ┃
┃  │  │AMD SMI  │  │  rocminfo    │   │  │  │ROCProfiler │  │ROCm Compute        │ │  ┃
┃  │  │(CLI)    │  │  (system)    │   │  │  │(HIP app)   │  │Profiler (kernel)   │ │  ┃
┃  │  └─────────┘  └──────────────┘   │  │  └────────────┘  └────────────────────┘ │  ┃
┃  │  ┌─────────┐  ┌──────────────┐   │  │  ┌────────────┐  ┌────────────────────┐ │  ┃
┃  │  │ROCm SMI │  │     RDC      │   │  │  │ ROCTracer  │  │ROCm Systems        │ │  ┃
┃  │  │Library  │  │  (cluster)   │   │  │  │(API trace) │  │Profiler (CPU/GPU)  │ │  ┃
┃  │  └─────────┘  └──────────────┘   │  │  └────────────┘  └────────────────────┘ │  ┃
┃  │  ┌────────────────────────────┐  │  │  ┌───────────────────────────────────┐  │  ┃
┃  │  │ ROCm Validation Suite      │  │  │  │ ROCm Bandwidth Test              │  │  ┃
┃  │  └────────────────────────────┘  │  │  └───────────────────────────────────┘  │  ┃
┃  └──────────────────────────────────┘  └──────────────────────────────────────────┘  ┃
┃  ┌─────────────────────────────────────────────────────────────────────────────────┐  ┃
┃  │  DEVELOPMENT TOOLS                                                              │  ┃
┃  │  ┌─────────┐  ┌─────────────┐  ┌─────────┐  ┌───────────────┐  ┌──────────┐   │  ┃
┃  │  │ HIPIFY  │  │  ROCgdb     │  │rocdbgapi│  │rocr_debug_agent│ │rocm-cmake│   │  ┃
┃  │  │(CUDA→HIP│  │  (debugger) │  │(dbg lib)│  │(wavefront dbg)│  │          │   │  ┃
┃  │  └─────────┘  └─────────────┘  └─────────┘  └───────────────┘  └──────────┘   │  ┃
┃  └─────────────────────────────────────────────────────────────────────────────────┘  ┃
┃                           │ (instruments & monitors)                                   ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                            │
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                           ▼                                                            ┃
┃                      COMPILER LAYER (llvm-project)                                     ┃
┃  ┌─────────────────────────────────────────────────────────────────────────────────┐  ┃
┃  │  ┌──────────────┐        ┌────────────────────────────────────────────────────┐ │  ┃
┃  │  │    HIPCC     │───────▶│         LLVM / Clang (amdclang)                    │ │  ┃
┃  │  │ (HIP driver) │        │  ┌──────────────┐  ┌──────────────────────────┐   │ │  ┃
┃  │  └──────────────┘        │  │  Clang       │  │  AMDGPU Backend          │   │ │  ┃
┃  │                          │  │  Frontend    │─▶│  (Code Generation)       │   │ │  ┃
┃  │  ┌──────────────┐        │  └──────────────┘  └──────────┬───────────────┘   │ │  ┃
┃  │  │ FLANG        │────────┤                               │                   │ │  ┃
┃  │  │ (Fortran)    │        │                               ▼                   │ │  ┃
┃  │  └──────────────┘        │  ┌───────────────────────────────────────────┐   │ │  ┃
┃  │                          │  │  ISA Generation (CDNA/RDNA Architecture)  │   │ │  ┃
┃  │  ┌──────────────┐        │  │  - MI300/MI250/MI100 Compute Units        │   │ │  ┃
┃  │  │ AOMP         │────────┤  └───────────────────────────────────────────┘   │ │  ┃
┃  │  │ (OpenMP)     │        └────────────────────────────────────────────────────┘ │  ┃
┃  │  └──────────────┘                                                               │  ┃
┃  │  ┌──────────────────────────────────────────────────────────────────────────┐  │  ┃
┃  │  │  SPIRV-LLVM Translator (SPIR-V Intermediate Representation)             │  │  ┃
┃  │  └──────────────────────────────────────────────────────────────────────────┘  │  ┃
┃  └─────────────────────────────────────────────────────────────────────────────────┘  ┃
┃                                       │ (produces GPU code)                            ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                                        │
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                                       ▼                                                ┃
┃                   RUNTIME LAYER (rocm-systems - core runtime)                         ┃
┃  ┌─────────────────────────────────────────────────────────────────────────────────┐  ┃
┃  │  ┌──────────────────────────────────────────────────────────────────────────┐   │  ┃
┃  │  │                    HIP (Heterogeneous-Compute Interface)                 │   │  ┃
┃  │  │  ┌───────────────────┐              ┌──────────────────────────────┐     │   │  ┃
┃  │  │  │   HIP API (C++)   │              │   HIP Kernel Language       │     │   │  ┃
┃  │  │  │  - Memory Mgmt    │              │   (Device Code)             │     │   │  ┃
┃  │  │  │  - Kernel Launch  │              │   - __global__ functions    │     │   │  ┃
┃  │  │  │  - Streams/Events │              │   - Shared memory           │     │   │  ┃
┃  │  │  │  - Device Control │              │   - Thread indexing         │     │   │  ┃
┃  │  │  └─────────┬─────────┘              └──────────────────────────────┘     │   │  ┃
┃  │  └────────────┼────────────────────────────────────────────────────────────┘   │  ┃
┃  │               ▼                                                                 │  ┃
┃  │  ┌────────────────────────────────────────────────────────────────────────┐    │  ┃
┃  │  │  AMD Compute Language Runtime (CLR)                                    │    │  ┃
┃  │  │  - Unified runtime for HIP and OpenCL                                  │    │  ┃
┃  │  │  - Device/Host interface abstraction                                   │    │  ┃
┃  │  │  - Command buffers and queue management                                │    │  ┃
┃  │  └───────────────────────────┬────────────────────────────────────────────┘    │  ┃
┃  │                               ▼                                                 │  ┃
┃  │  ┌────────────────────────────────────────────────────────────────────────┐    │  ┃
┃  │  │  ROCr Runtime (HSA Runtime)                                            │    │  ┃
┃  │  │  ┌──────────────────┐  ┌────────────────┐  ┌───────────────────────┐  │    │  ┃
┃  │  │  │ Agent Management │  │ Queue Mgmt     │  │ Memory Management     │  │    │  ┃
┃  │  │  │ (CPU/GPU agents) │  │ (AQL packets)  │  │ (fine/coarse grain)   │  │    │  ┃
┃  │  │  └──────────────────┘  └────────────────┘  └───────────────────────┘  │    │  ┃
┃  │  │  ┌──────────────────────────────────────────────────────────────────┐  │    │  ┃
┃  │  │  │ Signal & Synchronization (HSA signals for async operations)      │  │    │  ┃
┃  │  │  └──────────────────────────────────────────────────────────────────┘  │    │  ┃
┃  │  └───────────────────────────┬────────────────────────────────────────────┘    │  ┃
┃  └────────────────────────────────┼─────────────────────────────────────────────────┘  ┃
┃  ┌────────────────────────────────┼─────────────────────────────────────────────────┐  ┃
┃  │  OpenCL Runtime                │                                                 │  ┃
┃  │  (Alternative API) ────────────┘                                                 │  ┃
┃  └──────────────────────────────────────────────────────────────────────────────────┘  ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                                        │
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                                       ▼                                                ┃
┃                      OPERATING SYSTEM LAYER                                           ┃
┃  ┌─────────────────────────────────────────────────────────────────────────────────┐  ┃
┃  │  ┌──────────────┐ ┌──────────────┐ ┌─────────┐ ┌──────────┐ ┌───────────────┐  │  ┃
┃  │  │   Ubuntu     │ │   RHEL       │ │  SLES   │ │  Debian  │ │  Rocky Linux  │  │  ┃
┃  │  └──────────────┘ └──────────────┘ └─────────┘ └──────────┘ └───────────────┘  │  ┃
┃  │  ┌──────────────┐ ┌──────────────┐                                              │  ┃
┃  │  │ Oracle Linux │ │   Windows    │                                              │  ┃
┃  │  └──────────────┘ └──────────────┘                                              │  ┃
┃  └─────────────────────────────────────────────────────────────────────────────────┘  ┃
┃                                       │                                                ┃
┃                                       ▼                                                ┃
┃  ┌─────────────────────────────────────────────────────────────────────────────────┐  ┃
┃  │              ROCK Kernel Driver (Radeon Open Compute Kernel)                    │  ┃
┃  │  - GPU device initialization and control                                        │  ┃
┃  │  - Memory management (VRAM allocation, page tables)                             │  ┃
┃  │  - Command submission and scheduling                                            │  ┃
┃  │  - DMA engine control                                                           │  ┃
┃  │  - GPU interrupt handling                                                       │  ┃
┃  └─────────────────────────────────────────────────────────────────────────────────┘  ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
                                        │
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┿━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃                                       ▼                                                ┃
┃                        HARDWARE LAYER (AMD GPU Accelerators)                          ┃
┃  ┌─────────────────────────────────────────────────────────────────────────────────┐  ┃
┃  │  AMD INSTINCT (CDNA Architecture - Data Center)                                 │  ┃
┃  │  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────────────────┐  │  ┃
┃  │  │  MI300 / MI300X  │  │  MI250 / MI250X  │  │        MI100                 │  │  ┃
┃  │  │  ┌────────────┐  │  │  ┌────────────┐  │  │  ┌────────────┐             │  │  ┃
┃  │  │  │ 6-8 XCDs   │  │  │  │ 120 CUs    │  │  │  │ 120 CUs    │             │  │  ┃
┃  │  │  │ 40 CUs/XCD │  │  │  │ 8GB HBM2e  │  │  │  │ 32GB HBM2  │             │  │  ┃
┃  │  │  │ 192GB HBM3 │  │  │  │ 128GB mem  │  │  │  │ 1.2TB/s BW │             │  │  ┃
┃  │  │  │ 5.3TB/s BW │  │  │  │ 3.2TB/s BW │  │  │  └────────────┘             │  │  ┃
┃  │  │  └────────────┘  │  │  └────────────┘  │  │                              │  │  ┃
┃  │  └──────────────────┘  └──────────────────┘  └──────────────────────────────┘  │  ┃
┃  │                                                                                  │  ┃
┃  │  AMD RADEON PRO (RDNA Architecture - Professional/Gaming)                       │  ┃
┃  │  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────────────────┐  │  ┃
┃  │  │  W7000 Series    │  │  W6000 Series    │  │   Vega Series (Legacy)       │  │  ┃
┃  │  │  (RDNA 4)        │  │  (RDNA 3/2)      │  │   MI50 / MI60                │  │  ┃
┃  │  └──────────────────┘  └──────────────────┘  └──────────────────────────────┘  │  ┃
┃  │                                                                                  │  ┃
┃  │  GPU COMPONENTS (per GPU):                                                      │  ┃
┃  │  ┌───────────────────┐ ┌──────────────┐ ┌────────────┐ ┌──────────────────┐   │  ┃
┃  │  │ Compute Units     │ │ L1 Cache     │ │ L2 Cache   │ │ HBM Memory       │   │  ┃
┃  │  │ (Wave64/Wave32)   │ │ (32-96KB/CU) │ │ (4-8MB)    │ │ (High Bandwidth) │   │  ┃
┃  │  └───────────────────┘ └──────────────┘ └────────────┘ └──────────────────┘   │  ┃
┃  │  ┌───────────────────┐ ┌──────────────────────────────────────────────────┐   │  ┃
┃  │  │ Matrix Cores      │ │ DMA Engines (Data Transfer)                      │   │  ┃
┃  │  │ (AI/ML Ops)       │ │                                                  │   │  ┃
┃  │  └───────────────────┘ └──────────────────────────────────────────────────┘   │  ┃
┃  └─────────────────────────────────────────────────────────────────────────────────┘  ┃
┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛
```

---

## Data Flow Example: PyTorch Training on MI300 GPU

```
User Application (PyTorch)
      │
      ├─▶ Import torch, load model
      │
      ▼
PyTorch Framework
      │
      ├─▶ Calls rocBLAS for matrix multiply
      ├─▶ Calls MIOpen for convolution
      ├─▶ Calls RCCL for multi-GPU communication
      │
      ▼
HIP Runtime (CLR)
      │
      ├─▶ hipMalloc() allocates GPU memory
      ├─▶ hipMemcpy() transfers data
      ├─▶ hipLaunchKernel() queues GPU work
      │
      ▼
ROCr Runtime
      │
      ├─▶ Creates AQL packets (kernel dispatch)
      ├─▶ Writes to hardware queue
      ├─▶ Signals GPU via MMIO
      │
      ▼
ROCK Kernel Driver
      │
      ├─▶ Programs GPU command processor
      ├─▶ Sets up page tables for memory access
      ├─▶ Handles GPU interrupts on completion
      │
      ▼
MI300 Hardware
      │
      ├─▶ Fetch kernel from instruction cache
      ├─▶ Schedule wavefronts on Compute Units
      ├─▶ Execute operations on Matrix Cores
      ├─▶ Read/Write HBM memory at 5.3TB/s
      └─▶ Signal completion back to driver
```

---

## Development Workflow

```
1. Write Code:           user_app.hip (HIP C++ code)
                                │
2. Translate (optional): HIPIFY (CUDA → HIP)
                                │
3. Compile:              hipcc user_app.hip
                                │
                         ┌──────┴──────┐
4. Frontend:       Clang parses C++/HIP syntax
                                │
5. Optimization:   LLVM optimization passes
                                │
6. Code Gen:       AMDGPU backend generates ISA
                                │
7. Binary:         GPU executable (.co, .hsaco)
                                │
8. Load & Run:     HIP Runtime loads kernel
                                │
9. Execute:        ROCr dispatches to GPU hardware
                                │
10. Debug:         ROCgdb + rocr_debug_agent
                                │
11. Profile:       ROCProfiler collects metrics
                                │
12. Optimize:      Analyze with ROCm Compute Profiler
```

---

## Repository Structure

This is a **manifest repository** that coordinates multiple component repositories:

```
/home/user/ROCm/
├── CMakeLists.txt           # Root build configuration
├── README.md                # Project overview
├── default.xml              # Git manifest (40+ repos)
├── docs/                    # Complete documentation
│   ├── what-is-rocm.rst    # Component overview
│   ├── conceptual/         # Architecture docs
│   ├── how-to/             # User guides
│   └── reference/          # API reference
└── tools/
    ├── autotag/            # Release automation
    └── rocm-build/         # Build utilities
```

### Key Component Repositories:

1. **rocm-systems** (Monorepo)
   - HIP Runtime
   - ROCr Runtime (HSA)
   - ROCProfiler, ROCTracer
   - ROCgdb, rocdbgapi
   - System management tools

2. **rocm-libraries** (Monorepo)
   - Mathematical libraries (BLAS, FFT, SPARSE, SOLVER)
   - ML libraries (MIOpen, MIGraphX, Composable Kernel)
   - Computer vision (MIVisionX, rocAL, rocDecode)
   - Communication (RCCL, rocSHMEM)
   - Primitives (rocPRIM, rocThrust, hipCUB)

3. **llvm-project**
   - LLVM/Clang compiler
   - AMDGPU backend
   - FLANG (Fortran)
   - SPIRV-LLVM translator

4. **ROCK-Kernel-Driver**
   - GPU kernel driver
   - Memory management
   - Command submission

---

## Architectural Layers Deep Dive

### Layer 1: Hardware (AMD GPU Accelerators)

**CDNA Architecture (Data Center):**
- **MI300/MI300X**: Latest generation with 6-8 XCDs, 192GB HBM3, 5.3TB/s bandwidth
- **MI250/MI250X**: Dual-die design, 120 CUs per die, 128GB total memory
- **MI100**: Single-die, 120 CUs, 32GB HBM2

**RDNA Architecture (Professional/Gaming):**
- W7000 Series (RDNA 4)
- W6000 Series (RDNA 3/2)
- Legacy Vega series

**GPU Components:**
- Compute Units (CUs): Wave64/Wave32 execution model
- Matrix Cores: Specialized for AI/ML matrix operations
- L1 Cache: 32-96KB per CU
- L2 Cache: 4-8MB shared
- HBM Memory: High-bandwidth memory with multi-TB/s throughput
- DMA Engines: Direct memory access for efficient data transfer

### Layer 2: Operating System & Kernel Driver

**Supported OS:**
- Linux: Ubuntu, Debian, RHEL, SLES, Rocky Linux, Oracle Linux
- Windows: Via HIP SDK (limited support)

**ROCK Kernel Driver:**
- GPU device initialization and control
- VRAM allocation and page table management
- Command submission and hardware scheduling
- DMA engine programming
- Interrupt handling and completion notifications
- Power management and clock control

### Layer 3: Runtime (rocm-systems)

**HIP (Heterogeneous-Compute Interface for Portability):**
- Primary GPU programming API (C++)
- CUDA-compatible syntax for easy porting
- Memory management: `hipMalloc()`, `hipMemcpy()`, `hipFree()`
- Kernel execution: `hipLaunchKernel()`, `__global__` functions
- Stream and event management for async operations
- Device properties and control

**AMD Compute Language Runtime (CLR):**
- Unified runtime for HIP and OpenCL
- Abstracts device/host interface
- Command buffer management
- Queue scheduling

**ROCr Runtime (HSA Runtime):**
- Low-level runtime based on HSA (Heterogeneous System Architecture)
- Agent management (CPU/GPU as HSA agents)
- Queue management using AQL (Architected Queuing Language) packets
- Memory management (fine-grained/coarse-grained, system/device)
- Signal-based synchronization for async operations

### Layer 4: Compiler (llvm-project)

**HIPCC Compiler Driver:**
- Front-end for HIP compilation
- Invokes Clang with appropriate flags
- Handles both host and device code compilation

**LLVM/Clang:**
- Clang frontend parses C++/HIP syntax
- LLVM IR generation and optimization
- AMDGPU backend for code generation
- ISA generation for CDNA/RDNA architectures
- Supports MI300, MI250, MI100, and Radeon GPUs

**Additional Compilers:**
- **FLANG**: Fortran compiler targeting LLVM
- **AOMP**: OpenMP offloading support
- **SPIRV-LLVM Translator**: SPIR-V support for Vulkan/OpenCL interop

### Layer 5: Libraries (rocm-libraries)

**Mathematical Libraries:**
- **rocBLAS/hipBLAS**: BLAS Level 1/2/3 operations
- **rocBLASLt/hipBLASLt**: Advanced GEMM operations
- **rocFFT/hipFFT**: 1D/2D/3D Fast Fourier Transforms
- **rocSOLVER/hipSOLVER**: LAPACK linear algebra routines
- **rocSPARSE/hipSPARSE**: Sparse matrix operations
- **rocRAND**: Random number generation
- **rocWMMA**: Wave Matrix Multiply-Accumulate
- **Tensile**: Auto-tuning GEMM library (backend for rocBLAS)

**ML & Computer Vision:**
- **Composable Kernel**: Performance-critical ML kernel programming
- **MIGraphX**: Graph inference engine for ONNX/TensorFlow models
- **MIOpen**: Deep learning primitives (convolution, pooling, normalization)
- **MIVisionX**: Computer vision and ML inference toolkit
- **rocAL**: Data augmentation library for ML training
- **rocDecode/rocJPEG**: Hardware-accelerated video/image decoding
- **RPP**: Performance primitives for image/video processing

**Primitives & Utilities:**
- **rocPRIM**: Header-only parallel primitives (sort, scan, reduce)
- **rocThrust**: High-level parallel algorithms
- **hipCUB**: CUB wrapper for HIP
- **hipTensor**: Tensor contraction operations
- **rocALUTION**: Sparse iterative solvers
- **half**: IEEE half-precision (FP16) library

**Communication:**
- **RCCL**: Multi-GPU/multi-node collective communication (AllReduce, Broadcast, etc.)
- **rocSHMEM**: OpenSHMEM implementation for intra-kernel networking

### Layer 6: Tools (rocm-systems)

**System Management:**
- **AMD SMI**: Command-line GPU monitoring and control
- **rocminfo**: System topology and capability reporting
- **ROCm Data Center Tool (RDC)**: Cluster-wide GPU administration
- **ROCm SMI Library**: C/Python library for programmatic GPU control
- **ROCm Validation Suite**: Hardware stress testing and validation

**Performance Profiling:**
- **ROCProfiler**: HIP application profiling with hardware counters
- **ROCProfiler-SDK**: Profiling toolkit for custom instrumentation
- **ROCm Compute Profiler**: Kernel-level performance analysis
- **ROCm Systems Profiler**: System-wide CPU/GPU tracing (Chrome Tracing format)
- **ROCTracer**: Runtime API call interception and tracing
- **ROCm Bandwidth Test**: Memory bandwidth characterization

**Development Tools:**
- **HIPIFY**: Automated CUDA-to-HIP code translation
- **ROCgdb**: GDB-based source-level GPU debugger
- **rocdbgapi**: Debugger API library for tool integration
- **rocr_debug_agent**: Low-level wavefront debugging
- **rocm-cmake**: CMake modules for ROCm projects

### Layer 7: Frameworks (External Integration)

ROCm integrates with major AI/ML frameworks:
- **PyTorch**: Native ROCm support via torch.cuda → torch.hip
- **TensorFlow**: ROCm backend for tensor operations
- **JAX**: XLA compiler with ROCm support
- **ONNX Runtime**: ONNX model inference on AMD GPUs

---

## Key Architectural Patterns

### 1. Monorepo Consolidation

Recent architectural evolution moved from many small repos to monorepos:
- **rocm-systems**: All runtime, profiling, and debugging components
- **rocm-libraries**: All mathematical and ML libraries

Benefits:
- Simplified dependency management
- Atomic cross-component changes
- Easier version coordination
- Reduced build complexity

### 2. Portability Strategy

**HIP as CUDA Alternative:**
- Provides nearly identical API to CUDA
- Same programming model (__global__, __device__, __host__)
- HIPIFY tool translates existing CUDA code
- Same code runs on AMD and NVIDIA GPUs (via HIP on CUDA backend)

**Benefits:**
- Easy migration from CUDA
- Vendor-neutral codebase
- Future-proof applications

### 3. HSA Foundation

**Heterogeneous System Architecture (HSA):**
- Industry standard for CPU/GPU integration
- ROCr Runtime built on HSA Runtime API
- AQL (Architected Queuing Language) for standardized dispatch
- Shared virtual memory between CPU and GPU
- Coherent memory access patterns

### 4. LLVM-Based Compilation

**Advantages:**
- Mature, well-tested compiler infrastructure
- Full C++17/20 support
- Advanced optimization passes
- Easy integration with other LLVM-based tools
- Open-source and extensible

### 5. Layered Testing & Validation

Multiple validation layers ensure reliability:
- **Unit Tests**: Per-library testing
- **Integration Tests**: Cross-library workflows
- **Performance Tests**: Bandwidth, throughput, latency
- **Validation Suite**: Hardware stress testing
- **Framework Tests**: End-to-end ML workflows

---

## Performance Optimization Strategy

### 1. Tensile Auto-Tuning

- Benchmark-driven GEMM kernel generation
- Exhaustive search of kernel configurations
- Platform-specific optimization
- Used by rocBLAS for optimal performance

### 2. Composable Kernel

- Template-based kernel programming
- Compile-time optimization
- Fused operations for reduced memory traffic
- Used by MIOpen for DNN primitives

### 3. Memory Hierarchy Optimization

**Memory Types:**
- **Global Memory (HBM)**: 5.3TB/s bandwidth on MI300
- **L2 Cache**: 4-8MB shared across all CUs
- **L1 Cache**: 32-96KB per CU
- **LDS (Shared Memory)**: 64KB per CU
- **Registers**: 256KB per CU

**Optimization Techniques:**
- Coalesced memory access patterns
- Shared memory blocking for reuse
- Register tiling for compute intensity
- Asynchronous memory copy (DMA)

### 4. Multi-GPU Scaling

**RCCL Collective Communication:**
- Optimized AllReduce, Broadcast, ReduceScatter
- InfiniBand and RoCE support
- GPU-direct RDMA for low latency
- Topology-aware algorithms

---

## Build System

### CMake-Based Configuration

**Root Build:**
- CMake 3.18+ required
- FetchContent for dependency management
- Component-based build options
- Cross-compilation support

**Dependency Management:**
- `Dependencies.cmake` handles external deps
- rocm-cmake provides common utilities
- Automatic version detection

### Documentation Generation

**Sphinx + MyST:**
- Markdown and reStructuredText support
- rocm-docs-core theming
- Breathe + Doxygen for API docs
- Read the Docs hosting
- Multi-version documentation

---

## Linux Filesystem Hierarchy (FHS)

ROCm follows standard Linux FHS:

```
/opt/rocm-<version>/
├── bin/                    # Public executables
├── lib/                    # Shared libraries
│   ├── cmake/             # CMake config files
│   └── <component>/       # Component-specific libs
├── libexec/               # Internal executables
├── include/               # Public headers
│   └── <component>/       # Component headers
└── share/
    ├── html/              # HTML documentation
    ├── man/               # Man pages
    ├── doc/               # License/README
    └── <component>/       # Component data/samples
```

**Benefits:**
- Standard Linux conventions
- Easy package management
- Clear public vs private APIs
- Multi-version installation support

---

## Security & Isolation

**GPU Isolation:**
- Containerization support (Docker, Kubernetes)
- cgroups for resource limits
- Per-process GPU memory isolation
- SR-IOV for GPU virtualization
- MIG-like partitioning (future)

**Memory Protection:**
- Process address space isolation
- GPU page table per process
- Memory access violation detection
- Secure memory allocation

---

## Performance Characteristics

### MI300X Specifications

| Metric | Value |
|--------|-------|
| Compute Units | 304 (8 XCDs × 38 CUs) |
| Peak FP64 | 163.4 TFLOPS |
| Peak FP32 | 326.7 TFLOPS |
| Peak FP16/BF16 | 653.4 TFLOPS |
| Peak INT8 | 1.3 POPS |
| Memory | 192GB HBM3 |
| Memory Bandwidth | 5.3 TB/s |
| Interconnect | Infinity Fabric 3rd Gen |
| TDP | 750W |

### MI250X Specifications

| Metric | Value |
|--------|-------|
| Compute Units | 220 (2 GCDs × 110 CUs) |
| Peak FP64 | 95.7 TFLOPS |
| Peak FP32 | 191.5 TFLOPS |
| Peak FP16/BF16 | 383 TFLOPS |
| Memory | 128GB HBM2e |
| Memory Bandwidth | 3.2 TB/s |
| Interconnect | Infinity Fabric 2nd Gen |
| TDP | 560W |

---

## Use Cases

### High-Performance Computing (HPC)

- Computational fluid dynamics (CFD)
- Weather/climate modeling
- Molecular dynamics
- Quantum chemistry
- Computational electromagnetics

**Key Libraries:** rocBLAS, rocFFT, rocSOLVER, rocSPARSE

### Machine Learning & AI

- Deep learning training (ResNet, BERT, GPT)
- Inference deployment
- Computer vision (object detection, segmentation)
- Natural language processing
- Recommender systems

**Key Libraries:** MIOpen, MIGraphX, rocBLAS, RCCL

### Data Analytics

- Graph analytics
- Financial modeling
- Risk analysis
- Data mining
- Statistical computing

**Key Libraries:** rocPRIM, rocThrust, rocSPARSE

### Media & Entertainment

- Video transcoding
- Image processing
- Ray tracing
- Visual effects rendering

**Key Libraries:** rocDecode, rocJPEG, rocAL, MIVisionX

---

## Future Directions

Based on architectural analysis:

1. **Enhanced Multi-GPU Support**: Improved RCCL algorithms, better topology awareness
2. **Advanced Memory Management**: Unified memory improvements, automatic data movement
3. **Compiler Optimizations**: Better code generation, auto-vectorization
4. **Framework Integration**: Tighter integration with PyTorch 2.x, JAX
5. **Hardware Support**: Next-gen CDNA and RDNA architectures
6. **Developer Tools**: Enhanced profiling, better debugger integration
7. **Containerization**: Improved Docker/Kubernetes support

---

## Conclusion

ROCm represents a comprehensive, production-ready GPU computing platform with:

- **Complete Stack**: Hardware to frameworks, all components included
- **Open Source**: Transparent development, community contributions
- **Performance**: Competitive with CUDA on AMD hardware
- **Portability**: HIP enables vendor-neutral code
- **Tooling**: Professional-grade profiling, debugging, and monitoring
- **Ecosystem**: Growing support in major ML frameworks

The modular, layered architecture enables flexibility while maintaining performance, making ROCm suitable for both research and production workloads in HPC and AI domains.

---

**Generated by:** Claude AI (Anthropic)
**Analysis Date:** 2025-11-12
**ROCm Version Context:** 7.x series
