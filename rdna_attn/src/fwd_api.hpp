// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Type-erased forward launch arguments shared by the binding, the dispatcher and the per-(dtype,
// backend) instantiation units.
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

#include "rdna_attn/types.hpp"

namespace rdna_attn {

enum class DType { F16, BF16 };

// K/V stager of the main table. Names (python): direct, prefetch, transpose, transpose_pf, transpose_sp.
//   Direct       DirectLds                 V Row in LDS (strided per-lane B reads)
//   Prefetch     DirectLdsRegPrefetch      Direct + next block staged in registers
//   Transpose    TransposeLds              V transposed in LDS (Col): contiguous ds_load_b128 B reads
//   TransposePf  TransposeLdsRegPrefetch   Transpose + next block staged in registers
//   TransposeSp  TransposeLdsSplit         Transpose, split-phase: K(j+1) loaded during P·V(j), V(j) during S(j)
//                                          (gfx11 WMMA, D = 128, 128x64, one stage only; opt-in)
enum class StagerId : int { Direct = 0, Prefetch = 1, Transpose = 2, TransposePf = 3, TransposeSp = 4 };
inline constexpr int kNumStagerIds = 5;
inline constexpr const char* kStagerNames[kNumStagerIds] = {"direct", "prefetch", "transpose", "transpose_pf",
                                                            "transpose_sp"};

// Resources of one instantiated kernel, from hipFuncGetAttributes (-1 = not available). See FwdArgs::query.
struct KernelResources {
  int vgprs = -1;          // registers per thread (numRegs; on gfx11 the VGPR count, allocation-rounded)
  int scratch_bytes = -1;  // private (scratch) bytes per lane: > 0 means the kernel spills
  int max_threads = -1;    // maxThreadsPerBlock
};

struct FwdArgs {
  const void* q;
  const void* k;
  const void* v;
  void* o;
  float* lse;
  int64_t q_batch, q_head, k_batch, k_head, v_batch, v_head, o_batch, o_head;  // element strides
  int q_row, k_row, v_row, o_row;
  int batch, seqlen_q, seqlen_k, h_q, h_k, d;
  float scale_log2;
  // Workgroup dispatch order: -1 auto (default), 0 = legacy q-block-fastest order (baseline), G > 0 = head
  // groups of G query heads. See decode_workgroup() in fwd_kernel.hpp.
  int wg_order = kWgOrderAuto;
#if RDNA_ATTN_LAZY_STATS
  unsigned long long* lazy_stats = nullptr;  // FwdParams::lazy_stats (debug counter builds only)
#endif
  // compile-time knobs, matched against the instantiation table
  bool causal;
  int stager;  // StagerId
  int stages;
  int block_m;  // Br
  int block_n;  // Bc
  // Resource query instead of a launch: fwd_dispatch() fills *query for the matching table entry and launches nothing
  // (rdna_attn.ext().kernel_resources, tests/test_resources.py). nullptr (default): a normal launch.
  KernelResources* query = nullptr;
};

#ifndef RDNA_ATTN_TARGET_FAMILY
#error "RDNA_ATTN_TARGET_FAMILY must be defined by the build (11, 12 or 0), see rdna_attn/__init__.py"
#endif

// Target family this module was built for (11 = gfx11, 12 = gfx12, 0 = other) and whether its table
// contains the WMMA backend. Header-only: every translation unit of a build sees the same macro.
constexpr int built_target_family() { return RDNA_ATTN_TARGET_FAMILY; }
constexpr bool built_with_wmma() { return RDNA_ATTN_TARGET_FAMILY == 11 || RDNA_ATTN_TARGET_FAMILY == 12; }

// Returns false if (d, block_m, block_n, stages, causal, stager) is not instantiated.
// mma: 0 = simt, 1 = wmma (the build target's WMMA policy). Requires mma == 0 || built_with_wmma().
bool fwd_dispatch(DType dtype, int mma, const FwdArgs& a, hipStream_t stream);

// All instantiated (d, block_m, block_n, stages, causal, stager) tuples (same for every dtype and
// backend, except transpose_sp: WMMA backend only).
struct FwdConfigKey {
  int d, block_m, block_n, stages;
  bool causal;
  int stager;
};
std::vector<FwdConfigKey> fwd_configs();

}  // namespace rdna_attn
