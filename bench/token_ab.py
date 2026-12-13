# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local worker extension for paired Prefill experiments, switched between waves."""

import torch

from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.token_ep8 import (
    TokenPrefillEP8,
)


class Shadow(FusedMoEKernelModularImpl):
    def __init__(self, sparse, baseline):
        super().__init__(sparse.prepare_finalize, sparse.fused_experts)
        self.baseline = baseline
        self.checks = self.bad = 0
        self.max_abs = 0.0
        self.repeat_bad = 0
        self.repeat_abs = 0.0

    def apply(self, **kwargs):
        before = self.prepare_finalize.hits
        actual = super().apply(**kwargs)
        if self.prepare_finalize.hits != before:
            ref = self.baseline.apply(**kwargs)
            again = self.baseline.apply(**kwargs)
            self.checks += 1
            self.bad += int((actual.view(torch.int16) != ref.view(torch.int16)).sum())
            self.max_abs = max(
                self.max_abs, float((actual.float() - ref.float()).abs().max())
            )
            self.repeat_bad += int(
                (again.view(torch.int16) != ref.view(torch.int16)).sum()
            )
            self.repeat_abs = max(
                self.repeat_abs, float((again.float() - ref.float()).abs().max())
            )
        return actual


class TokenWorker:
    def token_mode(self, mode):
        torch.accelerator.synchronize()
        if not hasattr(self, "token_variants"):
            self.token_variants = {}
            for layer in self.get_model().modules():
                kernel = getattr(
                    getattr(layer, "quant_method", None), "moe_kernel", None
                )
                if not isinstance(
                    getattr(kernel, "prepare_finalize", None), TokenPrefillEP8
                ):
                    continue
                sparse = kernel.impl
                baseline = FusedMoEKernelModularImpl(
                    MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=8),
                    sparse.fused_experts,
                )
                self.token_variants[kernel] = {
                    "baseline": baseline,
                    "token": sparse,
                    "verify": Shadow(sparse, baseline),
                }
        hits = checks = bad = 0
        max_abs = 0.0
        for kernel, variants in self.token_variants.items():
            if mode != "stats":
                kernel.impl = variants[mode]
            hits += variants["token"].prepare_finalize.hits
            shadow = variants["verify"]
            checks += shadow.checks
            bad += shadow.bad
            max_abs = max(max_abs, shadow.max_abs)
        result = dict(
            layers=len(self.token_variants),
            hits=hits,
            checks=checks,
            bad=bad,
            max_abs=max_abs,
            repeat_bad=sum(
                v["verify"].repeat_bad for v in self.token_variants.values()
            ),
            repeat_abs=max(
                (v["verify"].repeat_abs for v in self.token_variants.values()),
                default=0.0,
            ),
        )
        print("Token benchmark", mode, result, flush=True)
        return result
