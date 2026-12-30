#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare measured medians using the run's frozen effect policy."""

from __future__ import annotations

import math
from decimal import Decimal


PRESET = ((15, 20), (50, 10), (math.inf, 5))
CUSTOM = ("max_regression_percent", "case_limits", "requirements")

MEASUREMENT_KEYS = (
    "samples_per_variant",
    "statistic",
    "measurement",
    "warmup",
    "cache",
)


def classify_case(case_id, baseline_us, candidate_us, *, standard, review=None):
    base, current = Decimal(str(baseline_us)), Decimal(str(candidate_us))
    limit = 0
    if standard.get("mode", "strict") == "tolerant":
        if standard.get("tolerance", "preset") == "preset":
            limit = next(percent for end, percent in PRESET if base < end)
        else:
            # A free-form contract can replace all numeric caps. If only
            # some IDs have exceptions, the rest remain protected.
            default = None if standard.get("requirements") else 0
            limit = standard.get("case_limits", {}).get(
                case_id, standard.get("max_regression_percent", default)
            )
    allowed = None if limit is None else base * Decimal(str(limit)) / 100
    status = _verdict(review, ("noise", "confirmed", "pending"))
    if status == "noise":
        label = "noise"
    elif status == "pending":
        label = "pending"
    elif current < base:
        label = "improvement"
    elif current == base:
        label = "unchanged"
    elif allowed is None:
        label = "custom"
    elif current <= base + allowed:
        label = "within_tolerance"
    else:
        label = "regression" if status == "confirmed" else "pending"
    return dict(
        case_id=case_id,
        baseline_total_us=baseline_us,
        candidate_total_us=candidate_us,
        speedup=baseline_us / candidate_us,
        delta_us=float(current - base),
        delta_percent=float((current - base) * 100 / base),
        threshold_percent=limit,
        threshold_value=None if allowed is None else float(allowed),
        classification=label,
        reason=(review or {}).get("reason", ""),
    )


def _verdict(item, choices):
    if item is None:
        return None
    reason = item.get("reason") if isinstance(item, dict) else None
    if (
        not isinstance(reason, str)
        or not reason.strip()
        or item.get("status") not in choices
    ):
        raise ValueError(f"review needs status in {choices} and a reason")
    return item["status"]
