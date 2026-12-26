"""Offline five-case panels. Run with Python, NumPy and PyYAML on the controller."""

import csv
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from open_science.ascendc import contract as c

COMBOS = np.array(list(itertools.combinations(range(20), 5)))
SIZES = dict(
    bool=1, uint8=1, int8=1, float16=2, bfloat16=2, int16=2, float32=4, int32=4, int64=8
)


def size(shape, dtype):
    if shape is None or dtype is None:
        return 0
    if isinstance(dtype, list):
        return sum(size(s, d) for s, d in zip(shape, dtype, strict=True))
    return math.prod(shape) * SIZES[dtype]


def scaled(values):
    x = np.log1p(np.array(values, dtype=float))
    return (x - x.min()) / max(float(np.ptp(x)), 1e-10)


def modes(row):
    a = row["attrs"] or {}
    out = {
        k: str(v)
        for k, v in a.items()
        if isinstance(v, (str, bool))
        or k
        in {
            "rotaryMode",
            "sparse_mode",
            "split_item",
            "idx_type",
            "axis",
            "round_mode",
            "dst_type",
            "output_dtype",
            "run_mode",
            "padding_mode",
            "quant_type",
            "numLayers",
            "activation",
            "program_pattern",
        }
    }
    if "dim" in a:
        rank = len(row["input_shape"][0])
        out["axis_class"] = "last" if a["dim"] % rank == rank - 1 else "other"
    if row["operator"] == "Exp":
        ln = math.log(a["base"]) if a["base"] > 0 else 1
        out["affine"] = str(
            (np.float32(a["scale"] * ln) == 1, np.float32(a["shift"] * ln) == 0)
        )
    return tuple(sorted(out.items()))


def choose(rows, tasks):
    shapes = [r["input_shape"][0] for r in rows]
    primary = [r["dtype"][0] for r in rows]
    align = [s[-1] * SIZES[d] % 32 == 0 for s, d in zip(shapes, primary)]
    volume = [
        sum(size(s, d) for s, d in zip(r["input_shape"], r["dtype"], strict=True))
        for r in rows
    ]
    times = [t["baseline_perf_us"] or 0 for t in tasks]
    anchors = all(v > 0 for v in times)
    scale = times if anchors else volume
    signature = [str(r["dtype"]) for r in rows]
    paths = [modes(r) for r in rows]
    attrs = [json.dumps(r["attrs"], sort_keys=True) for r in rows]
    # Pairwise distance for K-medoids, using normalized log sizes.
    distance = np.zeros((20, 20))
    for vals, w in [
        (volume, 2),
        ([math.prod(s) for s in shapes], 1),
        ([s[-1] for s in shapes], 1),
        (scale, 2 if anchors else 0),
        ([t["t_hw_us"] or 0 for t in tasks], 0.5),
    ]:
        x = scaled(vals)
        distance += w * abs(x[:, None] - x)
    for vals, w in [
        (primary, 2),
        (signature, 1),
        (paths, 1.5),
        (align, 1),
        ([len(s) for s in shapes], 0.6),
        (attrs, 0.5),
        ([str(r["value_range"]) for r in rows], 0.3),
    ]:
        x = np.array(list(map(str, vals)))
        distance += w * (x[:, None] != x)

    # Exhaustively search all 15,504 panels. Prioritize distinct primary types,
    # then cover alignment, low/high workload and attribute modes.
    def covered(values):
        ids = np.unique(list(map(str, values)), return_inverse=True)[1].reshape(-1)
        return 1 + (np.diff(np.sort(ids[COMBOS], axis=1), axis=1) != 0).sum(axis=1)

    x = scaled(scale)
    chosen = x[COMBOS]
    breadth = chosen.max(axis=1) - chosen.min(axis=1)
    loss = distance[COMBOS].min(axis=1).mean(axis=1)
    score = loss - 1.1 * breadth - 0.4 * covered(paths) - 0.15 * covered(signature)
    extent = np.argsort(scale, kind="stable")
    edges = (chosen.min(axis=1) <= x[extent[3]]).astype(int) + (
        chosen.max(axis=1) >= x[extent[-4]]
    )
    idx = np.lexsort((score, -covered(align), -edges, -covered(primary)))[0]
    pick = COMBOS[idx].tolist()
    near = distance[pick].argmin(axis=0)
    missing = sorted(set(primary) - {primary[i] for i in pick})
    info = dict(
        operator=rows[0]["operator"],
        cases=[rows[i]["case_id"] for i in pick],
        missing_primary_dtypes=missing,
        scale_basis="official_reference_us" if anchors else "input_bytes",
        alignment_classes=[len({align[i] for i in pick}), len(set(align))],
        dtype_signatures=[len({signature[i] for i in pick}), len(set(signature))],
        mode_signatures=[len({paths[i] for i in pick}), len(set(paths))],
    )
    detail = []
    for j, i in enumerate(pick):
        r = rows[i]
        detail.append(
            dict(
                operator=info["operator"],
                case=r["case_id"],
                primary_dtype=primary[i],
                shape=json.dumps(r["input_shape"]),
                dtype=json.dumps(r["dtype"]),
                attrs=json.dumps(r["attrs"], ensure_ascii=False),
                input_bytes=volume[i],
                first_row_32B_aligned=align[i],
                official_reference_us=times[i] or None,
                nearest_cases=[
                    rows[k]["case_id"]
                    for k in range(20)
                    if (k == i or (k not in pick and near[k] == j))
                ],
                note=r["note"],
            )
        )
    return info, detail


def main(source, out):
    queue = c.read(source)
    groups = defaultdict(list)
    for t in queue["tasks"]:
        groups[t["operator"]].append(t)
    assert len(groups) == 60
    panels = []
    details = []
    for name, tasks in groups.items():
        entry = c.entry(name)
        rows = sorted(
            yaml.safe_load((c.DATA / entry["reference"] / "cases.yaml").read_text())[
                "cases"
            ],
            key=lambda r: r["case_id"],
        )
        tasks.sort(key=lambda t: t["case"])
        assert (
            [r["case_id"] for r in rows]
            == [t["case"] for t in tasks]
            == list(range(1, 21))
        )
        assert all(r["operator"] == name for r in rows)
        panel, detail = choose(rows, tasks)
        panels.append(panel)
        details.extend(detail)
    out.mkdir(parents=True, exist_ok=True)
    c.write(
        out / "representative_cases.json",
        dict(source_digest=c.digest(queue), operators=panels, details=details),
    )
    selected = {(d["operator"], d["case"]) for d in details}
    assert len(selected) == 300
    c.write(
        out / "selected_tasks.json",
        dict(
            purpose="screening_only",
            tasks=[t for t in queue["tasks"] if (t["operator"], t["case"]) in selected],
        ),
    )

    def table(file, header, content):
        with (out / file).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(content)

    table(
        "operators.csv",
        [
            "算子",
            "用例1",
            "用例2",
            "用例3",
            "用例4",
            "用例5",
            "未覆盖的首输入类型",
            "类型组合（已选/总数）",
            "首输入行对齐类别（已选/总数）",
            "属性模式（已选/总数）",
            "规模依据",
        ],
        [
            [
                p["operator"],
                *p["cases"],
                ", ".join(p["missing_primary_dtypes"]) or "无",
                *[
                    f"{p[k][0]} / {p[k][1]} 类"
                    for k in (
                        "dtype_signatures",
                        "alignment_classes",
                        "mode_signatures",
                    )
                ],
                "官方参考时延"
                if p["scale_basis"] == "official_reference_us"
                else "输入字节数",
            ]
            for p in panels
        ],
    )
    table(
        "cases.csv",
        [
            "算子",
            "用例",
            "首输入类型",
            "输入形状",
            "输入类型",
            "属性",
            "输入总字节",
            "首输入末维字节数为32的倍数",
            "官方参考时延（微秒）",
            "对应的相近用例（含自身）",
            "官方备注",
        ],
        [list(d.values()) for d in details],
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
