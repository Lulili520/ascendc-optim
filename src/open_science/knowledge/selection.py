"""Select curated operator topics, supplemented by concrete API evidence."""

import re

_BASE = (
    "transfer",
    "vector",
    "lifetime",
    "tiling",
    "abi",
    "compatibility",
    "numerics",
    "bottleneck",
    "contention",
    "taxonomy",
)
_SIGNALS = {
    "queue": r"\b(?:TQue\w*|TBuf\w*|InitBuffer|EnQue|DeQue|TPipe)\b",
    "prefix-scan": r"\b(?:Cum(?:Sum|Prod|Max|Min)|PrefixScan|Scan)\w*\s*[<(]",
    "reduction": r"\b(?:WholeReduce|BlockReduce|Reduce|ArgMax|ArgMin)\w*\s*[<(]",
    "norm-softmax": r"\b(?:Softmax|(?:Layer|Rms|Group|Batch|Instance)Norm)\w*\s*[<(]",
    "window-pooling": r"\b(?:MaxPool|AvgPool|Pooling)\w*\s*[<(]",
    "cube": r"\b(?:Matmul\w*|Mmad\w*|IterateAll|Gemm\w*)\s*[<(]",
    "quantization": r"\b(?:AscendQuant|AscendDequant|DynamicQuant|Quantize)\w*\s*[<(]",
    "layout": r"\b(?:Transpose|TransDataTo\w+|TransDataFrom\w+)\s*[<(]",
    "sorting": r"\b(?:TopK|Sort|Sort32|MrgSort)\s*[<(]",
    "convolution": r"\b(?:Conv[123]d|Conv2DBackprop\w*)\s*[<(]",
    "elementwise": r"\b(?:Exp|Silu|Gelu|Swish|Add|Mul)\s*[<(]",
    "indexing": r"\b(?:Gather|Scatter)\w*\s*[<(]",
}
PLANNING_MODULES = frozenset(_BASE) | _SIGNALS.keys() | {"residency", "cost-model"}
_NON_CODE = re.compile(
    r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
)


def sections(source, topics=()):
    code = _NON_CODE.sub(" ", source)
    names = [*_BASE, *topics]
    for name, pattern in _SIGNALS.items():
        # A helper call like Gather within a scan does not define its task.
        if topics and name not in ("queue", "cube"):
            continue
        if re.search(pattern, code, re.I):
            names.append(name)
    if not topics and re.search(r"\bfor\s*\(", code):
        if re.search(r"\bcarry\w*\s*[-+*/]?=", code, re.I):
            names.append("prefix-scan")
        # An address expression such as base += coord * strides[i] is not a dot product.
        if re.search(
            r"\b(?:acc\w*|sum\w*|dot\w*)\s*\+=\s*\w+\[[^;]+?\]\s*\*\s*\w+\[", code, re.I
        ):
            names.append("cube")
    if "norm-softmax" in names:
        names.append("reduction")
    if set(names).intersection(
        {"reduction", "window-pooling", "cube", "attention", "fusion", "kv-cache"}
    ):
        names.append("residency")
    return list(dict.fromkeys(names))
