"""Shared, offline loader for the reviewed AscendC knowledge base."""

import json
import re
from pathlib import Path

from .selection import PLANNING_MODULES, sections

ARCH_SECTIONS = ("transfer", "vector", "lifetime")


class Catalog:
    def __init__(self, root: Path):
        self.root = root.resolve()
        manifest = self._json("manifest.json")
        self.version = manifest["version"]
        self.modules = {}
        self.rules = {}
        for kind, group in manifest["modules"].items():
            if (
                kind not in {"contract", "method", "diagnostic"}
                or self.modules.keys() & group.keys()
            ):
                raise ValueError(f"invalid or duplicate knowledge group: {kind}")
            self.modules.update(group)
            self.rules.update(dict.fromkeys(group, kind))
        self.profiles = manifest["profiles"]
        self.diagnosis = manifest["diagnosis"]
        self.sources = self._json("sources.json")
        self.operators = self._json(manifest["operators"])

    def _path(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"missing or unsafe knowledge path: {name}")
        return path

    def _json(self, name):
        return json.loads(self._path(name).read_text(encoding="utf-8"))

    def _text(self, name):
        text = self._path(name).read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"empty knowledge entry: {name}")
        return text

    def _architecture(self, profile):
        if profile not in self.profiles:
            raise ValueError(f"unknown knowledge profile: {profile}")
        body = self._text(self.profiles[profile])
        parts = re.split(r"^### (.+)$", body, flags=re.M)
        found = dict(zip(parts[1::2], parts[2::2]))
        if len(found) != len(parts[1::2]) or not all(
            found.get(k, "").strip() for k in ARCH_SECTIONS
        ):
            raise ValueError(f"invalid architecture knowledge: {profile}")
        return {k: found[k].strip() for k in ARCH_SECTIONS}

    def validate(self, dataset=None):
        tax = self._json(self.modules["taxonomy"])
        mechanisms = tax["mechanisms"]
        routes = tax["routes"]
        if (
            not set(tax["signals"].values()) <= routes.keys()
            or {k for options in routes.values() for k in options} != mechanisms.keys()
            or any(
                set(row) != {"domain", "title", "method", "risk"}
                or not all(row.values())
                for row in mechanisms.values()
            )
        ):
            raise ValueError("inconsistent optimization taxonomy")
        for path in [*self.modules.values(), self.diagnosis]:
            self._text(path)
        for profile in self.profiles:
            self._architecture(profile)
        for row in self._json("hardware/architecture-index.json").values():
            self._architecture(row["profile"])
        if (
            not (PLANNING_MODULES | {"sdk-check"} | self.sources.keys())
            <= self.modules.keys()
        ):
            raise ValueError("knowledge manifest is incomplete")
        for name, row in self.operators.items():
            topics = row["topics"]
            if (
                not topics
                or len(set(topics)) != len(topics)
                or any(
                    not self.modules.get(k, "").startswith("algorithm/") for k in topics
                )
                or not row["check"].strip()
                or not re.fullmatch(
                    r"official-tasks/data/level[0-9]+/[a-zA-Z0-9_]+/desc[.]md",
                    row["reference"],
                )
            ):
                raise ValueError(f"invalid knowledge route: {name}")
        if dataset is not None:
            tasks = json.loads((dataset / "operators.json").read_text())["operators"]
            expected = {t["operator"]: t["reference"] + "/desc.md" for t in tasks}
            actual = {name: row["reference"] for name, row in self.operators.items()}
            if actual != expected or not all(
                (dataset / ref).is_file() for ref in expected.values()
            ):
                raise ValueError("operator knowledge does not match task snapshot")
        for key, ref in self.sources.items():
            if not (
                ref.get("edition")
                and ref.get("topic")
                and ref.get("url", "").startswith("https://")
            ):
                raise ValueError(f"invalid knowledge reference: {key}")
        return dict(
            version=self.version,
            modules=len(self.modules),
            operators=len(self.operators),
            topics=len({t for r in self.operators.values() for t in r["topics"]}),
            profiles=list(self.profiles),
        )

    def route(self, operator):
        row = self.operators.get(operator)
        if row is None:
            return dict(operator=operator, mode="source", topics=[])
        return dict(operator=operator, mode="reviewed", **row)

    def planning(self, source, profile, operator=None):
        route = self.route(operator)
        names = [*sections(source, route["topics"]), "cost-model"]
        return dict(
            version=self.version,
            profile=profile,
            route=route,
            rules={key: self.rules[key] for key in names},
            core={
                key: self._json(self.modules[key])
                if key == "taxonomy"
                else self._text(self.modules[key])
                for key in names
            },
            architecture=self._architecture(profile),
            references={key: self.sources[key] for key in names if key in self.sources},
        )

    def implementation(self, profile, *, repair=False, operator=None, source=""):
        if profile not in self.profiles:
            raise ValueError(f"unknown knowledge profile: {profile}")
        names = [
            *sections(source, self.route(operator)["topics"]),
            "cost-model",
            "sdk-check",
        ]
        paths = [*(self.modules[name] for name in names), self.profiles[profile]]
        if repair:
            paths.append(self.diagnosis)
        return [str(self._path(path)) for path in paths]
