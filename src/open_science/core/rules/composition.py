"""Component validation and run fingerprints over the public component contract."""

import re

from open_science import __version__
from open_science.core.contracts import (
    DERIVATION_VERSION,
    CostStage,
    ResourceUsage,
    digest,
)
from open_science.core.extension_registry import (
    check_extension_compatibility,
    extension_schema,
)
from open_science.core.protocols.components import (
    BaseComponent,
    BaseInitializer,
    BaseSearchOperationHandler,
    ComponentSet,
    DefaultInitializer,
)
from open_science.core.schemas.common import Contract


def versions() -> dict[str, str]:
    """The versions whose behaviour a run's facts depend on."""
    return {
        "framework": __version__,
        "experiment_workflow": "6",
        "search_workflow": "8",
        "derivation": DERIVATION_VERSION,
    }


def _validate_initializer(initializer: BaseInitializer) -> None:
    """Allow auto-replay only for the known zero-cost default initializer.

    A mid-call crash leaves a started journal receipt without usage. Replaying a
    custom initializer could pay twice while only one outcome is ledgered, and a
    declared zero bound cannot prove that a custom procedure did not spend. The
    built-in default is contractually pure/zero-cost, so it alone may be
    replay-safe; custom initializers must set ``replay_safe=False``.
    """
    # Exact type: a subclass can inherit the default's zero bound and
    # replay_safe flag while overriding initialize() to spend.
    default_replay = (
        type(initializer) is DefaultInitializer
        and initializer.usage_bound == ResourceUsage(operation_units=0)
        and initializer.token_usage_bounded
    )
    if initializer.replay_safe and not default_replay:
        raise ValueError(
            "custom initializers must set replay_safe=False; only the zero-cost "
            "DefaultInitializer is auto-replayable"
        )


def resolve_initializer(components: ComponentSet) -> BaseInitializer:
    """Explicit host override, then the method-owned getter, then the default.

    The getter must be pure and deterministic because the controller resolves it
    for fingerprinting and audit as well as for invocation.
    """
    if components.initializer is not None:
        initializer = components.initializer
    else:
        selected = components.evolve.initializer()
        if selected is None:
            initializer = DefaultInitializer(components.evolve)
        elif not isinstance(selected, BaseInitializer):
            raise TypeError("evolve.initializer() must return a BaseInitializer")
        else:
            initializer = selected
    if not isinstance(initializer, BaseInitializer):
        raise TypeError("initializer must be a BaseInitializer")
    _validate_initializer(initializer)
    return initializer


def validate_components(components: ComponentSet) -> None:
    resolve_initializer(components)
    check_extension_compatibility(
        components.idea.output_extensions,
        components.execution.input_extensions,
        components.execution.required_extensions,
    )
    operation_handlers(components)
    state_schema = components.evolve.algorithm_state_schema()
    if state_schema is not None:
        method, version, model = state_schema
        if (
            not isinstance(method, str)
            or not method
            or not isinstance(version, int)
            or version < 1
            or not isinstance(model, type)
            or not issubclass(model, Contract)
        ):
            raise ValueError("invalid Module 3 algorithm state schema")


def operation_handlers(
    components: ComponentSet,
) -> dict[str, BaseSearchOperationHandler]:
    """Validate action registries across modules without global mutable state."""
    handlers: dict[str, BaseSearchOperationHandler] = {}
    for module in (components.idea, components.execution, components.evolve):
        _collect_handlers(handlers, module)
    return handlers


def operation_handler_owners(components: ComponentSet) -> dict[str, CostStage]:
    """Map a registered handler to the module charged for its execution."""
    modules: tuple[tuple[CostStage, BaseComponent], ...] = (
        ("idea", components.idea),
        ("execution", components.execution),
        ("evolve", components.evolve),
    )
    owners: dict[str, CostStage] = {}
    for stage, module in modules:
        for handler in module.operation_handlers():
            _validate_handler(handler, duplicate=handler.kind in owners)
            owners[handler.kind] = stage
    return owners


def _collect_handlers(
    handlers: dict[str, BaseSearchOperationHandler], module: BaseComponent
) -> None:
    for handler in module.operation_handlers():
        _validate_handler(handler, duplicate=handler.kind in handlers)
        handlers[handler.kind] = handler


def _validate_handler(handler: BaseSearchOperationHandler, *, duplicate: bool) -> None:
    if not isinstance(handler, BaseSearchOperationHandler):
        raise TypeError(
            "search operation handler must extend BaseSearchOperationHandler"
        )
    if (
        not isinstance(handler.kind, str)
        or re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)+", handler.kind)
        is None
        or duplicate
        or not str(handler.version).isdigit()
        or not isinstance(handler.parameter_model, type)
        or not issubclass(handler.parameter_model, Contract)
        or not isinstance(handler.result_model, type)
        or not issubclass(handler.result_model, Contract)
    ):
        raise ValueError("invalid or duplicate custom search operation handler")


def _digest_payload(
    components: ComponentSet, task_type: str, *, include_initializer: bool
) -> dict[str, object]:
    selected = (
        components.idea,
        components.execution,
        components.evolve,
        components.registry.evaluator(task_type),
    )
    payload: dict[str, object] = {
        "versions": versions(),
        "task_spec": components.registry.get(task_type).model_dump(mode="json"),
        "components": [c.describe().model_dump(mode="json") for c in selected],
    }
    handlers = operation_handlers(components)
    if handlers:
        owners = operation_handler_owners(components)
        payload["search_operations"] = {
            kind: {
                "owner": owners[kind],
                "component": handler.describe().model_dump(mode="json"),
                "parameters": extension_schema(handler.parameter_model),
                "result": extension_schema(handler.result_model),
            }
            for kind, handler in sorted(handlers.items())
        }
    state_schema = components.evolve.algorithm_state_schema()
    if state_schema is not None:
        method, version, model = state_schema
        payload["algorithm_state"] = {
            "method": method,
            "version": version,
            "schema": extension_schema(model),
        }
    payload["workflow"] = {
        "controller": components.workflow.name,
        "version": components.workflow.controller.version,
        "settings_digest": components.workflow.config_digest,
    }
    if include_initializer:
        payload["initializer"] = (
            resolve_initializer(components).describe().model_dump(mode="json")
        )
    return payload


def component_digest(components: ComponentSet, task_type: str) -> str:
    """Fingerprint only the components and task spec this run actually uses.

    Registrar-wide contents (other task types, other evaluators) do not change
    the semantics of a run, so they must not invalidate its manifest.
    """
    return digest(_digest_payload(components, task_type, include_initializer=True))


def legacy_component_digest(components: ComponentSet, task_type: str) -> str:
    """Pre-initializer fingerprint for runs created by old code.

    Manifests from before the initialization lifecycle have no ``initializer``
    entry. They remain inspectable/resumable by reconciling against this exact
    legacy payload; current runs always use :func:`component_digest`.
    """
    return digest(_digest_payload(components, task_type, include_initializer=False))
