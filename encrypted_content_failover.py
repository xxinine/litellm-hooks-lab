"""Prefer encrypted-content affinity, sanitizing opt-in cross-resource retries."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from litellm.exceptions import BadRequestError
from litellm.router_utils.pre_call_checks.encrypted_content_affinity_check import (
    EncryptedContentAffinityCheck,
)
from litellm.types.router import RetryPolicy

if TYPE_CHECKING:
    from litellm import Router
    from litellm.types.llms.openai import AllMessageValues
    from litellm.types.utils import CallTypes


logger = logging.getLogger(__name__)
FAILOVER_ORIGIN = "encrypted_content_failover_origin"
GPT_RETRY_POLICY = RetryPolicy(
    DefaultRetries=1,
    BadRequestErrorRetries=0,
    AuthenticationErrorRetries=0,
    ContentPolicyViolationErrorRetries=0,
    RateLimitErrorRetries=1,
    InternalServerErrorRetries=1,
    ServiceUnavailableErrorRetries=1,
    TimeoutErrorRetries=1,
)


class EncryptedContentFailoverHook(EncryptedContentAffinityCheck):
    def __init__(
        self,
        router: Router | None = None,
        model_groups: tuple[str, ...] | None = None,
        cooldown_seconds: float = 30,
    ) -> None:
        super().__init__(router=router)
        self.model_groups = model_groups
        self.cooldown_seconds = cooldown_seconds
        self._uses_proxy_router = router is None

    @staticmethod
    def _is_gpt_name(name: object) -> bool:
        return isinstance(name, str) and name.rsplit("/", 1)[-1].lower().startswith("gpt-")

    def _is_failover_enabled(self, model: object) -> bool:
        if not isinstance(model, str):
            return False
        if self.model_groups is not None:
            return model in self.model_groups
        if self._is_gpt_name(model):
            return True
        if self.router is None:
            return False
        return any(
            self._is_gpt_name(deployment["litellm_params"].get("model"))
            or self._is_gpt_name((deployment.get("model_info") or {}).get("base_model"))
            for deployment in self.router.get_model_list(model_name=model) or []
        )

    @staticmethod
    def _encryption_boundary_key(litellm_params: object) -> tuple | None:
        getter = getattr(litellm_params, "get", None)
        if not callable(getter) or not getter("api_base"):
            return None
        return (getter("api_base").rstrip("/"), getter("api_key"))

    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: list[AllMessageValues] | None,
        request_kwargs: dict | None = None,
        parent_otel_span: Any = None,
    ) -> list[dict]:
        if self._uses_proxy_router:
            from litellm.proxy import proxy_server

            self.router = proxy_server.llm_router
        if request_kwargs is None:
            request_kwargs = {}
        enabled = self._is_failover_enabled(model)
        if enabled and self.router is not None:
            self.router.model_group_retry_policy.setdefault(model, GPT_RETRY_POLICY.model_copy())
        request_input = request_kwargs.get("input")
        origin_id = self._extract_model_id_from_input(
            list(reversed(request_input)) if isinstance(request_input, list) else request_input
        )
        if not enabled or not origin_id:
            return await super().async_filter_deployments(
                model, healthy_deployments, messages, request_kwargs, parent_otel_span
            )
        metadata = request_kwargs.setdefault("litellm_metadata", {})
        metadata["encrypted_content_affinity_enabled"] = True
        metadata[FAILOVER_ORIGIN] = origin_id
        deployment = self._find_deployment_by_model_id(healthy_deployments, origin_id)
        if deployment is not None:
            request_kwargs["_encrypted_content_affinity_pinned"] = True
            return [deployment]
        peers, origin = self._find_deployments_on_same_encryption_boundary(healthy_deployments, origin_id)
        if peers:
            request_kwargs["_encrypted_content_affinity_pinned"] = True
            return peers
        candidates = [
            deployment
            for deployment in healthy_deployments
            if origin is not None
            and origin.model_name == model
            and deployment.get("model_name") == model
            and deployment["litellm_params"].get("model") == origin.litellm_params.model
        ]
        if candidates:
            request_kwargs.pop("_encrypted_content_affinity_pinned", None)
            return candidates
        raise await self._unavailable_origin_error(model, origin_id, origin, parent_otel_span)

    @staticmethod
    def _is_encrypted_item(item: object) -> bool:
        return isinstance(item, dict) and (
            item.get("type") == "reasoning"
            or "encrypted_content" in item
            or str(item.get("id", "")).startswith("encitem_")
        )

    def _item_matches_boundary(self, item: dict, boundary: tuple | None) -> bool:
        item_origin_id = self._extract_model_id_from_input([item])
        if not item_origin_id or self.router is None:
            return False
        item_origin = self.router.get_deployment(model_id=item_origin_id)
        return item_origin is not None and self._encryption_boundary_key(item_origin.litellm_params) == boundary

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, Any], call_type: CallTypes | None
    ) -> dict | None:
        metadata = kwargs.get("litellm_metadata") or {}
        origin_id = metadata.get(FAILOVER_ORIGIN)
        if not origin_id or self.router is None:
            return None
        origin = self.router.get_deployment(model_id=origin_id)
        if origin is None:
            return None
        boundary = self._encryption_boundary_key(kwargs)
        cross_resource = boundary != self._encryption_boundary_key(origin.litellm_params)
        request_input = kwargs.get("input")
        if not isinstance(request_input, list):
            return None
        sanitized = [
            item
            for item in request_input
            if not self._is_encrypted_item(item)
            or (not cross_resource and self._item_matches_boundary(item, boundary))
        ]
        if len(sanitized) == len(request_input):
            return None
        if not sanitized or kwargs.get("previous_response_id"):
            raise BadRequestError(
                message="Cross-resource failover requires explicit message/tool history without previous_response_id.",
                model=origin.model_name,
                llm_provider="azure",
            )
        modified = dict(kwargs)
        modified["input"] = deepcopy(sanitized)
        logger.warning(
            "Encrypted-content failover: model=%s origin=%s target=%s removed_items=%d",
            origin.model_name,
            origin_id,
            (metadata.get("model_info") or {}).get("id"),
            len(request_input) - len(sanitized),
        )
        return modified

    async def async_post_call_failure_deployment_hook(
        self,
        request_data: Mapping[str, object],
        exception: Exception,
        call_type: CallTypes | None,
        fallback_depth: int | None = None,
    ) -> None:
        metadata = request_data.get("litellm_metadata") or {}
        if not isinstance(metadata, dict) or not self._is_failover_enabled(metadata.get("model_group", "")):
            return
        status_code = getattr(exception, "status_code", None)
        if not isinstance(status_code, int) or not (status_code in (408, 429) or 500 <= status_code < 600):
            return
        deployment_id = (metadata.get("model_info") or {}).get("id")
        if deployment_id and self.router is not None:
            self.router.cooldown_cache.add_deployment_to_cooldown(
                model_id=deployment_id,
                original_exception=exception,
                exception_status=status_code,
                cooldown_time=self.cooldown_seconds,
            )


encrypted_content_failover_hook = EncryptedContentFailoverHook()