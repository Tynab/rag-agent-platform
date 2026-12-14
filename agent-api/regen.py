"""
regen.py — Clarifier Regen Loop (tách khỏi app._run_workflow_task — L10)
========================================================================

Sau khi pipeline chính hoàn tất, Clarifier §10 đề xuất danh sách role cần re-generate.
Mỗi vòng (tối đa CLARIFIER_REGEN_LOOPS):

    1. plan_regen(): role được đề xuất + MỌI role phụ thuộc BẮC CẦU của chúng (theo
       AgentConfig.depends_on) — chỉ role thuộc _REGEN_ELIGIBLE_ROLES và đã có output —
       theo THỨ TỰ PIPELINE (WORKFLOW_STEPS), không theo thứ tự Clarifier liệt kê (M11).
       Role phụ thuộc KHÔNG được regen (tester, ...) được đánh dấu stale_steps: output của
       chúng dựa trên input cũ.
    2. Re-run từng role (run_single_step(..., return_result=True)). Thành công → thay
       output, gỡ khỏi failed_steps / stale_steps, trích xuất lại artifact. Thất bại →
       giữ output cũ và đánh dấu stale (input của nó đã đổi).
    3. Re-run Clarifier với output mới; §10 rỗng → dừng sớm.

Mọi phụ thuộc của app (run_single_step, parser, extract artifacts, persist, cờ hủy) được
truyền vào qua RegenDeps tại thời điểm gọi → test vá app_mod.* vẫn có hiệu lực.
Tín hiệu dừng (resilience.WorkflowInterrupted) được ném tiếp cho runner của app.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agents import AGENTS, WORKFLOW_STEPS
from parsers import _REGEN_ELIGIBLE_ROLES
from resilience import StepResult, WorkflowInterrupted

logger = logging.getLogger("agent-api.regen")


def dependents_closure(roles: set[str] | list[str]) -> set[str]:
    """Tập *roles* + mọi role phụ thuộc bắc cầu vào chúng (AgentConfig.depends_on)."""
    closure = set(roles)
    changed = True
    while changed:
        changed = False
        for role in WORKFLOW_STEPS:
            if role not in closure and any(dep in closure for dep in AGENTS[role].depends_on):
                closure.add(role)
                changed = True
    return closure


def plan_regen(requested: list[str], have_output: set[str] | dict[str, Any]) -> tuple[list[str], list[str]]:
    """(role cần chạy lại theo thứ tự pipeline, role phụ thuộc bị stale).

    - Role được đề xuất luôn chạy (đã qua lọc _REGEN_ELIGIBLE_ROLES của parser).
    - Role phụ thuộc bắc cầu chạy lại nếu thuộc _REGEN_ELIGIBLE_ROLES và đã có output.
    - Role phụ thuộc còn lại (đã có output, trừ clarifier — luôn chạy lại) → stale.
    """
    requested_set = {r for r in requested if r in AGENTS and r != "clarifier"}
    closure = dependents_closure(requested_set)
    to_run = [
        r for r in WORKFLOW_STEPS
        if r != "clarifier" and (
            r in requested_set or (r in closure and r in _REGEN_ELIGIBLE_ROLES and r in have_output)
        )
    ]
    stale = [
        r for r in WORKFLOW_STEPS
        if r in closure and r not in to_run and r != "clarifier" and r in have_output
    ]
    return to_run, stale


def coerce_result(role: str, value: Any) -> StepResult:
    """Chuẩn hóa giá trị trả về của run_single_step (StepResult hoặc chuỗi kiểu cũ)."""
    if isinstance(value, StepResult):
        return value
    text = str(value)
    if text.startswith("[LỖI"):
        return StepResult(role, False, text, text.splitlines()[0][:300] if text else "step failed")
    return StepResult(role, True, text)


@dataclass
class RegenDeps:
    """Phụ thuộc của vòng regen — app truyền vào lúc gọi."""

    run_single_step: Callable[..., Any]
    parse_regen_list: Callable[[str], list[str]]
    extract_artifacts: Callable[[str, str, str], Any]
    persist: Callable[[Any], None]
    cancel_requested: Callable[[], bool]
    mark_running: Callable[[], None]
    artifact_roles: frozenset[str]
    loops: int
    step_kwargs: dict[str, Any]


def _add_unique(items: list[str], role: str) -> None:
    if role not in items:
        items.append(role)


def _remove(items: list[str], role: str) -> None:
    while role in items:
        items.remove(role)


def run_regen_loop(record: Any, node_errors: dict[str, str], deps: RegenDeps) -> None:
    """Chạy Clarifier Regen Loop trên *record* (WorkflowRecord của app) — xem docstring module.

    *node_errors*: role → lỗi của node (app dùng để tóm tắt record.error); role regen thành
    công được gỡ khỏi đây. Cập nhật record.step_outputs / failed_steps / stale_steps /
    step_metrics / step_errors / artifacts / current_step và persist sau mỗi bước.
    """
    live: dict[str, str] = dict(record.step_outputs)
    workflow_id = record.workflow_id

    def _step(role: str) -> StepResult:
        record.current_step = role
        deps.persist(record)
        value = deps.run_single_step(
            role=role,
            prev_outputs=live,
            failed_roles=frozenset(record.failed_steps),
            return_result=True,
            **deps.step_kwargs,
        )
        return coerce_result(role, value)

    def _record_meta(role: str, result: StepResult) -> None:
        if result.metrics:
            record.step_metrics[role] = {**result.metrics, "regen": True}
        if "static_checks" in result.extra:
            record.static_checks[role] = result.extra["static_checks"]

    for loop_idx in range(deps.loops):
        if deps.cancel_requested():
            break
        requested = deps.parse_regen_list(live.get("clarifier", ""))
        if not requested:
            logger.info("Clarifier regen loop %d/%d: không có agent nào cần re-gen — dừng.",
                        loop_idx + 1, deps.loops)
            break
        to_run, stale = plan_regen(requested, live)
        logger.info("Clarifier regen loop %d/%d: requested=%s → re-run %s (stale: %s)",
                    loop_idx + 1, deps.loops, requested, to_run, stale)
        for role in stale:
            _add_unique(record.stale_steps, role)
        deps.mark_running()
        deps.persist(record)

        for role in to_run:
            if deps.cancel_requested():
                break
            try:
                result = _step(role)
            except WorkflowInterrupted:
                raise
            except Exception as exc:
                logger.warning("Clarifier regen loop %d: re-gen '%s' thất bại (non-fatal): %s",
                               loop_idx + 1, role, exc)
                _add_unique(record.stale_steps, role)
                continue
            _record_meta(role, result)
            if not result.ok:
                # Giữ output + artifacts cũ thay vì ghi đè bản đã chạy được bằng thông báo lỗi.
                logger.warning("Clarifier regen loop %d: re-gen '%s' thất bại (non-fatal), giữ output cũ: %s",
                               loop_idx + 1, role, (result.error or "")[:300])
                _add_unique(record.stale_steps, role)
                deps.persist(record)
                continue
            live[role] = result.output
            record.step_outputs[role] = result.output
            _remove(record.failed_steps, role)
            _remove(record.stale_steps, role)
            record.step_errors.pop(role, None)
            if node_errors.pop(role, None) is not None:
                record.error = "; ".join(list(node_errors.values())[:5]) or None
            if role in deps.artifact_roles and result.output:
                arts = deps.extract_artifacts(role, result.output, workflow_id)
                if arts:
                    record.artifacts[role] = arts
            logger.info("Clarifier regen loop %d: %s re-generated (%d chars)",
                        loop_idx + 1, role, len(result.output))
            deps.persist(record)

        if deps.cancel_requested():
            logger.info("Workflow %s bị hủy trong Clarifier regen loop — dừng.", workflow_id)
            break

        try:
            clar = _step("clarifier")
        except WorkflowInterrupted:
            raise
        except Exception as exc:
            logger.warning("Clarifier regen loop %d: clarifier re-run thất bại: %s — dừng loop.",
                           loop_idx + 1, exc)
            break
        _record_meta("clarifier", clar)
        if not clar.ok:
            logger.warning("Clarifier regen loop %d: clarifier re-run thất bại: %s — dừng loop.",
                           loop_idx + 1, (clar.error or "")[:300])
            break
        live["clarifier"] = clar.output
        record.step_outputs["clarifier"] = clar.output
        _remove(record.stale_steps, "clarifier")
        deps.persist(record)
        logger.info("Clarifier regen loop %d: clarifier re-run xong (%d chars)",
                    loop_idx + 1, len(clar.output))
    record.current_step = None
