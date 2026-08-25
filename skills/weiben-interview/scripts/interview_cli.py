"""未本组织经验访谈的 AI 可调用命令入口。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from hmac import compare_digest
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import uuid4

SCRIPT_DIRECTORY = Path(__file__).resolve().parent


def _load_sibling_module(module_name: str) -> ModuleType:
    """让 Skill 脚本既可直接执行，也可被测试按文件路径加载。"""
    specification = importlib.util.spec_from_file_location(
        module_name,
        SCRIPT_DIRECTORY / f"{module_name}.py",
    )
    if specification is None or specification.loader is None:
        raise RuntimeError(f"无法加载 Skill 脚本 {module_name}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


_interview_client_module = _load_sibling_module("interview_client")
_local_state_module = _load_sibling_module("local_state")
InterviewClient = _interview_client_module.InterviewClient
InterviewClientError = _interview_client_module.InterviewClientError
PendingSyncError = _interview_client_module.PendingSyncError
DIMENSION_KEYS = _local_state_module.DIMENSION_KEYS
LocalStateError = _local_state_module.LocalStateError
LocalStateStore = _local_state_module.LocalStateStore

REQUIRED_COMPLETION_GATES = (
    "core_process_or_standard",
    "real_example",
    "exceptions_and_risks",
    "source_or_material_status",
)


class CliError(ValueError):
    """可安全显示给调用方的命令错误。"""

    def __init__(
        self,
        message: str,
        *,
        code: str = "validation_error",
        exit_code: int = 2,
    ):
        super().__init__(message)
        self.code = code
        self.exit_code = exit_code


class JsonArgumentParser(argparse.ArgumentParser):
    """将参数错误交给统一 JSON 错误输出，而不是打印普通用法文本。"""

    def error(self, message: str) -> None:
        raise CliError(message, code="argument_error")


def build_parser() -> JsonArgumentParser:
    """构建固定七条命令的参数解析器。"""
    parser = JsonArgumentParser(prog="weiben-interview", add_help=True)
    parser.add_argument(
        "--state-root",
        default=None,
        help="本地状态根目录，默认 ~/.weiben-interview",
    )
    commands = parser.add_subparsers(
        dest="command",
        required=True,
        parser_class=JsonArgumentParser,
    )

    init_parser = commands.add_parser("init")
    init_parser.add_argument("--task-id", required=True)
    init_parser.add_argument("--server-url", required=True)
    init_parser.add_argument("--task-code-stdin", action="store_true", required=True)
    init_parser.add_argument("--consent-version", required=True)
    init_parser.add_argument("--ca-certificate", required=True)
    init_parser.set_defaults(handler=handle_init)

    status_parser = commands.add_parser("status")
    status_parser.add_argument("--task-id", required=True)
    status_parser.set_defaults(handler=handle_status)

    record_turn_parser = commands.add_parser("record-turn")
    record_turn_parser.add_argument("dimension_key", choices=DIMENSION_KEYS)
    record_turn_parser.add_argument("--task-id", required=True)
    record_turn_parser.add_argument("--client-submission-id")
    record_turn_parser.add_argument("--question", required=True)
    record_turn_parser.add_argument("--answer", required=True)
    record_turn_parser.add_argument(
        "--structure-status",
        choices=("complete", "failed"),
        default="complete",
    )
    record_turn_parser.add_argument("--structure-error")
    record_turn_parser.add_argument("--cards-json", default="[]")
    record_turn_parser.add_argument("--materials-json", default="[]")
    record_turn_parser.add_argument("--client-label")
    record_turn_parser.add_argument("--project-label")
    record_turn_parser.set_defaults(handler=handle_record_turn)

    complete_dimension_parser = commands.add_parser("complete-dimension")
    complete_dimension_parser.add_argument("dimension_key", choices=DIMENSION_KEYS)
    complete_dimension_parser.add_argument("--task-id", required=True)
    complete_dimension_parser.add_argument("--gates", required=True)
    complete_dimension_parser.add_argument("--conclusion-json")
    complete_dimension_parser.add_argument("--pending-questions-json", default="[]")
    complete_dimension_parser.add_argument("--ca-certificate")
    complete_dimension_parser.set_defaults(handler=handle_complete_dimension)

    sync_parser = commands.add_parser("sync")
    sync_parser.add_argument("--task-id", required=True)
    sync_parser.add_argument("--ca-certificate")
    sync_parser.set_defaults(handler=handle_sync)

    finish_parser = commands.add_parser("finish")
    finish_parser.add_argument("--task-id", required=True)
    finish_parser.add_argument("--summary-json")
    finish_parser.add_argument("--ca-certificate")
    finish_parser.set_defaults(handler=handle_finish)

    backup_parser = commands.add_parser("export-local-backup")
    backup_parser.add_argument("--task-id", required=True)
    backup_parser.add_argument("--output", required=True)
    backup_parser.add_argument("--overwrite", action="store_true")
    backup_parser.set_defaults(handler=handle_export_local_backup)
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    """执行单条命令；成功 JSON 写 stdout，错误 JSON 写 stderr。"""
    parser = build_parser()
    try:
        parsed_arguments = parser.parse_args(arguments)
        handler: Callable[[argparse.Namespace], dict[str, Any]] = (
            parsed_arguments.handler
        )
        _write_json(sys.stdout, handler(parsed_arguments))
        return 0
    except CliError as error:
        _write_error(error.code, str(error))
        return error.exit_code
    except (LocalStateError, InterviewClientError, OSError, ValueError) as error:
        _write_error("command_failed", str(error))
        return 2


def handle_init(arguments: argparse.Namespace) -> dict[str, Any]:
    """确认用途说明后创建或恢复本地状态，并保存服务器同意回执。"""
    store = _store(arguments.state_root)
    task_code = _read_task_code_from_standard_input(arguments.task_code_stdin)
    state_created = False
    try:
        state = store.initialize(
            task_id=arguments.task_id,
            server_url=arguments.server_url,
        )
        state_created = True
    except FileExistsError:
        state = store.open(arguments.task_id)
        if state["server_url"] != arguments.server_url.strip().rstrip("/"):
            raise CliError("已有本地状态对应另一台服务器", code="server_mismatch")

    _save_or_verify_task_code(store, task_code)
    consent_version = _required_text(arguments.consent_version, "数据用途说明版本")
    recorded_consent = state.get("consent", {})
    current_consent_version = recorded_consent.get("version")
    if current_consent_version not in {None, consent_version}:
        raise CliError(
            "本地已记录的数据用途说明版本与本次不一致",
            code="consent_version_conflict",
        )

    client = _client_for(arguments, store)
    try:
        consent_response = client.record_consent(consent_version)
    finally:
        client.close()
    store.record_consent_confirmation(
        _response_text(consent_response, "consent_version"),
        _response_text(consent_response, "consented_at"),
    )
    return {
        "status": "consent_recorded",
        "state_status": "initialized" if state_created else "resumed",
        "task_id": state["task_id"],
        "server_url": state["server_url"],
    }


def handle_status(arguments: argparse.Namespace) -> dict[str, Any]:
    """输出不含任务码或原文的本地状态摘要。"""
    store = _open_store(arguments)
    state = store.state()
    return {
        "task_id": state["task_id"],
        "task_status": state.get("task_status", "not_started"),
        "consent_recorded": bool(state.get("consent", {}).get("consented_at")),
        "pending_count": store.pending_count(),
        "dimensions": {
            dimension_key: progress["status"]
            for dimension_key, progress in state["dimensions"].items()
        },
        "finished": state.get("finish_confirmation") is not None,
    }


def handle_record_turn(arguments: argparse.Namespace) -> dict[str, Any]:
    """把一问一答按原文顺序加入本地待同步队列。"""
    store = _open_store(arguments)
    state = store.state()
    _require_local_consent(state)
    if state.get("task_status") == "completed":
        raise CliError("任务已完成，不能追加新的访谈原文", code="task_completed")
    question = _required_text(arguments.question, "AI 问题")
    answer = _required_text(arguments.answer, "受访人回答")
    cards = _parse_json_value(arguments.cards_json, "知识卡", expected_type=list)
    materials = _parse_json_value(arguments.materials_json, "材料", expected_type=list)
    if arguments.structure_status == "failed":
        if cards:
            raise CliError("结构化失败时不能提交知识卡")
        structure_error = _required_text(arguments.structure_error, "结构化失败原因")
    else:
        if arguments.structure_error:
            raise CliError("结构化成功时不能填写失败原因")
        structure_error = None

    submission_id = arguments.client_submission_id or uuid4().hex
    submission = {
        "client_submission_id": _required_text(submission_id, "提交编号"),
        "dimension_key": arguments.dimension_key,
        "structure_status": arguments.structure_status,
        "structure_error": structure_error,
        "items": [
            {"item_index": 0, "speaker": "assistant", "raw_text": question},
            {
                "item_index": 1,
                "speaker": "interviewee",
                "raw_text": answer,
                "client_label": _optional_text(arguments.client_label),
                "project_label": _optional_text(arguments.project_label),
            },
        ],
        "materials": materials,
        "cards": cards,
    }
    queued = store.enqueue(submission)
    store.set_dimension_progress(arguments.dimension_key, status="in_progress")
    return {
        "status": "queued" if queued else "already_queued",
        "client_submission_id": submission["client_submission_id"],
        "pending_count": store.pending_count(),
    }


def handle_complete_dimension(arguments: argparse.Namespace) -> dict[str, Any]:
    """验证四项门槛、确认原文已同步后，再请求服务器完成维度。"""
    completion_gates = _parse_completion_gates(arguments.gates)
    _require_completion_gates(completion_gates)
    structured_conclusion = _parse_json_value(
        arguments.conclusion_json,
        "维度结构化结论",
        expected_type=dict,
    )
    pending_questions = _parse_json_value(
        arguments.pending_questions_json,
        "待确认问题",
        expected_type=list,
    )
    store = _open_store(arguments)
    _require_local_consent(store.state())
    if any(
        submission.get("dimension_key") == arguments.dimension_key
        for submission in store.pending()
    ):
        raise CliError("该维度仍有未同步原文，不能完成维度", code="pending_sync")

    client = _client_for(arguments, store)
    try:
        task_snapshot = client.fetch_task()
        progress = _snapshot_dimension(task_snapshot, arguments.dimension_key)
        if progress["status"] == "not_started":
            raise CliError("请先回传该维度的真实原文，再完成维度", code="no_verbatim")
        if progress["status"] == "completed":
            response = progress
        else:
            if progress["status"] == "in_progress":
                client.update_dimension(
                    arguments.dimension_key,
                    {
                        "status": "needs_followup",
                        "pending_questions": pending_questions,
                    },
                )
            response = client.update_dimension(
                arguments.dimension_key,
                {
                    "status": "completed",
                    "completion_gates": completion_gates,
                    "structured_conclusion": structured_conclusion,
                    "pending_questions": pending_questions,
                },
            )
    finally:
        client.close()

    store.set_dimension_progress(
        arguments.dimension_key,
        status=str(response["status"]),
        completion_gates=completion_gates,
        structured_conclusion=structured_conclusion,
        pending_questions=pending_questions,
    )
    return {
        "status": "dimension_completed",
        "dimension_key": arguments.dimension_key,
        "task_status": store.state()["task_status"],
    }


def handle_sync(arguments: argparse.Namespace) -> dict[str, Any]:
    """按队列顺序提交原文，仅在回执编号匹配后移除本地段。"""
    store = _open_store(arguments)
    pending_submissions = store.pending()
    if not pending_submissions:
        return {"status": "synced", "synchronized": 0, "pending_count": 0}
    _require_local_consent(store.state())

    client = _client_for(arguments, store)
    synchronized_count = 0
    try:
        for submission in pending_submissions:
            try:
                receipt = client.submit(submission)
            except PendingSyncError as error:
                raise CliError(
                    str(error),
                    code="pending_sync",
                    exit_code=1,
                ) from error
            submission_id = submission["client_submission_id"]
            if receipt.get("client_submission_id") != submission_id:
                raise CliError("服务器回执编号不匹配，保留本地待同步内容")
            store.acknowledge(submission_id)
            synchronized_count += 1
    finally:
        client.close()

    return {
        "status": "synced",
        "synchronized": synchronized_count,
        "pending_count": store.pending_count(),
    }


def handle_finish(arguments: argparse.Namespace) -> dict[str, Any]:
    """在本地前置条件全部满足后请求服务器确认任务完成。"""
    if not arguments.summary_json:
        raise CliError("缺少访谈总结包", code="summary_required")
    summary_package = _load_summary_package(arguments.summary_json)
    store = _open_store(arguments)
    state = store.state()
    incomplete_dimensions = [
        dimension_key
        for dimension_key, progress in state["dimensions"].items()
        if progress["status"] != "completed"
    ]
    if incomplete_dimensions:
        raise CliError("七个维度尚未全部完成", code="incomplete_dimensions")
    if store.pending_count() != 0:
        raise CliError("本地仍有未同步内容，不能结束访谈", code="pending_sync")
    _require_local_consent(state)

    summary_package["local_pending_count"] = 0
    client = _client_for(arguments, store)
    try:
        confirmation = client.finish(summary_package)
    finally:
        client.close()
    if confirmation.get("status") != "completed":
        raise CliError("服务器未确认访谈完成，已保留本地状态")
    store.record_task_completion(confirmation)
    return {
        "status": "completed",
        "task_id": confirmation.get("task_id"),
        "summary_id": confirmation.get("summary_id"),
    }


def handle_export_local_backup(arguments: argparse.Namespace) -> dict[str, Any]:
    """导出不含完整任务码的私有本地状态备份。"""
    store = _open_store(arguments)
    destination = store.write_backup(arguments.output, overwrite=arguments.overwrite)
    return {
        "status": "backup_exported",
        "path": str(destination),
        "pending_count": store.pending_count(),
    }


def _store(state_root: str | None) -> LocalStateStore:
    return LocalStateStore(Path(state_root).expanduser() if state_root else None)


def _open_store(arguments: argparse.Namespace) -> LocalStateStore:
    store = _store(arguments.state_root)
    store.open(arguments.task_id)
    return store


def _client_for(
    arguments: argparse.Namespace,
    store: LocalStateStore,
) -> InterviewClient:
    if not arguments.ca_certificate:
        raise CliError("缺少服务器公钥证书路径", code="certificate_required")
    return InterviewClient(
        store.state()["server_url"],
        store.read_task_code(),
        Path(arguments.ca_certificate).expanduser(),
    )


def _read_task_code_from_standard_input(read_from_standard_input: bool) -> str:
    """只从标准输入接收一次完整任务码，并清理聊天复制造成的外层标记。"""
    if not read_from_standard_input:
        raise CliError("必须通过标准输入提供任务码", code="task_code_required")
    task_code = _normalize_task_code_input(sys.stdin.read())
    if not task_code:
        raise CliError("标准输入未提供有效任务码", code="task_code_required")
    return task_code


def _normalize_task_code_input(raw_value: str) -> str:
    """去除 Codex 代码块、反斜杠转义等复制格式，不改变任务码秘密部分。"""
    normalized_value = raw_value.strip()
    if normalized_value.startswith("```") and normalized_value.endswith("```"):
        lines = normalized_value.splitlines()
        normalized_value = "\n".join(lines[1:-1]).strip()
    normalized_value = normalized_value.strip("`").strip()
    return normalized_value.replace("\\_", "_")


def _save_or_verify_task_code(store: LocalStateStore, task_code: str) -> None:
    """首次保存私有凭据；恢复时防止意外将任务指向另一份凭据。"""
    try:
        recorded_task_code = store.read_task_code()
    except LocalStateError:
        store.save_task_code(task_code)
        return
    if not compare_digest(recorded_task_code, task_code):
        raise CliError("本地任务凭据与输入任务码不一致", code="credential_mismatch")


def _require_local_consent(state: Mapping[str, Any]) -> None:
    """正式原文、同步与完成前必须已有服务器确认的数据用途同意。"""
    consent = state.get("consent")
    if (
        not isinstance(consent, Mapping)
        or not isinstance(consent.get("version"), str)
        or not consent["version"].strip()
        or not isinstance(consent.get("consented_at"), str)
        or not consent["consented_at"].strip()
    ):
        raise CliError(
            "请先确认数据用途说明并完成初始化",
            code="consent_required",
        )


def _response_text(response: Mapping[str, Any], field_name: str) -> str:
    """读取服务器回执中的必要文本字段，拒绝不完整回执。"""
    value = response.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise CliError(f"服务器同意回执缺少 {field_name}")
    return value.strip()


def _parse_completion_gates(value: str) -> dict[str, Any]:
    """支持 JSON 对象；逗号分隔键名只用于提示缺少项。"""
    normalized_value = value.strip()
    if normalized_value.startswith("{"):
        return _parse_json_value(normalized_value, "完成门槛", expected_type=dict)
    return {
        gate_name.strip(): True
        for gate_name in normalized_value.split(",")
        if gate_name.strip()
    }


def _require_completion_gates(completion_gates: Mapping[str, Any]) -> None:
    missing_gates = [
        gate_name
        for gate_name in REQUIRED_COMPLETION_GATES
        if not _has_recorded_value(completion_gates.get(gate_name))
    ]
    if missing_gates:
        raise CliError(f"缺少完成门槛：{','.join(missing_gates)}")


def _has_recorded_value(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping | list | tuple | set):
        return bool(value)
    return True


def _parse_json_value(
    value: str | None,
    label: str,
    *,
    expected_type: type[dict[Any, Any]] | type[list[Any]],
) -> Any:
    if value is None:
        raise CliError(f"缺少{label}")
    try:
        parsed_value = json.loads(value)
    except (TypeError, ValueError) as error:
        raise CliError(f"{label}必须是有效 JSON") from error
    if not isinstance(parsed_value, expected_type):
        raise CliError(f"{label}格式无效")
    return parsed_value


def _load_summary_package(path_value: str) -> dict[str, Any]:
    try:
        parsed_value = json.loads(Path(path_value).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as error:
        raise CliError("访谈总结包无法读取或不是有效 JSON") from error
    if not isinstance(parsed_value, dict):
        raise CliError("访谈总结包格式无效")
    structured_conclusions = parsed_value.get("structured_conclusions")
    if (
        not isinstance(structured_conclusions, dict)
        or set(structured_conclusions) != set(DIMENSION_KEYS)
    ):
        raise CliError("访谈总结包必须覆盖固定七个维度")
    for field_name in ("pending_questions", "conflicts", "missing_materials"):
        if not isinstance(parsed_value.get(field_name), list):
            raise CliError(f"访谈总结包缺少列表字段 {field_name}")
    return parsed_value


def _snapshot_dimension(
    task_snapshot: Mapping[str, Any],
    dimension_key: str,
) -> Mapping[str, Any]:
    dimensions = task_snapshot.get("dimensions")
    if not isinstance(dimensions, list):
        raise CliError("服务器任务快照缺少维度信息")
    for progress in dimensions:
        if isinstance(progress, Mapping) and progress.get("key") == dimension_key:
            return progress
    raise CliError("服务器任务快照不包含目标维度")


def _required_text(value: str | None, label: str) -> str:
    if value is None or not value.strip():
        raise CliError(f"缺少{label}")
    return value.strip()


def _optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    normalized_value = value.strip()
    return normalized_value or None


def _write_json(stream: Any, payload: Mapping[str, Any]) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def _write_error(code: str, message: str) -> None:
    _write_json(sys.stderr, {"error": {"code": code, "message": message}})


if __name__ == "__main__":
    raise SystemExit(main())
