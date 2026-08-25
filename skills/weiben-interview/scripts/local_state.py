"""未本访谈 Skill 的本地状态、凭据与待同步队列。"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_STATE_ROOT = Path.home() / ".weiben-interview"
STATE_FILENAME = "state.json"
CREDENTIAL_FILENAME = "credential.json"
STATE_SCHEMA_VERSION = 1
DIMENSION_KEYS = (
    "role_results",
    "project_flow",
    "collaboration",
    "ordering",
    "client_context",
    "professional_judgment",
    "cases_materials",
)
DIMENSION_STATUSES = ("not_started", "in_progress", "needs_followup", "completed")
TASK_STATUSES = ("not_started", "in_progress", "needs_followup", "completed")


class LocalStateError(RuntimeError):
    """本地状态缺失、损坏或与当前任务不一致时抛出。"""


class LocalStateStore:
    """将单个访谈任务的状态与完整任务码隔离保存。"""

    def __init__(self, root_directory: Path | str | None = None) -> None:
        self._root_directory = Path(root_directory or DEFAULT_STATE_ROOT).expanduser()
        self._task_id: str | None = None

    @property
    def state_path(self) -> Path:
        """返回当前任务的主状态文件路径。"""
        return self._task_directory / STATE_FILENAME

    @property
    def credential_path(self) -> Path:
        """返回当前任务的独立凭据文件路径。"""
        return self._task_directory / CREDENTIAL_FILENAME

    @property
    def task_id(self) -> str:
        """返回当前已初始化或已打开的任务 ID。"""
        if self._task_id is None:
            raise LocalStateError("尚未初始化或打开访谈任务")
        return self._task_id

    @property
    def _task_directory(self) -> Path:
        return self._root_directory / self.task_id

    def initialize(
        self,
        *,
        task_id: str,
        server_url: str,
        task_code: str | None = None,
    ) -> dict[str, Any]:
        """创建一个新任务的安全状态目录，并可选写入独立任务码。"""
        normalized_task_id = self._validate_task_id(task_id)
        normalized_server_url = self._validate_server_url(server_url)
        self._task_id = normalized_task_id
        if self.state_path.exists():
            raise FileExistsError("访谈任务已存在；请先打开已有状态再继续")

        self._ensure_task_directory()
        state = {
            "schema_version": STATE_SCHEMA_VERSION,
            "task_id": normalized_task_id,
            "server_url": normalized_server_url,
            "dimensions": {
                dimension_key: {
                    "status": "not_started",
                    "completion_gates": {},
                    "structured_conclusion": None,
                    "pending_questions": [],
                }
                for dimension_key in DIMENSION_KEYS
            },
            "last_confirmed_server_sequence": 0,
            "pending_submissions": [],
            "task_status": "not_started",
            "consent": {"version": None, "consented_at": None},
            "finish_confirmation": None,
        }
        self._write_state(state)
        if task_code is not None:
            self.save_task_code(task_code)
        return deepcopy(state)

    def open(self, task_id: str) -> dict[str, Any]:
        """打开已有任务状态，供暂停后恢复或同步命令使用。"""
        self._task_id = self._validate_task_id(task_id)
        return self.state()

    def state(self) -> dict[str, Any]:
        """读取当前状态的副本，避免调用方原地修改未持久化内容。"""
        state = self._read_json(self.state_path)
        self._validate_state(state)
        return deepcopy(state)

    def export_state(self) -> dict[str, Any]:
        """返回可供本地备份的状态，不读取或携带完整任务码。"""
        exported_state = self.state()
        exported_state.pop("task_code", None)
        exported_state.pop("credential", None)
        return exported_state

    def write_backup(self, destination: Path | str, *, overwrite: bool = False) -> Path:
        """将不含任务码的状态写为私有本地备份，默认拒绝覆盖已有文件。"""
        destination_path = Path(destination).expanduser()
        if destination_path.exists() and not overwrite:
            raise FileExistsError("备份文件已存在；如确认覆盖请显式指定 overwrite")
        destination_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(destination_path.parent, 0o700)
        self._write_json(destination_path, self.export_state())
        return destination_path

    def save_task_code(self, task_code: str) -> None:
        """仅将完整任务码写入单独的私有凭据文件。"""
        normalized_task_code = task_code.strip()
        if not normalized_task_code:
            raise ValueError("任务码不能为空")
        self._ensure_task_directory()
        self._write_json(self.credential_path, {"task_code": normalized_task_code})

    def read_task_code(self) -> str:
        """读取同步客户端所需的完整任务码，调用方不得记录该值。"""
        credential = self._read_json(self.credential_path)
        task_code = credential.get("task_code")
        if not isinstance(task_code, str) or not task_code:
            raise LocalStateError("本地任务凭据无效")
        return task_code

    def enqueue(self, submission: Mapping[str, Any]) -> bool:
        """追加一段待同步内容；同编号只能重放完全相同的数据。"""
        normalized_submission = self._normalized_submission(submission)
        submission_id = normalized_submission["client_submission_id"]
        state = self.state()
        pending_submissions = state["pending_submissions"]
        for existing_submission in pending_submissions:
            if existing_submission["client_submission_id"] != submission_id:
                continue
            if existing_submission == normalized_submission:
                return False
            raise ValueError("同一提交编号不能对应不同的待同步内容")

        pending_submissions.append(normalized_submission)
        self._write_state(state)
        return True

    def pending(self) -> list[dict[str, Any]]:
        """返回按提交顺序排列的待同步段副本。"""
        state = self.state()
        return deepcopy(state["pending_submissions"])

    def pending_count(self) -> int:
        """返回尚未得到服务器确认的提交数量。"""
        return len(self.pending())

    def acknowledge(
        self,
        client_submission_id: str,
        *,
        server_sequence: int | None = None,
    ) -> bool:
        """仅在服务器确认后移除匹配提交，并可保存确认序号。"""
        normalized_submission_id = client_submission_id.strip()
        if not normalized_submission_id:
            raise ValueError("提交编号不能为空")
        if server_sequence is not None and server_sequence < 0:
            raise ValueError("服务器确认序号不能为负数")

        state = self.state()
        pending_submissions = state["pending_submissions"]
        remaining_submissions = [
            submission
            for submission in pending_submissions
            if submission["client_submission_id"] != normalized_submission_id
        ]
        acknowledged = len(remaining_submissions) != len(pending_submissions)
        if not acknowledged and server_sequence is None:
            return False

        state["pending_submissions"] = remaining_submissions
        if server_sequence is not None:
            state["last_confirmed_server_sequence"] = max(
                state["last_confirmed_server_sequence"],
                server_sequence,
            )
        self._write_state(state)
        return acknowledged

    def set_dimension_progress(
        self,
        dimension_key: str,
        *,
        status: str,
        completion_gates: Mapping[str, Any] | None = None,
        structured_conclusion: Mapping[str, Any] | None = None,
        pending_questions: list[Any] | None = None,
    ) -> dict[str, Any]:
        """保存一个维度已被本机或服务器确认的最新进度。"""
        if dimension_key not in DIMENSION_KEYS:
            raise ValueError("未知的访谈维度")
        if status not in DIMENSION_STATUSES:
            raise ValueError("维度状态无效")
        state = self.state()
        progress = state["dimensions"][dimension_key]
        progress["status"] = status
        if completion_gates is not None:
            progress["completion_gates"] = self._json_copy(completion_gates)
        if structured_conclusion is not None:
            progress["structured_conclusion"] = self._json_copy(structured_conclusion)
        if pending_questions is not None:
            progress["pending_questions"] = self._json_copy(pending_questions)
        state["task_status"] = self._derive_task_status(state["dimensions"])
        self._write_state(state)
        return deepcopy(progress)

    def record_consent_confirmation(
        self,
        consent_version: str,
        consented_at: str,
    ) -> None:
        """保存服务器确认的数据用途说明版本和时间。"""
        normalized_version = consent_version.strip()
        normalized_timestamp = consented_at.strip()
        if not normalized_version or not normalized_timestamp:
            raise ValueError("同意确认缺少版本或时间")
        state = self.state()
        state["consent"] = {
            "version": normalized_version,
            "consented_at": normalized_timestamp,
        }
        self._write_state(state)

    def record_task_completion(self, confirmation: Mapping[str, Any]) -> None:
        """保存服务器完成回执，不将本地任务码带入状态文件。"""
        state = self.state()
        state["task_status"] = "completed"
        state["finish_confirmation"] = self._json_copy(confirmation)
        self._write_state(state)

    def _write_state(self, state: Mapping[str, Any]) -> None:
        self._validate_state(state)
        self._write_json(self.state_path, state)

    def _ensure_task_directory(self) -> None:
        self._root_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._task_directory.mkdir(parents=False, exist_ok=True, mode=0o700)
        os.chmod(self._root_directory, 0o700)
        os.chmod(self._task_directory, 0o700)

    @staticmethod
    def _validate_task_id(task_id: str) -> str:
        normalized_task_id = task_id.strip()
        if (
            not normalized_task_id
            or normalized_task_id in {".", ".."}
            or Path(normalized_task_id).name != normalized_task_id
        ):
            raise ValueError("任务 ID 不能包含路径或为空")
        return normalized_task_id

    @staticmethod
    def _validate_server_url(server_url: str) -> str:
        normalized_server_url = server_url.strip().rstrip("/")
        parsed_url = urlparse(normalized_server_url)
        if parsed_url.scheme != "https" or not parsed_url.netloc:
            raise ValueError("服务器地址必须是有效的 HTTPS 地址")
        return normalized_server_url

    @staticmethod
    def _normalized_submission(submission: Mapping[str, Any]) -> dict[str, Any]:
        try:
            normalized_submission = json.loads(
                json.dumps(dict(submission), ensure_ascii=False)
            )
        except (TypeError, ValueError) as error:
            raise ValueError("待同步内容必须可序列化为 JSON") from error
        submission_id = normalized_submission.get("client_submission_id")
        if not isinstance(submission_id, str) or not submission_id.strip():
            raise ValueError("待同步内容缺少有效的提交编号")
        normalized_submission["client_submission_id"] = submission_id.strip()
        return normalized_submission

    @staticmethod
    def _validate_state(state: Mapping[str, Any]) -> None:
        if state.get("schema_version") != STATE_SCHEMA_VERSION:
            raise LocalStateError("本地状态版本不受支持")
        if not isinstance(state.get("task_id"), str) or not state["task_id"]:
            raise LocalStateError("本地状态缺少任务 ID")
        if not isinstance(state.get("server_url"), str) or not state["server_url"]:
            raise LocalStateError("本地状态缺少服务器地址")
        dimensions = state.get("dimensions")
        if (
            not isinstance(dimensions, Mapping)
            or set(dimensions) != set(DIMENSION_KEYS)
        ):
            raise LocalStateError("本地状态的七维进度不完整")
        if not isinstance(state.get("pending_submissions"), list):
            raise LocalStateError("本地状态的待同步队列无效")
        if not isinstance(state.get("last_confirmed_server_sequence"), int):
            raise LocalStateError("本地状态的服务器确认序号无效")
        task_status = state.get("task_status", "not_started")
        if task_status not in TASK_STATUSES:
            raise LocalStateError("本地状态的任务状态无效")
        if "task_code" in state or "credential" in state:
            raise LocalStateError("任务码必须保存在独立凭据文件")

    @staticmethod
    def _derive_task_status(dimensions: Mapping[str, Mapping[str, Any]]) -> str:
        statuses = {progress.get("status") for progress in dimensions.values()}
        if statuses == {"not_started"}:
            return "not_started"
        if "needs_followup" in statuses:
            return "needs_followup"
        return "in_progress"

    @staticmethod
    def _json_copy(value: object) -> Any:
        try:
            return json.loads(json.dumps(value, ensure_ascii=False))
        except (TypeError, ValueError) as error:
            raise ValueError("本地状态内容必须可序列化为 JSON") from error

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            loaded_value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise LocalStateError("本地访谈状态不存在") from error
        except (OSError, ValueError, TypeError) as error:
            raise LocalStateError("本地访谈状态无法读取") from error
        if not isinstance(loaded_value, dict):
            raise LocalStateError("本地访谈状态格式无效")
        return loaded_value

    @staticmethod
    def _write_json(path: Path, value: Mapping[str, Any]) -> None:
        serialized_value = json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        file_descriptor, temporary_path_string = tempfile.mkstemp(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        temporary_path = Path(temporary_path_string)
        try:
            os.fchmod(file_descriptor, 0o600)
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as temporary_file:
                temporary_file.write(serialized_value)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(temporary_path, path)
            os.chmod(path, 0o600)
            LocalStateStore._fsync_directory(path.parent)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    @staticmethod
    def _fsync_directory(directory: Path) -> None:
        """尽力同步目录元数据；部分平台不支持时保留已完成的文件写入。"""
        try:
            directory_descriptor = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_descriptor)
        except OSError:
            pass
        finally:
            os.close(directory_descriptor)
