"""使用固定 IP 公开 CA 证书回传未本访谈数据的客户端。"""

from __future__ import annotations

import ipaddress
import logging
import ssl
from collections.abc import Callable, Mapping
from pathlib import Path
from time import sleep as blocking_sleep
from typing import Any
from urllib.parse import urlparse

import httpx

API_PREFIX = "/api/v1/interview"
RETRY_DELAYS = (1, 2, 4, 8, 16)
LOGGER = logging.getLogger("weiben_interview.client")


class InterviewClientError(RuntimeError):
    """客户端收到不可重试的认证、状态或服务端错误时抛出。"""


class PendingSyncError(InterviewClientError):
    """网络持续不可达时提示调用方保留本地待同步内容。"""


class InterviewClient:
    """严格校验证书的访谈 API 客户端，不提供跳过 TLS 校验的选项。"""

    def __init__(
        self,
        server_url: str,
        task_code: str,
        ca_certificate_path: Path | str,
        *,
        sleep: Callable[[float], None] = blocking_sleep,
    ) -> None:
        self._server_url = self._validate_server_url(server_url)
        self._task_code = self._validate_task_code(task_code)
        self._task_code_hint = self._task_code[-4:]
        self._ca_certificate_path = Path(ca_certificate_path).expanduser()
        if not self._ca_certificate_path.is_file():
            raise FileNotFoundError("服务器公钥证书不存在，拒绝发起未验证连接")
        try:
            tls_context = ssl.create_default_context(
                cafile=str(self._ca_certificate_path)
            )
        except ssl.SSLError as error:
            raise ValueError("服务器公钥证书无法加载，拒绝发起连接") from error
        self._sleep = sleep
        self._http_client = httpx.Client(
            verify=tls_context,
            trust_env=False,
            timeout=httpx.Timeout(connect=10.0, read=30.0, write=30.0, pool=30.0),
        )

    @property
    def ca_certificate_path(self) -> Path:
        """返回当前使用的公开 CA 文件路径，不暴露任务码。"""
        return self._ca_certificate_path

    def close(self) -> None:
        """关闭底层 HTTP 连接池。"""
        self._http_client.close()

    def fetch_task(self) -> dict[str, Any]:
        """读取当前任务快照，用于恢复访谈与完成前核对。"""
        return self._request("GET", "/task", expected_status=200)

    def record_consent(self, consent_version: str) -> dict[str, Any]:
        """在受访人明确同意后，将数据用途说明版本提交至服务器。"""
        return self._request(
            "POST",
            "/consent",
            json_body={"consent_version": consent_version},
            expected_status=200,
        )

    def update_dimension(
        self,
        dimension_key: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """更新一个维度进度；完整门槛由服务器再次校验。"""
        return self._request(
            "PATCH",
            f"/dimensions/{dimension_key}",
            json_body=payload,
            expected_status=200,
        )

    def submit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """提交一段带幂等编号的原文和待审核知识卡。"""
        return self._request(
            "POST",
            "/submissions",
            json_body=payload,
            expected_status=201,
        )

    def finish(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """在服务器确认七维完成后结束任务。"""
        return self._request(
            "POST",
            "/finish",
            json_body=payload,
            expected_status=200,
        )

    def _request(
        self,
        method: str,
        endpoint: str,
        *,
        expected_status: int,
        json_body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                response = self._http_client.request(
                    method,
                    f"{self._server_url}{API_PREFIX}{endpoint}",
                    headers={"Authorization": f"Bearer {self._task_code}"},
                    json=dict(json_body) if json_body is not None else None,
                )
            except httpx.RequestError as error:
                if self._is_certificate_error(error):
                    raise InterviewClientError(
                        "服务器证书验证失败，已停止同步",
                    ) from error
                if attempt == len(RETRY_DELAYS):
                    raise PendingSyncError(
                        "网络不可达，内容应保留在本地待同步队列",
                    ) from error
                delay = RETRY_DELAYS[attempt]
                LOGGER.warning(
                    "访谈同步网络异常 task_hint=%s attempt=%s，稍后重试",
                    self._task_code_hint,
                    attempt + 1,
                )
                self._sleep(delay)
                continue

            if response.status_code != expected_status:
                self._raise_response_error(response)
            try:
                response_payload = response.json()
            except ValueError as error:
                raise InterviewClientError("服务器返回的 JSON 数据无效") from error
            if not isinstance(response_payload, dict):
                raise InterviewClientError("服务器返回的数据格式无效")
            return response_payload

        raise RuntimeError("网络重试流程未能返回结果")

    @staticmethod
    def _validate_server_url(server_url: str) -> str:
        normalized_server_url = server_url.strip()
        try:
            parsed_url = urlparse(normalized_server_url)
            if (
                parsed_url.scheme != "https"
                or parsed_url.username is not None
                or parsed_url.password is not None
                or parsed_url.path not in {"", "/"}
                or parsed_url.query
                or parsed_url.fragment
                or parsed_url.hostname is None
                or parsed_url.port != 8443
            ):
                raise ValueError
            server_address = ipaddress.ip_address(parsed_url.hostname)
            if (
                server_address.version != 4
                or not server_address.is_global
                or server_address.is_multicast
            ):
                raise ValueError
        except ValueError as error:
            raise ValueError(
                "服务器地址必须是固定公网 IPv4 的 HTTPS 8443 地址"
            ) from error
        return f"https://{server_address.compressed}:8443"

    @staticmethod
    def _validate_task_code(task_code: str) -> str:
        normalized_task_code = task_code.strip()
        if not normalized_task_code:
            raise ValueError("任务码不能为空")
        return normalized_task_code

    @staticmethod
    def _is_certificate_error(error: httpx.RequestError) -> bool:
        error_text = str(error).casefold()
        return "certificate" in error_text or "ssl" in error_text

    @staticmethod
    def _raise_response_error(response: httpx.Response) -> None:
        messages = {
            401: "任务码无效或已失效",
            403: "任务码没有访问权限或已撤销",
            409: "服务器任务状态冲突，请先读取最新状态",
            422: "提交格式不符合服务器要求",
            429: "请求过于频繁，请稍后再试",
        }
        message = messages.get(response.status_code, "服务器暂时无法处理请求")
        raise InterviewClientError(f"{message}（HTTP {response.status_code}）")
