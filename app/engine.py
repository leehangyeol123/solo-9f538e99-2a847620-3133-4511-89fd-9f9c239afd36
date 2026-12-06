"""取回编排引擎。

语义约定（与页面/自测一一对应）：

1. 每次真正**发出**一片读取（取得调度名额、进入物理读线程）时，
   ``reads_issued`` 立即 +1（“发出读取就占次数”），无论该片随后成功、
   摘要不符还是超时未归。仍在排队等名额、尚未发出的读取不占次数；
   若在等到名额前任务时限已到，这笔读取被撤下（``withdrawn`` 账本记录，
   不增加实发计数）。
2. 所有原片读取结果都做 SHA-256 摘要校验；摘要不符的片不参与组装，
   转而在额度内用同条带另外两片 XOR 重建；重建片同样必须通过摘要校验。
3. 全局取回时限为硬截止：编排线程在每次发读前、排队等名额时和等待
   每个读取结果时都检查截止时刻；超时即把任务置为 ``failed/timeout`` 并终态化。
4. 读片由跨任务共享的优先级调度器（总工作线程 32）执行：
   无延迟读与 XOR 补读走快速道，延迟（慢）读走慢速道并始终排在快速道之后；
   慢速道在途上限为 ``MAX_READ_WORKERS - FAST_LANE_RESERVE``，保证至少
   ``FAST_LANE_RESERVE`` 个工作线程随时可服务快速道，慢片占不满全部线程。
5. 超时后不再等待该读取；工作线程真正跑完时若发现任务已终态，会把该次
   读取标记为 ``late_ignored``（迟到片），但任何迟到结果都不能把 failed
   任务翻回 ready——下载接口只认 ready。
6. 只有请求区间内所有必需数据片都拿到“校验通过的原片或重建片”，
   且组装结果与只读原片区间逐字节一致，任务才进入 ready。
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from .storage import ROLE_CN, Archive, ShardRef, sha256_bytes
from .archive_builder import xor_bytes

logger = logging.getLogger("cold-retrieval.engine")

# 读片工作线程总数（硬上限，跨所有任务共享）。
MAX_READ_WORKERS = 32
# 始终为快速道（无延迟原片读、XOR 补读）保留的工作线程数；
# 慢速道最多占用 MAX_READ_WORKERS - FAST_LANE_RESERVE 个在途名额。
FAST_LANE_RESERVE = 2
SLOW_INFLIGHT_CAP = MAX_READ_WORKERS - FAST_LANE_RESERVE

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_READY = "ready"
STATUS_FAILED = "failed"

REASON_LABELS = {
    "invalid_range": "字节区间不合法",
    "timeout": "超过取回时限",
    "quota": "读片次数上限已用尽",
    "verify_failed": "摘要校验失败",
    "unrecoverable": "损坏范围超出 XOR 重建能力",
    "read_error": "读片发生 I/O 错误",
    "internal": "引擎内部错误",
}


@dataclass
class RetrievalParams:
    start: int
    end: int
    time_limit: float          # 秒
    max_reads: int
    delay_ref: Optional[str]   # 要加延迟的片 key，如 "3:data0"
    delay_ms: int
    corrupt_ref: Optional[str] # 要模拟损坏的片 key

    @property
    def length(self) -> int:
        return self.end - self.start

    def delay_seconds_for(self, ref: ShardRef) -> float:
        if self.delay_ref and ref.key == self.delay_ref and self.delay_ms > 0:
            return self.delay_ms / 1000.0
        return 0.0

    def is_slow(self, ref: ShardRef) -> bool:
        """该片本次读取是否为慢读（带注入延迟）。"""
        return self.delay_seconds_for(ref) > 0.0

    def is_corrupt_target(self, ref: ShardRef) -> bool:
        return bool(self.corrupt_ref and ref.key == self.corrupt_ref)

    @classmethod
    def from_mapping(cls, mapping: Any, archive: Archive) -> "RetrievalParams":
        def raw(name: str, default: str = "") -> str:
            value = mapping.get(name, default)
            if value is None:
                return default
            return str(value).strip()

        try:
            start = int(raw("start", ""))
            end = int(raw("end", ""))
        except ValueError as exc:
            raise ValueError("字节区间必须填写整数起止偏移（字节，左闭右开）") from exc

        if start < 0:
            raise ValueError("起始字节不能为负")
        if end <= start:
            raise ValueError("字节区间需满足 起始 < 结束（区间为左闭右开）")
        if end > archive.video_size:
            raise ValueError(
                f"结束偏移 {end} 超出样例录像大小 {archive.video_size} 字节"
            )

        try:
            time_limit = float(raw("time_limit", "5"))
        except ValueError as exc:
            raise ValueError("取回时限必须是数字秒数") from exc
        if not (0.05 <= time_limit <= 300.0):
            raise ValueError("取回时限需在 0.05–300 秒之间")

        try:
            max_reads = int(raw("max_reads", "8"))
        except ValueError as exc:
            raise ValueError("读片次数上限必须是整数") from exc
        if not (1 <= max_reads <= 64):
            raise ValueError("读片次数上限需在 1–64 之间")

        try:
            delay_ms = int(raw("delay_ms", "0") or "0")
        except ValueError as exc:
            raise ValueError("延迟毫秒数必须是整数") from exc
        if not (0 <= delay_ms <= 30000):
            raise ValueError("单片延迟需在 0–30000 毫秒之间")

        delay_ref = raw("delay_ref") or None
        corrupt_ref = raw("corrupt_ref") or None

        if delay_ref is not None:
            try:
                ShardRef.parse(delay_ref)
            except ValueError as exc:
                raise ValueError(f"延迟片无效：{exc}") from exc
            if delay_ref not in archive.shards:
                raise ValueError(f"延迟片不在归档清单中：{delay_ref}")
        elif delay_ms:
            # 选了毫秒但没选片：延迟不生效
            delay_ms = 0

        if corrupt_ref is not None:
            try:
                ShardRef.parse(corrupt_ref)
            except ValueError as exc:
                raise ValueError(f"损坏片无效：{exc}") from exc
            if corrupt_ref not in archive.shards:
                raise ValueError(f"损坏片不在归档清单中：{corrupt_ref}")

        return cls(
            start=start,
            end=end,
            time_limit=time_limit,
            max_reads=max_reads,
            delay_ref=delay_ref,
            delay_ms=delay_ms,
            corrupt_ref=corrupt_ref,
        )


@dataclass
class ShardNeed:
    ref: ShardRef
    req_lo: int  # 请求区间在该片内的起始偏移
    req_hi: int  # 请求区间在该片内的结束偏移（不含）


@dataclass
class StripePlan:
    stripe: int
    needs: list[ShardNeed] = field(default_factory=list)

    @property
    def required_roles(self) -> list[int]:
        roles = []
        for need in self.needs:
            k = 0 if need.ref.role == "data0" else 1
            roles.append(k)
        return roles


def build_plan(archive: Archive, start: int, end: int) -> list[StripePlan]:
    """把字节区间映射为“条带 -> 必需数据片及片内偏移”的取回计划。"""
    k_size = archive.shard_size
    s_size = archive.stripe_size
    first_stripe = start // s_size
    last_stripe = (end - 1) // s_size
    plans: list[StripePlan] = []

    for stripe in range(first_stripe, last_stripe + 1):
        stripe_global_lo = stripe * s_size
        stripe_global_hi = min((stripe + 1) * s_size, archive.video_size)
        intersect_lo = max(start, stripe_global_lo)
        intersect_hi = min(end, stripe_global_hi)

        plan = StripePlan(stripe=stripe)
        for k, role in enumerate(("data0", "data1")):
            shard_lo = stripe_global_lo + k * k_size
            shard_hi = min(shard_lo + k_size, stripe_global_hi)
            lo = max(intersect_lo, shard_lo)
            hi = min(intersect_hi, shard_hi)
            if lo < hi:
                plan.needs.append(
                    ShardNeed(
                        ref=ShardRef(stripe, role),
                        req_lo=lo - shard_lo,
                        req_hi=hi - shard_lo,
                    )
                )
        plans.append(plan)
    return plans


class Job:
    """一次取回请求的状态与账本（线程安全）。"""

    def __init__(self, params: RetrievalParams):
        self.id: str = uuid.uuid4().hex[:12]
        self.params = params
        self.status: str = STATUS_PENDING
        self.reason: Optional[str] = None
        self.message: str = ""
        self.created_at: float = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.result_bytes: Optional[bytes] = None
        self.result: Optional[dict[str, Any]] = None

        self._lock = threading.RLock()
        self._seq = 0
        self.reads_issued: int = 0
        self.records: list[dict[str, Any]] = []
        self.rebuilds: list[dict[str, Any]] = []

    # ---- 状态迁移 ----
    def mark_running(self) -> None:
        with self._lock:
            if self.status == STATUS_PENDING:
                self.status = STATUS_RUNNING
                self.started_at = time.time()

    def fail(self, reason: str, message: str) -> bool:
        """终态化失败；已终态则返回 False（迟到结果不能翻案）。"""
        with self._lock:
            if self.status in (STATUS_READY, STATUS_FAILED):
                return False
            self.status = STATUS_FAILED
            self.reason = reason
            self.message = message
            self.finished_at = time.time()
            return True

    def succeed(self, result_bytes: bytes, sha256_hex: str, source_sha256_hex: str) -> None:
        with self._lock:
            if self.status == STATUS_FAILED:
                return  # 已失败的请求绝不因后续结果变可下载
            self.result_bytes = result_bytes
            self.result = {
                "length": len(result_bytes),
                "sha256": sha256_hex,
                "source_slice_sha256": source_sha256_hex,
                "match_source": sha256_hex == source_sha256_hex,
                "download_url": f"/jobs/{self.id}/download",
            }
            self.status = STATUS_READY
            self.finished_at = time.time()

    # ---- 读片账本 ----
    def begin_read(self, ref: ShardRef, purpose: str, delay_ms: int) -> Optional[dict[str, Any]]:
        """登记一次**即将真正发出**的读取并占用一个次数额度。

        仅在调度器把该读派给工作线程（拿到名额、即将物理读）时调用：
        排队等名额期间不计数。返回记录；若任务已终态或额度用尽返回 None
        （调用方据此放弃这次派发；额度耗尽由编排线程负责终态化）。
        """
        with self._lock:
            if self.status != STATUS_RUNNING:
                return None
            if self.reads_issued >= self.params.max_reads:
                return None
            self._seq += 1
            self.reads_issued += 1
            record = {
                "seq": self._seq,
                "ref": ref.key,
                "stripe": ref.stripe,
                "role": ref.role,
                "role_cn": ROLE_CN.get(ref.role, ref.role),
                "purpose": purpose,  # primary | repair
                "delay_ms": delay_ms,
                "lane": "slow" if delay_ms > 0 else "fast",
                "status": "in_flight",
                "duration_ms": None,
                "sha256": None,
                "digest_ok": None,
                "late_ignored": False,
                "note": "",
                "dispatched_at": time.time(),
                "finished_at": None,
            }
            self.records.append(record)
            return dict(record)

    def add_withdrawn(
        self, ref: ShardRef, purpose: str, delay_ms: int, note: str
    ) -> Optional[dict[str, Any]]:
        """登记一笔在排队等名额期间到期、被撤下的读取。

        撤下的读取从未真正发出：**不占 reads_issued 次数**，只在账本留痕。
        任务已终态时不再追加（编排线程已写入终态原因）。
        """
        with self._lock:
            if self.status != STATUS_RUNNING:
                return None
            self._seq += 1
            record = {
                "seq": self._seq,
                "ref": ref.key,
                "stripe": ref.stripe,
                "role": ref.role,
                "role_cn": ROLE_CN.get(ref.role, ref.role),
                "purpose": purpose,
                "delay_ms": delay_ms,
                "lane": "slow" if delay_ms > 0 else "fast",
                "status": "withdrawn",
                "duration_ms": None,
                "sha256": None,
                "digest_ok": None,
                "late_ignored": False,
                "note": note,
                "dispatched_at": None,
                "finished_at": time.time(),
            }
            self.records.append(record)
            return dict(record)

    def finish_read(
        self,
        seq: int,
        *,
        status: str,
        duration_ms: float,
        digest: Optional[str],
        digest_ok: Optional[bool],
        note: str = "",
    ) -> None:
        """读工作线程回填物理结果；若任务已终态则标记为迟到丢弃。"""
        with self._lock:
            for rec in self.records:
                if rec["seq"] != seq:
                    continue
                rec["duration_ms"] = round(duration_ms, 2)
                rec["sha256"] = digest
                rec["digest_ok"] = digest_ok
                rec["finished_at"] = time.time()
                if self.status != STATUS_RUNNING:
                    rec["late_ignored"] = True
                    rec["physical_status"] = status
                    rec["status"] = "late_ignored"
                    rec["note"] = note or "请求已终态，该片迟到，结果已丢弃"
                else:
                    rec["status"] = status
                    rec["note"] = note
                return

    def add_rebuild(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self.rebuilds.append(entry)

    def elapsed_ms(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at or time.time()
        return max(0.0, (end - self.started_at) * 1000.0)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            records = [dict(r) for r in self.records]
            rebuilds = [dict(r) for r in self.rebuilds]
            issued = self.reads_issued
            ok_count = sum(1 for r in records if r["status"] == "ok")
            bad_count = sum(
                1 for r in records
                if r["status"] in ("digest_mismatch", "error")
            )
            late_count = sum(1 for r in records if r["late_ignored"])
            withdrawn_count = sum(1 for r in records if r["status"] == "withdrawn")
            return {
                "id": self.id,
                "status": self.status,
                "reason": self.reason,
                "reason_label": REASON_LABELS.get(self.reason or "", "") if self.reason else None,
                "message": self.message,
                "params": asdict(self.params),
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_ms": round(self.elapsed_ms(), 1),
                "reads_issued": issued,
                "reads_ok": ok_count,
                "reads_digest_bad": bad_count,
                "reads_late_ignored": late_count,
                "reads_withdrawn": withdrawn_count,
                "reconstruction_count": len(rebuilds),
                "records": records,
                "rebuilds": rebuilds,
                "result": dict(self.result) if self.result else None,
            }


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, params: RetrievalParams) -> Job:
        job = Job(params)
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def recent(self, limit: int = 10) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[:limit]


@dataclass
class ReadRequest:
    """调度器中的一次读片请求。"""

    job: Job
    archive: Archive
    ref: ShardRef
    purpose: str
    deadline_mono: float
    slow: bool
    delay_seconds: float
    corrupt: bool
    enqueued_at: float = field(default_factory=time.monotonic)
    done: threading.Event = field(default_factory=threading.Event)
    outcome: "Optional[ReadOutcome]" = None
    # 派发后由工作线程回填的账本 seq；未派发（撤下/丢弃）时为 None。
    seq: Optional[int] = None
    # 调度器状态（在 self._cond 锁内读写）：
    # assigned=True 表示已交给工作线程（可能已 begin_read 计数）；
    # expired=True 表示编排线程在派发前判定到期/终态，请求作废。
    assigned: bool = False
    expired: bool = False


@dataclass
class ReadOutcome:
    seq: Optional[int]
    key: str
    data: Optional[bytes]
    ok: bool
    digest: Optional[str]
    error: Optional[str] = None
    # ok=正常物理读结果（摘要不符也属此类，看 ok 字段）；
    # slot_timeout=等名额/在队列期间任务时限已到，读取被撤下，未发出不计数；
    # dropped=派发时任务已终态/已过期，未发出不计数；
    # quota_exhausted=派发时读片额度已用尽，未发出不计数；
    # deadline_exceeded=读已发出但任务先到截止，编排线程放弃等待；
    #   物理读后台跑完后按 late_ignored 落账；error=物理读抛出异常（已落账）。
    kind: str = "ok"


# 表示“编排线程不应再等这个结果”的调度结局。
ABANDON_KINDS = ("slot_timeout", "dropped", "quota_exhausted", "deadline_exceeded")
# 其中“读取未真正发出、不占次数”的结局。
UNISSUED_KINDS = ("slot_timeout", "dropped", "quota_exhausted")


class ReadScheduler:
    """跨任务共享的优先级读片调度器。

    * 共 ``MAX_READ_WORKERS`` 个工作线程，任何时刻物理读在途数不超过该值。
    * 两条队列：快速道（无延迟原片读、XOR 补读）优先于慢速道（注入延迟的
      慢读）；只要快速道非空，工作线程不会去取慢速请求。
    * 慢速道在途数另受 ``SLOW_INFLIGHT_CAP`` 信号量约束，因此即使慢读
      堆积，也总有 ``FAST_LANE_RESERVE`` 个线程可立即服务快速读。
    * 每个请求带任务级硬截止：等名额期间到期即撤下（不发出、不计数）；
      已发出的读不可强杀，跑完后按迟到语义只更新账本。
    """

    def __init__(
        self,
        max_workers: int = MAX_READ_WORKERS,
        slow_cap: int = SLOW_INFLIGHT_CAP,
    ) -> None:
        self.max_workers = max_workers
        self.slow_cap = slow_cap
        self._cond = threading.Condition()
        self._fast_q: deque[ReadRequest] = deque()
        self._slow_q: deque[ReadRequest] = deque()
        # 慢速道在途名额：慢读必须先取得许可才允许入待派队列。
        self._slow_permits = threading.BoundedSemaphore(slow_cap)
        self._in_flight = 0
        self._in_flight_slow = 0
        self._dispatched_total = 0
        self._withdrawn_total = 0
        self._shutdown = False
        self._workers: list[threading.Thread] = []
        for i in range(max_workers):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"cold-shard-read-{i + 1:02d}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)

    # ---- 对外接口 ----
    def issue(
        self,
        job: Job,
        archive: Archive,
        ref: ShardRef,
        purpose: str,
        deadline_mono: float,
    ) -> ReadOutcome:
        """发起一次读片并阻塞等待结局。

        可能的结局：
          * 正常物理读结果（含摘要不符，``kind='ok'``，看 ``ok`` 字段）；
          * ``kind='slot_timeout'``：等名额/在队列期间任务时限已到，读取被撤下，
            未发出、不占读片次数；
          * ``kind='dropped'``：派发时任务已终态或已过期，未发出、不占次数；
          * ``kind='quota_exhausted'``：派发时读片额度已用尽，未发出、不占次数；
          * ``kind='deadline_exceeded'``：读已发出但任务先到截止，放弃等待，
            物理读迟到后按 late_ignored 落账；
          * ``kind='error'``：物理读抛出异常（已落账）。
        """
        params = job.params
        delay_seconds = params.delay_seconds_for(ref)
        slow = delay_seconds > 0.0
        req = ReadRequest(
            job=job,
            archive=archive,
            ref=ref,
            purpose=purpose,
            deadline_mono=deadline_mono,
            slow=slow,
            delay_seconds=delay_seconds,
            corrupt=params.is_corrupt_target(ref),
        )

        acquired = False
        if slow:
            # 慢速道在途名额：在入队前等待，等待期间随时可能被任务截止/终态打断。
            while job.status == STATUS_RUNNING:
                wait_remaining = deadline_mono - time.monotonic()
                if wait_remaining <= 0:
                    break
                if self._slow_permits.acquire(timeout=min(0.25, wait_remaining)):
                    acquired = True
                    break
            if not acquired:
                self._withdraw(req, "慢读名额等待期间任务时限已到，读取未发出即撤下")
                return self._terminal(req, "slot_timeout")

        with self._cond:
            # 入队前再查一次截止（取信号量可能已耗光剩余时间）。
            if time.monotonic() >= deadline_mono or job.status != STATUS_RUNNING:
                if acquired:
                    self._slow_permits.release()
                self._withdraw(
                    req,
                    "读取排队前任务已到时限或已终态，读取未发出即撤下",
                )
                return self._terminal(req, "slot_timeout")
            if slow:
                self._slow_q.append(req)
            else:
                self._fast_q.append(req)
            self._cond.notify()

        # 已入队：等待派发与物理读，同时守住任务硬截止。
        while True:
            if req.done.is_set():
                break
            if job.status != STATUS_RUNNING:
                return self._abandon(req)
            remaining = deadline_mono - time.monotonic()
            if remaining <= 0:
                return self._abandon(req)
            if req.done.wait(timeout=min(0.25, remaining)):
                break
        assert req.outcome is not None
        return req.outcome

    def stats(self) -> dict[str, Any]:
        with self._cond:
            return {
                "max_workers": self.max_workers,
                "slow_inflight_cap": self.slow_cap,
                "fast_lane_reserve": self.max_workers - self.slow_cap,
                "in_flight": self._in_flight,
                "in_flight_slow": self._in_flight_slow,
                "in_flight_fast": self._in_flight - self._in_flight_slow,
                "queued_fast": len(self._fast_q),
                "queued_slow": len(self._slow_q),
                "dispatched_total": self._dispatched_total,
                "withdrawn_total": self._withdrawn_total,
            }

    def shutdown(self) -> None:
        with self._cond:
            self._shutdown = True
            self._cond.notify_all()

    # ---- 内部实现 ----
    def _withdraw(self, req: ReadRequest, note: str) -> None:
        added = req.job.add_withdrawn(
            req.ref,
            req.purpose,
            req.job.params.delay_ms if req.slow else 0,
            note,
        )
        if added is not None:
            with self._cond:
                self._withdrawn_total += 1
        req.outcome = ReadOutcome(
            seq=None, key=req.ref.key, data=None, ok=False, digest=None, kind="slot_timeout"
        )

    @staticmethod
    def _terminal(req: ReadRequest, kind: str) -> ReadOutcome:
        assert req.outcome is not None or kind != "ok"
        if req.outcome is None:
            req.outcome = ReadOutcome(
                seq=None, key=req.ref.key, data=None, ok=False, digest=None, kind=kind
            )
        req.done.set()
        return req.outcome

    def _pop_next(self) -> Optional[ReadRequest]:
        """取一个当前可派发的请求；快速道绝对优先。

        被编排线程标记 ``expired``、已过截止或任务已终态的请求就地跳过
        （慢读同时归还慢速名额）；这些请求的 ``withdrawn`` 账本由编排线程的
        ``_abandon`` 在标记 expired 时统一登记，工作线程只负责跳过。
        调用方持有 ``self._cond``。
        """
        now = time.monotonic()
        # 先清快速道（正常情况下快速道几乎不排队，但 32 线程全在途时仍可能短暂入队）。
        while self._fast_q:
            req = self._fast_q.popleft()
            if req.expired or now >= req.deadline_mono or req.job.status != STATUS_RUNNING:
                continue
            req.assigned = True
            return req
        # 快速道为空才考虑慢速道。
        while self._slow_q:
            req = self._slow_q.popleft()
            if req.expired or now >= req.deadline_mono or req.job.status != STATUS_RUNNING:
                self._slow_permits.release()  # 该慢读不再占用在途名额
                continue
            req.assigned = True
            return req
        return None

    def _abandon(self, req: ReadRequest) -> ReadOutcome:
        """编排线程决定不再等待该请求（任务到截止或已被终态化）。

        分两种情况：

        * 请求还在队列里（``not assigned``，从未真正发出）：标记 expired，
          本方法直接登记 ``withdrawn`` 账本（不计数）并返回 ``slot_timeout``；
          工作线程出队时若先看到它，只会跳过、由本方法保证账本与 ``done``。
        * 请求已交给工作线程（``assigned``，读已发出、已计数）：立即返回
          ``deadline_exceeded`` 让编排线程终态化任务；物理读继续在后台跑完，
          完成时 ``finish_read`` 发现任务已终态，把该记录改写为
          ``late_ignored``（迟到片只更新账本，不能翻案）。
        """
        with self._cond:
            assigned = req.assigned
            if not assigned:
                req.expired = True
        if assigned:
            return ReadOutcome(
                seq=req.seq,
                key=req.ref.key,
                data=None,
                ok=False,
                digest=None,
                kind="deadline_exceeded",
            )

        # 幂等：工作线程可能已先把该过期请求出队并补登过账本。
        if req.outcome is not None:
            return req.outcome
        note = (
            "任务已终态，排队中的读取未发出即撤下"
            if req.job.status != STATUS_RUNNING
            else "排队等读片名额期间任务时限已到，读取未发出即撤下"
        )
        added = req.job.add_withdrawn(
            req.ref,
            req.purpose,
            req.job.params.delay_ms if req.slow else 0,
            note,
        )
        if added is not None:
            with self._cond:
                self._withdrawn_total += 1
        req.outcome = ReadOutcome(
            seq=None, key=req.ref.key, data=None, ok=False, digest=None,
            kind="slot_timeout",
        )
        req.done.set()
        return req.outcome

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._shutdown:
                    req = self._pop_next()
                    if req is not None:
                        self._in_flight += 1
                        if req.slow:
                            self._in_flight_slow += 1
                        self._dispatched_total += 1
                        break
                    self._cond.wait(timeout=0.5)
                else:
                    return  # shutdown

            slow_permit_held = req.slow
            try:
                self._run_one(req)
            finally:
                with self._cond:
                    self._in_flight -= 1
                    if req.slow:
                        self._in_flight_slow -= 1
                    self._cond.notify_all()
                if slow_permit_held:
                    # 物理读结束才归还慢速名额，慢读始终按原设定延迟占位。
                    self._slow_permits.release()

    def _run_one(self, req: ReadRequest) -> None:
        job = req.job
        ref = req.ref
        # 真正发出前的最后一道闸：
        # 1) 任务时限（编排线程可能已在等待中把任务终态化）；
        # 2) 任务状态（终态任务不再发读）；
        # 3) 读片额度（原子计数；额度耗尽由编排线程终态化任务）。
        if time.monotonic() >= req.deadline_mono or job.status != STATUS_RUNNING:
            req.outcome = ReadOutcome(
                seq=None, key=ref.key, data=None, ok=False, digest=None, kind="dropped"
            )
            req.done.set()
            return

        delay_ms = job.params.delay_ms if job.params.delay_ref == ref.key else 0
        record = job.begin_read(ref, req.purpose, delay_ms)
        if record is None:
            # 没拿到账本额度：任务仍在跑说明是额度耗尽（否则是终态）。
            kind = "quota_exhausted" if job.status == STATUS_RUNNING else "dropped"
            req.outcome = ReadOutcome(
                seq=None, key=ref.key, data=None, ok=False, digest=None, kind=kind
            )
            req.done.set()
            return
        req.seq = record["seq"]

        started = time.monotonic()
        try:
            data = req.archive.read_shard(
                ref,
                delay_seconds=req.delay_seconds,
                corrupt=req.corrupt,
            )
            duration_ms = (time.monotonic() - started) * 1000
            digest = sha256_bytes(data)
            ok = req.archive.verify_digest(ref, data)
            job.finish_read(
                req.seq,
                status="ok" if ok else "digest_mismatch",
                duration_ms=duration_ms,
                digest=digest,
                digest_ok=ok,
                note="" if ok else "片摘要与清单不符，判定为坏片",
            )
            req.outcome = ReadOutcome(
                seq=req.seq, key=ref.key, data=data, ok=ok, digest=digest, kind="ok"
            )
        except Exception as exc:  # noqa: BLE001 - 任何读异常都要回传为任务失败
            duration_ms = (time.monotonic() - started) * 1000
            logger.exception("shard read failed: %s", ref.key)
            job.finish_read(
                req.seq,
                status="error",
                duration_ms=duration_ms,
                digest=None,
                digest_ok=False,
                note=f"{type(exc).__name__}: {exc}",
            )
            req.outcome = ReadOutcome(
                seq=req.seq,
                key=ref.key,
                data=None,
                ok=False,
                digest=None,
                error=str(exc),
                kind="error",
            )
        finally:
            req.done.set()


# 跨任务共享的单例调度器：被超时放弃的读取仍可在后台跑完，
# 其完成回调只负责把物理结果记为“迟到”。
READ_SCHEDULER = ReadScheduler()


def _repair_stripe(
    job: Job,
    archive: Archive,
    plan: StripePlan,
    missing_k: int,
    verified: dict[str, bytes],
    deadline_mono: float,
    scheduler: "ReadScheduler",
) -> Optional[bytes]:
    """用同条带另外两片 XOR 重建缺失的数据片，并校验重建摘要。"""
    missing_ref = ShardRef(plan.stripe, f"data{missing_k}")
    other_k = 1 - missing_k
    other_ref = ShardRef(plan.stripe, f"data{other_k}")
    parity_ref = ShardRef(plan.stripe, "parity")

    ingredients: dict[str, bytes] = {}
    for ref in (other_ref, parity_ref):
        if ref.key in verified:
            ingredients[ref.key] = verified[ref.key]
            continue
        # 补读同样走调度器快速道（除非该补读片本身被配置了延迟），
        # 慢片占满在途名额时也能立即发出。
        outcome = scheduler.issue(
            job, archive, ref, "repair", deadline_mono
        )
        if outcome.kind in ABANDON_KINDS:
            if outcome.kind == "quota_exhausted":
                job.fail(
                    "quota",
                    f"读片次数上限 {job.params.max_reads} 已用尽，无法为重建 "
                    f"{missing_ref.key} 发出补读 {ref.key}（已实发 {job.reads_issued} 片）",
                )
            elif job.status == STATUS_RUNNING:
                job.fail(
                    "timeout",
                    f"重建 {missing_ref.key} 所需补读 {ref.key} 未能在时限内发出/返回，"
                    "请求不可下载",
                )
            return None
        if outcome.error is not None:
            job.fail("read_error", f"重建补读 {ref.key} 失败：{outcome.error}")
            return None
        if not outcome.ok or outcome.data is None:
            job.fail(
                "unrecoverable",
                f"重建 {missing_ref.key} 还需 {ref.key}，但该片摘要校验失败，"
                "2 数据 + 1 XOR 体制下无法重建",
            )
            return None
        ingredients[ref.key] = outcome.data
        verified[ref.key] = outcome.data

    other_data = ingredients[other_ref.key]
    parity = ingredients[parity_ref.key]
    rebuilt = xor_bytes(other_data, parity)

    digest = sha256_bytes(rebuilt)
    expected = archive.expected_digest(missing_ref)
    digest_ok = digest == expected
    job.add_rebuild(
        {
            "seq": len(job.rebuilds) + 1,
            "ref": missing_ref.key,
            "stripe": plan.stripe,
            "role": missing_ref.role,
            "role_cn": ROLE_CN[missing_ref.role],
            "inputs": [other_ref.key, parity_ref.key],
            "method": f"{other_ref.key} XOR {parity_ref.key}",
            "sha256": digest,
            "expected_sha256": expected,
            "digest_ok": digest_ok,
            "at": time.time(),
        }
    )
    if not digest_ok:
        job.fail(
            "verify_failed",
            f"XOR 重建片 {missing_ref.key} 的摘要 {digest[:16]}… 与清单不符",
        )
        return None
    logger.info("job %s rebuilt %s successfully", job.id, missing_ref.key)
    return rebuilt


def _execute(job: Job, archive: Archive, scheduler: "ReadScheduler") -> None:
    job.mark_running()
    started_mono = time.monotonic()
    deadline_mono = started_mono + job.params.time_limit

    try:
        plans = build_plan(archive, job.params.start, job.params.end)
        verified: dict[str, bytes] = {}

        # 按条带、按数据片顺序取回必需原片；坏片立即在额度内重建。
        for plan in plans:
            if job.status != STATUS_RUNNING:
                return
            for need in plan.needs:
                if job.status != STATUS_RUNNING:
                    return
                ref = need.ref
                key = ref.key
                if key in verified:
                    continue

                outcome = scheduler.issue(
                    job, archive, ref, "primary", deadline_mono
                )
                if outcome.kind in ABANDON_KINDS:
                    # 读取未能在时限内完成（或未发出）；按原因终态化。
                    if outcome.kind == "quota_exhausted":
                        job.fail(
                            "quota",
                            f"读片次数上限 {job.params.max_reads} 已用尽，无法发出读取 "
                            f"{ref.key}（已实发 {job.reads_issued} 片）",
                        )
                    elif job.status == STATUS_RUNNING:
                        job.fail(
                            "timeout",
                            f"等待读片名额/返回超过取回时限 {job.params.time_limit:g} 秒，"
                            f"{ref.key} 未能在时限内完成；已发出的迟到结果将被丢弃，"
                            "请求不可下载",
                        )
                    return
                if outcome.kind == "error":
                    job.fail("read_error", f"读取 {ref.key} 失败：{outcome.error}")
                    return
                if outcome.ok and outcome.data is not None:
                    verified[key] = outcome.data
                    continue

                # 原片摘要不符（模拟损坏）：走 XOR 重建。
                missing_k = 0 if ref.role == "data0" else 1
                rebuilt = _repair_stripe(
                    job, archive, plan, missing_k, verified, deadline_mono,
                    scheduler,
                )
                if rebuilt is None:
                    return
                verified[key] = rebuilt

        if job.status != STATUS_RUNNING:
            return

        # 组装请求区间的完整字节（按片内偏移拷贝）。
        result = bytearray(job.params.length)
        for plan in plans:
            for need in plan.needs:
                shard_data = verified[need.ref.key]
                k_offset = 0 if need.ref.role == "data0" else archive.shard_size
                shard_global_start = plan.stripe * archive.stripe_size + k_offset
                dst = shard_global_start + need.req_lo - job.params.start
                src_lo = need.req_lo
                src_hi = need.req_hi
                result[dst : dst + (src_hi - src_lo)] = shard_data[src_lo:src_hi]

        result_bytes = bytes(result)
        result_sha = sha256_bytes(result_bytes)
        source_sha = archive.source_slice_digest(job.params.start, job.params.end)

        if result_sha != source_sha:
            job.fail(
                "verify_failed",
                "组装结果与只读原片对应区间的 SHA-256 不一致，拒绝交付",
            )
            return

        job.succeed(result_bytes, result_sha, source_sha)
        logger.info(
            "job %s ready: range=[%d,%d) reads=%d elapsed=%.0fms",
            job.id,
            job.params.start,
            job.params.end,
            job.reads_issued,
            job.elapsed_ms(),
        )
    except Exception as exc:  # noqa: BLE001 - 兜底，保证任务一定进入终态
        logger.exception("job %s crashed", job.id)
        job.fail("internal", f"引擎异常：{type(exc).__name__}: {exc}")


def run_job(
    job: Job,
    archive: Archive,
    scheduler: "Optional[ReadScheduler]" = None,
) -> None:
    """后台线程入口。"""
    _execute(job, archive, scheduler or READ_SCHEDULER)
