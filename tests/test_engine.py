"""引擎直连自测：用小型临时归档验证跨条带、重建、限额、迟到语义与读片调度。

运行：python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from app.archive_builder import build_archive
from app.engine import (
    Job,
    JobStore,
    MAX_READ_WORKERS,
    READ_SCHEDULER,
    ReadScheduler,
    RetrievalParams,
    run_job,
)
from app.storage import Archive, ShardRef, sha256_bytes


class EngineTestBase(unittest.TestCase):
    SHARD = 1024
    STRIPES = 4

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "archive"
        build_archive(self.root, shard_size=self.SHARD, stripe_count=self.STRIPES)
        self.archive = Archive(self.root)
        self.store = JobStore()
        self.S = 2 * self.SHARD
        self.V = self.STRIPES * self.S

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def execute_job(self, params: RetrievalParams) -> Job:
        job = self.store.create(params)
        run_job(job, self.archive)
        return job

    def params(self, **kw) -> RetrievalParams:
        defaults = dict(
            start=0, end=self.SHARD, time_limit=5.0, max_reads=12,
            delay_ref=None, delay_ms=0, corrupt_ref=None,
        )
        defaults.update(kw)
        return RetrievalParams(**defaults)

    def source_slice(self, start: int, end: int) -> bytes:
        return self.archive.read_source_slice(start, end)


class TestCrossStrip(EngineTestBase):
    def test_cross_strip_six_shards(self) -> None:
        # start = 片边界（条带0 data1 起点），end = 条带3 data0 末尾
        start, end = self.SHARD, 3 * self.S + self.SHARD
        job = self.execute_job(self.params(start=start, end=end))
        d = job.to_dict()
        self.assertEqual("ready", d["status"], msg=d.get("message"))
        self.assertEqual(6, d["reads_issued"])
        self.assertEqual(
            ["0:data1", "1:data0", "1:data1", "2:data0", "2:data1", "3:data0"],
            [r["ref"] for r in d["records"]],
        )
        self.assertEqual(0, d["reconstruction_count"])
        self.assertTrue(all(r["digest_ok"] for r in d["records"]))
        self.assertEqual(job.result_bytes, self.source_slice(start, end))
        self.assertEqual(sha256_bytes(job.result_bytes), d["result"]["sha256"])


class TestRebuild(EngineTestBase):
    def test_corrupt_data_shard_rebuilt(self) -> None:
        stripe = 2
        start, end = stripe * self.S, stripe * self.S + self.SHARD
        job = self.execute_job(self.params(start=start, end=end, max_reads=4,
                                   corrupt_ref=f"{stripe}:data0"))
        d = job.to_dict()
        self.assertEqual("ready", d["status"], msg=d.get("message"))
        self.assertEqual(3, d["reads_issued"])
        self.assertEqual(
            [f"{stripe}:data0", f"{stripe}:data1", f"{stripe}:parity"],
            [r["ref"] for r in d["records"]],
        )
        self.assertEqual("digest_mismatch", d["records"][0]["status"])
        self.assertEqual(1, d["reconstruction_count"])
        rb = d["rebuilds"][0]
        self.assertTrue(rb["digest_ok"])
        self.assertEqual(rb["sha256"], self.archive.expected_digest(ShardRef(stripe, "data0")))
        self.assertEqual(job.result_bytes, self.source_slice(start, end))
        # 下载闸门
        self.assertIsNotNone(job.result_bytes)


class TestQuota(EngineTestBase):
    def test_quota_blocks_repair(self) -> None:
        stripe = 2
        start, end = stripe * self.S, stripe * self.S + self.SHARD
        job = self.execute_job(self.params(start=start, end=end, max_reads=2,
                                   corrupt_ref=f"{stripe}:data0"))
        d = job.to_dict()
        self.assertEqual("failed", d["status"])
        self.assertEqual("quota", d["reason"])
        self.assertEqual(2, d["reads_issued"])
        self.assertIsNone(job.result_bytes)

    def test_quota_below_primary_count(self) -> None:
        # 跨 3 个条带满覆盖需要 6 个原片，上限 3：发出 3 片后无法取齐
        start, end = 0, 3 * self.S
        job = self.execute_job(self.params(start=start, end=end, max_reads=3))
        d = job.to_dict()
        self.assertEqual("failed", d["status"])
        self.assertEqual("quota", d["reason"])
        self.assertEqual(3, d["reads_issued"])


class TestDeadlineLate(EngineTestBase):
    def test_timeout_then_late_shard_ignored(self) -> None:
        stripe = 3
        ref = f"{stripe}:data0"
        start, end = stripe * self.S, stripe * self.S + self.SHARD
        job = self.execute_job(self.params(start=start, end=end, time_limit=0.1,
                                   max_reads=4, delay_ref=ref, delay_ms=400))
        d = job.to_dict()
        self.assertEqual("failed", d["status"])
        self.assertEqual("timeout", d["reason"])
        self.assertEqual(1, d["reads_issued"])

        # 等待被放弃的延迟读在后台跑完并回填迟到标记
        deadline = time.monotonic() + 5
        late = False
        while time.monotonic() < deadline:
            d = job.to_dict()
            if any(r["late_ignored"] for r in d["records"]):
                late = True
                break
            time.sleep(0.05)
        self.assertTrue(late, "迟到读未被标记 late_ignored")
        d = job.to_dict()
        self.assertEqual("failed", d["status"])
        self.assertEqual("timeout", d["reason"])
        self.assertEqual(1, d["reads_issued"])
        self.assertIsNone(job.result_bytes)


class TestParamValidation(unittest.TestCase):
    def test_from_mapping_rejects_bad(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            build_archive(root, shard_size=512, stripe_count=2)
            archive = Archive(root)
            with self.assertRaises(ValueError):
                RetrievalParams.from_mapping(
                    {"start": "10", "end": "5", "time_limit": "1"}, archive)
            with self.assertRaises(ValueError):
                RetrievalParams.from_mapping(
                    {"start": "0", "end": "999999", "time_limit": "1"}, archive)
            with self.assertRaises(ValueError):
                RetrievalParams.from_mapping(
                    {"start": "0", "end": "10", "time_limit": "1", "max_reads": "0"},
                    archive)
            with self.assertRaises(ValueError):
                RetrievalParams.from_mapping(
                    {"start": "0", "end": "10", "time_limit": "1", "corrupt_ref": "x:data0"},
                    archive)

    def test_defaults_ok(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "archive"
            build_archive(root, shard_size=512, stripe_count=2)
            archive = Archive(root)
            p = RetrievalParams.from_mapping({"start": "0", "end": "512"}, archive)
            self.assertEqual(5.0, p.time_limit)
            self.assertEqual(8, p.max_reads)


class TestSchedulerIsolation(unittest.TestCase):
    """读片调度器：独立实例，避免与全局单例的后台慢读互相干扰。"""

    SHARD = 1024
    STRIPES = 4
    SLOW = 32          # 与线程总数相等的慢读，足以把旧 FIFO 池完全占满
    SLOW_MS = 1500

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "archive"
        build_archive(self.root, shard_size=self.SHARD, stripe_count=self.STRIPES)
        self.archive = Archive(self.root)
        self.store = JobStore()
        self.S = 2 * self.SHARD
        self.sched = ReadScheduler()  # 独立 32 线程调度器

    def tearDown(self) -> None:
        self.sched.shutdown()
        self.tmp.cleanup()

    def params(self, **kw) -> RetrievalParams:
        defaults = dict(
            start=0, end=self.SHARD, time_limit=5.0, max_reads=12,
            delay_ref=None, delay_ms=0, corrupt_ref=None,
        )
        defaults.update(kw)
        return RetrievalParams(**defaults)

    def run_async(self, params: RetrievalParams) -> tuple[Job, threading.Thread]:
        job = self.store.create(params)
        t = threading.Thread(
            target=run_job, args=(job, self.archive, self.sched), daemon=True
        )
        t.start()
        return job, t

    def wait_terminal(self, job: Job, timeout: float = 20.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            d = job.to_dict()
            if d["status"] in ("ready", "failed"):
                return d
            time.sleep(0.02)
        raise AssertionError(f"job {job.id} 未在 {timeout}s 内终态: {job.to_dict()['status']}")

    def _flood_slow(self, count: int) -> list[tuple[Job, threading.Thread]]:
        """发起 count 个“慢读”任务：每个任务的唯一原片带 SLOW_MS 延迟。"""
        running = []
        for i in range(count):
            stripe = i % self.STRIPES
            ref = f"{stripe}:data0"
            p = self.params(
                start=stripe * self.S,
                end=stripe * self.S + self.SHARD,
                time_limit=10.0,
                max_reads=4,
                delay_ref=ref,
                delay_ms=self.SLOW_MS,
            )
            running.append(self.run_async(p))
        return running

    def test_worker_total_capped_at_32(self) -> None:
        # 灌入多于线程数的慢读，任何时刻在途物理读都不得超过 32，慢道在途 <= 30。
        slow = self._flood_slow(self.SLOW + 5)
        try:
            deadline = time.monotonic() + 2.0
            max_inflight = 0
            max_slow = 0
            while time.monotonic() < deadline:
                st = self.sched.stats()
                max_inflight = max(max_inflight, st["in_flight"])
                max_slow = max(max_slow, st["in_flight_slow"])
                time.sleep(0.01)
            self.assertLessEqual(max_inflight, MAX_READ_WORKERS)
            self.assertLessEqual(max_slow, MAX_READ_WORKERS - 2)
        finally:
            for job, t in slow:
                t.join(timeout=10)
        for job, _t in slow:
            self.assertEqual("ready", job.to_dict()["status"], msg=job.to_dict().get("message"))

    def test_fast_retrieval_not_starved_by_32_slow_reads(self) -> None:
        # 复现缺陷场景：32 个慢读占满旧线程池后，后发的无延迟取回也会超时。
        slow = self._flood_slow(self.SLOW)
        # 等慢读全部进入在途（旧实现此刻线程池已被 32 个睡眠读占死）。
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            st = self.sched.stats()
            if st["in_flight_slow"] >= self.sched.slow_cap:
                break
            time.sleep(0.02)
        self.assertGreaterEqual(self.sched.stats()["in_flight_slow"], self.sched.slow_cap)

        # 后发：跨 4 条带、6 个无延迟数据片，时限 2s（远小于慢读 1.5s 的剩余等待）。
        fast_p = self.params(
            start=self.SHARD, end=3 * self.S + self.SHARD,
            time_limit=2.0, max_reads=12,
        )
        fast_job, fast_thread = self.run_async(fast_p)
        t0 = time.monotonic()
        d = self.wait_terminal(fast_job, timeout=5.0)
        wall = time.monotonic() - t0
        try:
            self.assertEqual("ready", d["status"], msg=d.get("message"))
            self.assertEqual(6, d["reads_issued"])
            self.assertEqual(0, d["reads_withdrawn"])
            # 无延迟读走快速道，应在毫秒级完成，绝不等慢读让路。
            self.assertLess(wall, 0.5, f"快速取回被慢读阻塞 {wall:.3f}s")
            self.assertEqual(
                fast_job.result_bytes,
                self.archive.read_source_slice(fast_p.start, fast_p.end),
            )
        finally:
            fast_thread.join(timeout=5)
            for job, t in slow:
                t.join(timeout=10)

    def test_repair_reads_issue_while_slow_shards_hold_workers(self) -> None:
        # 慢读占满慢道在途名额；此时坏片重建所需的无延迟补读也必须能发出。
        slow = self._flood_slow(self.SLOW)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if self.sched.stats()["in_flight_slow"] >= self.sched.slow_cap:
                break
            time.sleep(0.02)

        stripe = 1
        corrupt = f"{stripe}:data0"
        repair_p = self.params(
            start=stripe * self.S, end=stripe * self.S + self.SHARD,
            time_limit=2.0, max_reads=4, corrupt_ref=corrupt,
        )
        repair_job, repair_thread = self.run_async(repair_p)
        d = self.wait_terminal(repair_job, timeout=5.0)
        try:
            self.assertEqual("ready", d["status"], msg=d.get("message"))
            # 坏原片 + data1 补读 + parity 补读，全部走快速道即时发出。
            self.assertEqual(3, d["reads_issued"])
            self.assertEqual(
                [corrupt, f"{stripe}:data1", f"{stripe}:parity"],
                [r["ref"] for r in d["records"] if r["status"] != "withdrawn"],
            )
            self.assertEqual(1, d["reconstruction_count"])
            self.assertEqual(
                repair_job.result_bytes,
                self.archive.read_source_slice(repair_p.start, repair_p.end),
            )
        finally:
            repair_thread.join(timeout=5)
            for job, t in slow:
                t.join(timeout=10)

    def test_queued_read_expiring_is_withdrawn_and_not_counted(self) -> None:
        # 独立小调度器 + 单慢道名额，制造“排队等名额”的慢读，让它在等到前到期。
        sched = ReadScheduler(max_workers=4, slow_cap=1)
        try:
            stripe = 0
            ref = f"{stripe}:data0"
            # 第一个慢读占住唯一慢道名额（时限足够长，会跑完）。
            holder_p = self.params(
                time_limit=10.0, max_reads=2,
                delay_ref=ref, delay_ms=800,
            )
            holder_job = self.store.create(holder_p)
            holder_t = threading.Thread(
                target=run_job, args=(holder_job, self.archive, sched), daemon=True
            )
            holder_t.start()
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if sched.stats()["in_flight_slow"] == 1:
                    break
                time.sleep(0.02)

            # 第二个慢读只能排队；给 0.15s 时限，它必然在名额到手前到期。
            wait_p = self.params(
                time_limit=0.15, max_reads=4,
                delay_ref=ref, delay_ms=800,
            )
            wait_job = self.store.create(wait_p)
            t0 = time.monotonic()
            run_job(wait_job, self.archive, sched)
            wall = time.monotonic() - t0
            d = wait_job.to_dict()
            self.assertEqual("failed", d["status"])
            self.assertEqual("timeout", d["reason"])
            self.assertLess(wall, 1.0, "超时任务应在时限附近终态，不能等满慢读延迟")
            # 该读从未发出：实发计数为 0，但账本留有 withdrawn 记录。
            self.assertEqual(0, d["reads_issued"])
            self.assertEqual(1, d["reads_withdrawn"])
            self.assertEqual("withdrawn", d["records"][0]["status"])
            self.assertIsNone(wait_job.result_bytes)

            holder_t.join(timeout=10)
            self.assertEqual("ready", holder_job.to_dict()["status"])
        finally:
            sched.shutdown()


class TestGlobalSchedulerLateLedger(EngineTestBase):
    """全局单例调度器上的迟到片账本语义（与旧实现行为对齐）。"""

    def test_inflight_slow_read_becomes_late_ignored_after_timeout(self) -> None:
        stripe = 3
        ref = f"{stripe}:data0"
        start, end = stripe * self.S, stripe * self.S + self.SHARD
        job = self.execute_job(self.params(
            start=start, end=end, time_limit=0.1, max_reads=4,
            delay_ref=ref, delay_ms=400,
        ))
        d = job.to_dict()
        self.assertEqual("failed", d["status"])
        self.assertEqual("timeout", d["reason"])
        # 读已真正发出并计数。
        self.assertEqual(1, d["reads_issued"])
        self.assertEqual(0, d["reads_withdrawn"])

        deadline = time.monotonic() + 5
        late = False
        while time.monotonic() < deadline:
            d = job.to_dict()
            if any(r["late_ignored"] for r in d["records"]):
                late = True
                break
            time.sleep(0.05)
        self.assertTrue(late, "迟到读未被标记 late_ignored")
        d = job.to_dict()
        # 迟到只更新账本：状态不翻案、计数不增加、不可下载。
        self.assertEqual("failed", d["status"])
        self.assertEqual("timeout", d["reason"])
        self.assertEqual(1, d["reads_issued"])
        self.assertIsNone(job.result_bytes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
