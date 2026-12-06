#!/usr/bin/env python3
"""冷库取回台端到端自测（仅用 Python 标准库）。

覆盖交付要求的核心场景 + 迟到片语义 + 读片调度修复：

  A. 跨条带读取：区间跨越 4 个条带、恰好 6 个数据片，全部原片摘要通过，
     下载字节与任务结果摘要一致（引擎同时与只读原片区间比对）。
  B. 坏片重建：仅取条带 5 的 data0，注入损坏 -> 原片摘要不符 ->
     补读 data1 + parity，XOR 重建并通过摘要；总实发 3 读。
  C. 限额失败：同场景把上限设为 2 -> 发出原片 + 1 片修复读后额度耗尽，
     任务 failed/quota，下载接口 409。
  D. 时限 + 迟到片：条带 7 data0 延迟 2s、时限 1s -> failed/timeout；
     等迟到读回填后，任务仍 failed、下载仍 409、读片数不再增加。
  E. 参数校验：非法区间 POST /api/jobs 返回 400。
  F. 读片调度修复（本版重点）：
     F1 32 个模拟慢读同时占满慢车道（每片 1.5s 延迟），后发的无延迟
        取回仍在自己的短时限内 ready（快速道保留 2 个工作线程）。
     F2 同样负载下，坏片重建所需的无延迟补读（data1/parity）也能即时发出。
     F3 慢读在队列里等名额期间任务到期：该读未发出、reads_issued 不增加，
        账本留 withdrawn 记录，任务 failed/timeout 且下载 409。
     F4 调度器在途物理读任何时刻不超过 32，慢车道在途不超过 30。

用法：
    python3 scripts/selftest.py [BASE_URL]
    BASE_URL 也可用环境变量；默认 http://localhost:8080（docker compose 映射口）。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Optional

BASE = os.environ.get("BASE_URL", sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080").rstrip("/")

PASS = 0
FAIL = 0
FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        FAILURES.append(f"{name} :: {detail}")
        print(f"  [FAIL] {name} -- {detail}")


def http_request(method: str, path: str, body: Optional[dict[str, Any]] = None,
                 timeout: float = 15.0) -> tuple[int, dict[str, str], bytes]:
    url = BASE + path
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers or {}), exc.read()


def json_request(method: str, path: str, body: Optional[dict[str, Any]] = None,
                 timeout: float = 15.0) -> tuple[int, Any]:
    status, _headers, raw = http_request(method, path, body, timeout=timeout)
    try:
        return status, json.loads(raw.decode("utf-8")) if raw else None
    except json.JSONDecodeError:
        return status, {"_raw": raw[:300].decode("utf-8", "replace")}


def create_job(params: dict[str, Any]) -> str:
    status, payload = json_request("POST", "/api/jobs", params)
    if status != 201 or not payload.get("job_id"):
        raise RuntimeError(f"创建任务失败 HTTP {status}: {payload}")
    return payload["job_id"]


def wait_job(job_id: str, timeout_s: float = 30.0,
             terminal: tuple[str, ...] = ("ready", "failed")) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status, job = json_request("GET", f"/api/jobs/{job_id}")
        if status != 200:
            raise RuntimeError(f"轮询任务失败 HTTP {status}: {job}")
        last = job
        if job.get("status") in terminal:
            return job
        time.sleep(0.2)
    raise AssertionError(f"任务 {job_id} 在 {timeout_s}s 内未终态，最后状态: {json.dumps(last, ensure_ascii=False)[:800]}")


def download(job_id: str) -> tuple[int, bytes, dict[str, str]]:
    status, headers, raw = http_request("GET", f"/jobs/{job_id}/download", timeout=20)
    return status, raw, headers


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    print(f"=== 冷库取回台自测  BASE={BASE}  时间={time.strftime('%Y-%m-%d %H:%M:%S')} ===")

    # ---- 0. 健康检查 / 归档信息 / 首页 ----
    print("\n[0] 基础端点")
    status, health = json_request("GET", "/api/health")
    check("GET /api/health -> 200", status == 200 and health.get("ok") is True, f"status={status} body={health}")

    status, arch = json_request("GET", "/api/archive")
    check("GET /api/archive -> 200", status == 200, f"status={status}")
    if status != 200:
        print("归档信息不可用，终止自测")
        return 2

    K = int(arch["shard_size"])
    S = int(arch["stripe_size"])
    N = int(arch["stripe_count"])
    V = int(arch["video_size"])
    shard_list = arch["shards"]
    shards = {s["key"]: s for s in shard_list}
    check("归档几何: 片长 64KiB / 条带=2片 / 录像=N*2*K",
          K == 65536 and S == 2 * K and V == N * 2 * K,
          f"K={K} S={S} N={N} V={V}")
    check("片清单数量 = 3*N 且每片有 sha256",
          len(shard_list) == 3 * N and all(len(s.get("sha256", "")) == 64 for s in shard_list),
          f"shards={len(shard_list)}")

    status, _h, index_html = http_request("GET", "/")
    check("GET / 取回页 -> 200 且含表单", status == 200 and "字节区间" in index_html.decode("utf-8", "replace"),
          f"status={status}")
    status, _h, arch_html = http_request("GET", "/archive")
    check("GET /archive 摘要页 -> 200 且含 manifest 摘要",
          status == 200 and b"SHA-256" in arch_html, f"status={status}")

    # ---- A. 跨条带读取 ----
    print("\n[A] 跨条带读取（默认预设区间，期望 6 个原片读取）")
    a_start, a_end = K, 3 * S + K  # 6 个连续数据片
    expected_refs = [
        "0:data1",
        "1:data0", "1:data1",
        "2:data0", "2:data1",
        "3:data0",
    ]
    jid_a = create_job({
        "start": a_start, "end": a_end,
        "time_limit": 10, "max_reads": 12,
    })
    job_a = wait_job(jid_a, timeout_s=25)
    check("A1 任务 ready", job_a["status"] == "ready",
          f"status={job_a['status']} reason={job_a.get('reason')} msg={job_a.get('message')}")
    check("A2 实发读片数 == 6", job_a["reads_issued"] == 6,
          f"reads_issued={job_a['reads_issued']} records={[r['ref'] for r in job_a['records']]}")
    check("A3 读取片序列与计划一致",
          [r["ref"] for r in job_a["records"]] == expected_refs,
          f"actual={[r['ref'] for r in job_a['records']]}")
    check("A4 全部原片摘要通过、无重建",
          job_a["reads_ok"] == 6 and job_a["reconstruction_count"] == 0
          and all(r["status"] == "ok" and r["digest_ok"] for r in job_a["records"]),
          json.dumps(job_a["records"], ensure_ascii=False)[:600])
    res_a = job_a.get("result") or {}
    check("A5 结果长度 == 区间长度", res_a.get("length") == a_end - a_start == 6 * K,
          f"result={res_a}")
    check("A6 组装摘要 == 引擎计算的原片区间摘要",
          res_a.get("sha256") == res_a.get("source_slice_sha256") and res_a.get("match_source") is True,
          f"result={res_a}")
    dl_status, dl_bytes, dl_headers = download(jid_a)
    check("A7 下载 -> 200 且字节 SHA-256 与任务结果一致",
          dl_status == 200 and sha256_hex(dl_bytes) == res_a.get("sha256")
          and len(dl_bytes) == a_end - a_start,
          f"status={dl_status} len={len(dl_bytes)} sha={sha256_hex(dl_bytes)[:16]}")
    check("A8 下载头带文件名与结果摘要",
          "attachment" in dl_headers.get("Content-Disposition", "")
          and dl_headers.get("X-Result-Sha256") == res_a.get("sha256"),
          str({k: v for k, v in dl_headers.items() if k.lower().startswith(('content-disposition', 'x-result'))}))
    print(f"      用时 {job_a['elapsed_ms']} ms，下载 {len(dl_bytes)} B")

    # ---- B. 坏片重建 ----
    print("\n[B] 坏片 XOR 重建（条带5 data0 损坏，期望 3 读 + 1 重建）")
    b_stripe = 5
    b_start, b_end = b_stripe * S, b_stripe * S + K
    corrupt_ref = f"{b_stripe}:data0"
    jid_b = create_job({
        "start": b_start, "end": b_end,
        "time_limit": 10, "max_reads": 4,
        "corrupt_ref": corrupt_ref,
    })
    job_b = wait_job(jid_b, timeout_s=25)
    check("B1 任务 ready（额度内重建成功）", job_b["status"] == "ready",
          f"status={job_b['status']} reason={job_b.get('reason')} msg={job_b.get('message')}")
    check("B2 实发读片数 == 3（坏原片 + data1 + parity）", job_b["reads_issued"] == 3,
          f"reads={job_b['reads_issued']} refs={[r['ref'] for r in job_b['records']]}")
    recs_b = job_b["records"]
    check("B3 首片为损坏目标且摘要不符",
          recs_b[0]["ref"] == corrupt_ref and recs_b[0]["status"] == "digest_mismatch"
          and recs_b[0]["digest_ok"] is False,
          json.dumps(recs_b[0], ensure_ascii=False)[:400])
    check("B4 修复读为 5:data1 与 5:parity 且摘要通过",
          [r["ref"] for r in recs_b[1:]] == [f"{b_stripe}:data1", f"{b_stripe}:parity"]
          and all(r["status"] == "ok" and r["digest_ok"] for r in recs_b[1:]),
          json.dumps(recs_b[1:], ensure_ascii=False)[:400])
    check("B5 存在 1 条重建记录且重建摘要通过",
          job_b["reconstruction_count"] == 1
          and job_b["rebuilds"][0]["ref"] == corrupt_ref
          and job_b["rebuilds"][0]["digest_ok"] is True
          and job_b["rebuilds"][0]["sha256"] == job_b["rebuilds"][0]["expected_sha256"],
          json.dumps(job_b["rebuilds"], ensure_ascii=False)[:500])
    res_b = job_b.get("result") or {}
    check("B6 重建后组装结果与原片区间一致",
          res_b.get("match_source") is True and res_b.get("length") == K, f"result={res_b}")
    dl_status_b, dl_bytes_b, _ = download(jid_b)
    b_download_sha = sha256_hex(dl_bytes_b)
    b_manifest_sha = shards[corrupt_ref]["sha256"]
    check("B7 下载 200；下载字节 = 任务结果 = 清单中被损坏原片的摘要（重建还原）",
          dl_status_b == 200 and b_download_sha == res_b.get("sha256") == b_manifest_sha,
          f"dl={dl_status_b} sha={b_download_sha[:16]} "
          f"result={str(res_b.get('sha256'))[:16]} manifest={b_manifest_sha[:16]}")
    print(f"      用时 {job_b['elapsed_ms']} ms")

    # ---- C. 限额失败 ----
    print("\n[C] 读片次数上限失败（同坏片，max_reads=2）")
    jid_c = create_job({
        "start": b_start, "end": b_end,
        "time_limit": 10, "max_reads": 2,
        "corrupt_ref": corrupt_ref,
    })
    job_c = wait_job(jid_c, timeout_s=25)
    check("C1 任务 failed 且原因 quota",
          job_c["status"] == "failed" and job_c["reason"] == "quota",
          f"status={job_c['status']} reason={job_c.get('reason')} msg={job_c.get('message')}")
    check("C2 实发读片数 == 2（坏原片 + 1 片修复读）", job_c["reads_issued"] == 2,
          f"reads={job_c['reads_issued']} refs={[r['ref'] for r in job_c['records']]}")
    check("C3 无重建成功记录", job_c["reconstruction_count"] == 0,
          f"rebuilds={job_c['rebuilds']}")
    check("C4 失败信息提及上限", "上限" in (job_c.get("message") or ""), f"msg={job_c.get('message')}")
    dl_status_c, dl_bytes_c, _ = download(jid_c)
    check("C5 下载闸门拒绝 -> HTTP 409", dl_status_c == 409,
          f"status={dl_status_c} body={dl_bytes_c[:200]!r}")
    status, err_c = json_request("GET", f"/api/jobs/{jid_c}")
    check("C6 事后查询仍为 failed（不可翻案）",
          status == 200 and err_c.get("status") == "failed" and err_c.get("reason") == "quota",
          f"status={status} job={err_c}")

    # ---- D. 时限 + 迟到片 ----
    print("\n[D] 取回时限与迟到片（条带7 data0 延迟 2000ms，时限 1s）")
    d_stripe = 7
    d_ref = f"{d_stripe}:data0"
    d_start, d_end = d_stripe * S, d_stripe * S + K
    t_d0 = time.monotonic()
    jid_d = create_job({
        "start": d_start, "end": d_end,
        "time_limit": 1, "max_reads": 4,
        "delay_ref": d_ref, "delay_ms": 2000,
    })
    job_d = wait_job(jid_d, timeout_s=10)
    wall_fail = time.monotonic() - t_d0
    check("D1 任务 failed 且原因 timeout",
          job_d["status"] == "failed" and job_d["reason"] == "timeout",
          f"status={job_d['status']} reason={job_d.get('reason')} msg={job_d.get('message')}")
    check("D2 失败在时限附近（< 2.5s，没有等满 2s 延迟）", wall_fail < 2.5,
          f"wall_to_terminal={wall_fail:.2f}s elapsed_ms={job_d['elapsed_ms']}")
    check("D3 已发出的 1 次读取计入次数", job_d["reads_issued"] == 1,
          f"reads={job_d['reads_issued']}")
    dl_status_d1, _b, _h = download(jid_d)
    check("D4 失败当下下载 -> 409", dl_status_d1 == 409, f"status={dl_status_d1}")

    # 等待后台迟到读（约 2s）回填，然后验证终态不被改变
    late_seen = False
    job_d_late = job_d
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        status, job_d_late = json_request("GET", f"/api/jobs/{jid_d}")
        recs = job_d_late.get("records", [])
        if any(r.get("late_ignored") for r in recs):
            late_seen = True
            break
        time.sleep(0.25)
    check("D5 迟到读完成并被标记 late_ignored", late_seen,
          f"records={json.dumps(job_d_late.get('records'), ensure_ascii=False)[:600]}")
    check("D6 迟到后任务仍是 failed/timeout",
          job_d_late["status"] == "failed" and job_d_late["reason"] == "timeout",
          f"status={job_d_late['status']} reason={job_d_late['reason']}")
    check("D7 迟到没有增加读片计数（仍为 1）", job_d_late["reads_issued"] == 1,
          f"reads={job_d_late['reads_issued']}")
    dl_status_d2, dl_bytes_d2, _ = download(jid_d)
    check("D8 迟到片到达后下载仍为 409（不能翻案）", dl_status_d2 == 409,
          f"status={dl_status_d2} body={dl_bytes_d2[:200]!r}")

    # ---- E. 参数校验 ----
    print("\n[E] 参数校验")
    status, bad = json_request("POST", "/api/jobs", {"start": 100, "end": 50, "time_limit": 1})
    check("E1 start>=end -> 400", status == 400 and "区间" in json.dumps(bad, ensure_ascii=False),
          f"status={status} body={bad}")
    status, bad = json_request("POST", "/api/jobs", {"start": 0, "end": V + 1, "time_limit": 1})
    check("E2 超出录像大小 -> 400", status == 400, f"status={status} body={bad}")
    status, bad = json_request("POST", "/api/jobs", {"start": 0, "end": 10, "time_limit": 1, "max_reads": 0})
    check("E3 max_reads=0 -> 400", status == 400, f"status={status} body={bad}")
    status, bad = json_request("POST", "/api/jobs", {"start": 0, "end": 10, "time_limit": 1, "corrupt_ref": "99:data0"})
    check("E4 非法片标识 -> 400", status == 400, f"status={status} body={bad}")
    status, _h, _b = http_request("GET", "/api/jobs/does-not-exist")
    check("E5 未知任务 -> 404", status == 404, f"status={status}")

    # ---- F. 读片调度修复（慢读重叠 / 坏片补读 / 超时撤下 / 线程上限）----
    print("\n[F] 读片调度：32 慢读占满慢车道，后发无延迟取回与坏片补读")
    status, sched0 = json_request("GET", "/api/scheduler")
    check("F0 调度器基线：32 线程 / 慢道在途上限 30 / 快速道保留 2",
          status == 200 and sched0["scheduler"]["max_workers"] == 32
          and sched0["scheduler"]["slow_inflight_cap"] == 30
          and sched0["scheduler"]["fast_lane_reserve"] == 2,
          f"body={sched0}")

    # 32 个慢读任务：每个任务唯一原片带 1500ms 延迟，时限放宽到 20s，
    # 让它们稳定占住 30 个慢道在途名额（另 2 个名额预留给快速道）。
    slow_delay_ms = 1500
    slow_jobs: list[dict[str, Any]] = []
    slow_errors: list[str] = []

    def submit_slow(i: int) -> None:
        stripe = i % N
        ref = f"{stripe}:data0"
        try:
            jid = create_job({
                "start": stripe * S, "end": stripe * S + K,
                "time_limit": 20, "max_reads": 4,
                "delay_ref": ref, "delay_ms": slow_delay_ms,
            })
            slow_jobs.append({"job_id": jid, "ref": ref, "stripe": stripe})
        except Exception as exc:  # noqa: BLE001
            slow_errors.append(str(exc))

    t_flood = time.monotonic()
    threads = [threading.Thread(target=submit_slow, args=(i,)) for i in range(32)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    check("F1a 32 个慢读任务全部创建成功", not slow_errors and len(slow_jobs) == 32,
          f"created={len(slow_jobs)} errors={slow_errors}")

    # 等慢读把慢车道在途名额占满（>=30），并采样确认线程上限。
    cap_deadline = time.monotonic() + 5
    max_inflight = 0
    max_slow = 0
    saw_cap = False
    while time.monotonic() < cap_deadline:
        status, st_resp = json_request("GET", "/api/scheduler")
        st = st_resp["scheduler"]
        max_inflight = max(max_inflight, st["in_flight"])
        max_slow = max(max_slow, st["in_flight_slow"])
        if st["in_flight_slow"] >= 30:
            saw_cap = True
            break
        time.sleep(0.05)
    check("F1b 慢读确实占满慢车道（在途慢读 >= 30）", saw_cap,
          f"max_slow={max_slow} stats={st}")

    # 持续采样几秒：在途物理读绝不超过 32、慢道在途绝不超过 30。
    sample_end = time.monotonic() + 1.0
    while time.monotonic() < sample_end:
        status, st_resp = json_request("GET", "/api/scheduler")
        st = st_resp["scheduler"]
        max_inflight = max(max_inflight, st["in_flight"])
        max_slow = max(max_slow, st["in_flight_slow"])
        time.sleep(0.05)
    check("F1c 读片工作线程总数始终 <= 32 且慢道在途 <= 30",
          max_inflight <= 32 and max_slow <= 30,
          f"max_inflight={max_inflight} max_slow={max_slow}")

    # F1 后发的无延迟取回：跨 4 条带 6 片，时限 2s（远小于慢读剩余等待）。
    f1_start, f1_end = K, 3 * S + K
    t_f1 = time.monotonic()
    jid_f1 = create_job({
        "start": f1_start, "end": f1_end,
        "time_limit": 2, "max_reads": 12,
    })
    job_f1 = wait_job(jid_f1, timeout_s=8)
    f1_wall = time.monotonic() - t_f1
    check("F1d 慢读占满期间后发的无延迟取回仍 ready",
          job_f1["status"] == "ready",
          f"status={job_f1['status']} reason={job_f1.get('reason')} msg={job_f1.get('message')}")
    check("F1e 无延迟取回在自身时限内完成（实测 < 0.8s，未被慢读阻塞）",
          f1_wall < 0.8 and job_f1["elapsed_ms"] < 800,
          f"wall={f1_wall:.3f}s elapsed_ms={job_f1['elapsed_ms']}")
    check("F1f 实发 6 读、无撤下、无迟到",
          job_f1["reads_issued"] == 6 and job_f1["reads_withdrawn"] == 0
          and job_f1["reads_late_ignored"] == 0,
          f"issued={job_f1['reads_issued']} withdrawn={job_f1['reads_withdrawn']}")
    res_f1 = job_f1.get("result") or {}
    check("F1g 快速取回字节与原片区间摘要一致",
          res_f1.get("match_source") is True and res_f1.get("length") == 6 * K,
          f"result={res_f1}")

    # F2 同样负载下的坏片重建：补读 data1/parity 走快速道，必须能即时发出。
    f2_stripe = 2
    f2_corrupt = f"{f2_stripe}:data0"
    t_f2 = time.monotonic()
    jid_f2 = create_job({
        "start": f2_stripe * S, "end": f2_stripe * S + K,
        "time_limit": 2, "max_reads": 4,
        "corrupt_ref": f2_corrupt,
    })
    job_f2 = wait_job(jid_f2, timeout_s=8)
    f2_wall = time.monotonic() - t_f2
    check("F2a 慢读占满期间坏片重建仍 ready",
          job_f2["status"] == "ready",
          f"status={job_f2['status']} reason={job_f2.get('reason')} msg={job_f2.get('message')}")
    check("F2b 重建在时限内完成（实测 < 0.8s）", f2_wall < 0.8,
          f"wall={f2_wall:.3f}s elapsed_ms={job_f2['elapsed_ms']}")
    refs_f2 = [r["ref"] for r in job_f2["records"] if r["status"] != "withdrawn"]
    check("F2c 实发 3 读且补读为 data1+parity（快速道即时发出）",
          job_f2["reads_issued"] == 3
          and refs_f2 == [f2_corrupt, f"{f2_stripe}:data1", f"{f2_stripe}:parity"]
          and job_f2["reconstruction_count"] == 1,
          f"issued={job_f2['reads_issued']} refs={refs_f2}")
    lanes = {r["ref"]: r.get("lane") for r in job_f2["records"]}
    check("F2d 三片均走快速道（无注入延迟）",
          all(v == "fast" for v in lanes.values()), f"lanes={lanes}")

    # F3 排队等名额期间到期的慢读：撤下且不计数。
    # 再发一个慢读（与在途慢读同片配置），给极短时限，它要么在慢道队列里
    # 等到截止被撤下（withdrawn，issued 不增），要么已发出后超时（late_ignored）。
    f3_stripe = 3
    f3_ref = f"{f3_stripe}:data0"
    jid_f3 = create_job({
        "start": f3_stripe * S, "end": f3_stripe * S + K,
        "time_limit": 0.2, "max_reads": 4,
        "delay_ref": f3_ref, "delay_ms": slow_delay_ms,
    })
    job_f3 = wait_job(jid_f3, timeout_s=8)
    check("F3a 短时限慢读任务 failed/timeout",
          job_f3["status"] == "failed" and job_f3["reason"] == "timeout",
          f"status={job_f3['status']} reason={job_f3.get('reason')}")
    issued_f3 = job_f3["reads_issued"]
    withdrawn_f3 = job_f3["reads_withdrawn"]
    late_f3 = job_f3["reads_late_ignored"]
    # 两种都合法、且与“发出才计数”自洽：
    #  (a) 名额一直没空出来 -> 队列里到期撤下：issued=0、withdrawn>=1、不计数；
    #  (b) 200ms 内有名额空出 -> 读已发出后任务到截止：issued>=1，物理读迟到后
    #      只更新账本（late_ignored），任务仍 failed 不可下载。
    withdrawn_path = withdrawn_f3 >= 1 and issued_f3 == 0
    inflight_path = issued_f3 >= 1 and withdrawn_f3 == 0
    check("F3b 超时账本自洽：队列撤下(issued=0) 或 发出后超时(issued>=1) 二选一",
          withdrawn_path or inflight_path,
          f"issued={issued_f3} withdrawn={withdrawn_f3} late={late_f3}")
    if withdrawn_path:
        wrecs = [r for r in job_f3["records"] if r["status"] == "withdrawn"]
        check("F3c 撤下记录未发出、不占次数、备注说明等名额到期",
              bool(wrecs) and all(r["dispatched_at"] is None and "撤下" in r["note"] for r in wrecs),
              json.dumps(wrecs, ensure_ascii=False)[:400])
    else:
        # 已发出路径：等物理读迟到回填，确认只更新账本、不翻案、不增计数。
        late_deadline = time.monotonic() + slow_delay_ms / 1000 + 3
        late_seen = False
        job_f3_late = job_f3
        while time.monotonic() < late_deadline:
            status, job_f3_late = json_request("GET", f"/api/jobs/{jid_f3}")
            if any(r.get("late_ignored") for r in job_f3_late.get("records", [])):
                late_seen = True
                break
            time.sleep(0.1)
        check("F3c 已发出的慢读迟到后标记 late_ignored，计数不增、任务仍 failed",
              late_seen and job_f3_late["reads_issued"] == issued_f3
              and job_f3_late["status"] == "failed",
              f"late_seen={late_seen} job={json.dumps(job_f3_late, ensure_ascii=False)[:300]}")
    dl3_status, dl3_bytes, _h3 = download(jid_f3)
    check("F3d 超时任务下载闸门 409", dl3_status == 409, f"status={dl3_status}")

    # 等全部慢读任务跑完，确认慢读仍按原 1500ms 延迟正常处理、全部 ready。
    slow_bad = []
    slow_late_total = 0
    for item in slow_jobs:
        try:
            j = wait_job(item["job_id"], timeout_s=30)
        except AssertionError as exc:
            slow_bad.append(f"{item['job_id']}: {exc}")
            continue
        if j["status"] != "ready":
            slow_bad.append(f"{item['job_id']} -> {j['status']}/{j.get('reason')}")
        slow_late_total += j["reads_late_ignored"]
    check("F4 32 个慢读任务最终全部 ready（延迟/时限语义不变）",
          not slow_bad, f"bad={slow_bad[:3]}")
    check("F5 慢读账本无迟到误判（在时限内完成的不被标记 late_ignored）",
          slow_late_total == 0, f"late_total={slow_late_total}")
    print(f"      慢读洪峰墙钟 {time.monotonic() - t_flood:.1f}s；"
          f"F1 快速取回 {f1_wall*1000:.0f}ms；F2 重建 {f2_wall*1000:.0f}ms")

    # ---- 汇总 ----
    print(f"\n=== 结果：{PASS} 通过 / {FAIL} 失败 ===")
    if FAIL:
        print("失败项：")
        for item in FAILURES:
            print("  - " + item)
        return 1
    print("全部自测通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
