"""Unit tests for frontier_check.py's call scheduling under --require-byok (no network).

python3 -m unittest discover -s check -p 'test_frontier_check.py'
"""

from __future__ import annotations

import threading
import unittest

from frontier_check import NotByokError, StoppedError, run_jobs


def _fake_calls(not_byok_job: int, stop: threading.Event, ran: list[int]):
    """A run_job that behaves like chat(): refuses to send once stop is set, and stops on a non-BYOK job."""
    lock = threading.Lock()

    def run_job(job: int) -> dict:
        if stop.is_set():
            raise StoppedError("not sent")
        with lock:
            ran.append(job)
        if job == not_byok_job:
            stop.set()
            raise NotByokError("not BYOK", cost=0.5)
        return {"cost": 0.0}

    return run_job


class RunJobsTest(unittest.TestCase):
    def test_probe_failure_sends_nothing_else(self):
        stop, ran = threading.Event(), []
        with self.assertRaises(SystemExit) as stopped:
            run_jobs(_fake_calls(0, stop, ran), list(range(50)), workers=4, probe_first=True, stop=stop)
        self.assertEqual(ran, [0])
        self.assertIn("$0.5000", str(stopped.exception))

    def test_non_byok_call_stops_new_calls(self):
        stop, ran = threading.Event(), []
        with self.assertRaises(SystemExit) as stopped:
            run_jobs(_fake_calls(3, stop, ran), list(range(200)), workers=2, probe_first=True, stop=stop)
        # Jobs 0-3 ran, plus at most the one other call in flight when job 3 failed.
        self.assertLessEqual(len(ran), 6)
        self.assertIn("not BYOK", str(stopped.exception))

    def test_results_keep_job_order(self):
        stop = threading.Event()
        out = run_jobs(lambda job: {"cost": 0.0, "job": job}, list(range(20)), workers=4, probe_first=False, stop=stop)
        self.assertEqual([r["job"] for r in out], list(range(20)))


if __name__ == "__main__":
    unittest.main()
