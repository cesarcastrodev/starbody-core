"""Approval protocol tests independent of model inference."""

import copy
import unittest
from unittest.mock import patch

from starbody.control_auth import AgentToolPermissions, ControlApprovals, approved_dose, sign_control_approval
from starbody.crypto import StarbodyPolicyError, generate_keypair


class TestApprovals(unittest.TestCase):
    def setUp(self):
        self.key = generate_keypair("ed25519")
        self.operator = "Demo Reviewer"
        self.gate = ControlApprovals(self.operator, self.key.public_key)
        self.scope = {"action": "resume", "incident": "one", "dose": 0.5}
        self.challenge = self.gate.issue(self.scope)
        self.record = sign_control_approval(self.challenge, self.operator, self.key)

    def test_exactly_once(self):
        self.assertEqual(self.gate.consume(self.record, self.scope)["approver"], self.operator)
        with self.assertRaises(StarbodyPolicyError):
            self.gate.consume(self.record, self.scope)

    def test_scope_and_identity(self):
        for mismatch in ({"dose": 0.4}, {"incident": "two"}, {"action": "reanchor"}):
            with self.assertRaises(StarbodyPolicyError):
                self.gate.consume(self.record, {**self.scope, **mismatch})
        for name, key in [(self.operator, generate_keypair("ed25519")), ("Other Reviewer", self.key)]:
            with self.assertRaises(StarbodyPolicyError):
                self.gate.consume(sign_control_approval(self.challenge, name, key), self.scope)
        invalid = copy.deepcopy(self.record)
        invalid["signature_b64"] = "invalid"
        with self.assertRaises(StarbodyPolicyError):
            self.gate.consume(invalid, self.scope)
        self.assertTrue(self.gate.consume(self.record, self.scope))

    def test_reject_unsigned_extra_fields(self):
        with self.assertRaises(StarbodyPolicyError):
            self.gate.consume({**self.record, "extra": "unverified"}, self.scope)

    def test_expiry_and_replacement(self):
        with patch("starbody.control_auth.time.monotonic", return_value=float("inf")):
            with self.assertRaises(StarbodyPolicyError):
                self.gate.consume(self.record, self.scope)
        self.gate.issue(self.scope)
        with self.assertRaises(StarbodyPolicyError):
            self.gate.consume(self.record, self.scope)

    def test_missing_operator(self):
        with self.assertRaises(StarbodyPolicyError):
            ControlApprovals(None, None).issue(self.scope)
        with self.assertRaises(ValueError):
            ControlApprovals(self.operator, None)

    def test_dose_bounds(self):
        for dose in (True, "0.5", -1, 0.9, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                approved_dose(dose, 0.85)
        self.assertEqual(approved_dose(None, 0.85), 0.85)


class TestAgentToolPermissions(unittest.TestCase):
    def test_minimum_and_explicit_grants(self):
        agents = ("worker", "critic")
        tools = ("calc", "write_rag", "dispatch_msg")
        policy = AgentToolPermissions(agents, tools)
        self.assertTrue(policy.allows("worker", "calc", []))
        self.assertFalse(policy.allows("worker", "write_rag", []))
        grants = {"worker": ["write_rag", "dispatch_msg"]}
        policy = AgentToolPermissions(agents, tools, grants)
        grants["worker"].append("calc")
        self.assertFalse(policy.allows("worker", "calc", []))
        self.assertFalse(policy.allows("critic", "calc", []))
        self.assertTrue(policy.allows("worker", "write_rag", []))
        self.assertFalse(policy.allows("worker", "write_rag", ["worker"]))
        self.assertTrue(policy.allows("worker", "dispatch_msg", [], "critic"))
        self.assertFalse(policy.allows("worker", "dispatch_msg", ["critic"], "critic"))
        self.assertFalse(policy.allows("worker", "dispatch_msg", [], "unknown"))
        for bad in ({"invalid": ["calc"]}, {"worker": ["unknown"]}, {"worker": "calc"}):
            with self.assertRaises(ValueError):
                AgentToolPermissions(agents, tools, bad)


class TestAdministrativeRoutes(unittest.TestCase):
    def client(self, inference=None, admin=None):
        from types import SimpleNamespace
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from starbody.control_routes import configure_auth, register_control_routes

        app = FastAPI()
        cp = SimpleNamespace(approval_challenge=lambda action, **kwargs: {"action": action})
        register_control_routes(app, SimpleNamespace(temporal_os=cp), configure_auth(app, inference, admin))
        return TestClient(app)

    def test_admin_isolation(self):
        path = "/v1/starbody/control_plane/challenge"
        with self.client() as client:
            self.assertEqual(client.post(path, json={"action": "resume"}).status_code, 403)
        with self.assertRaises(ValueError):
            self.client("same", "same")
        with self.client("inference", "admin") as client:
            self.assertEqual(client.post(path, json={}).status_code, 401)
            self.assertEqual(client.post(path, headers={"X-API-Key": "inference"}, json={}).status_code, 403)
            resp = client.post(path, headers={"X-Starbody-Admin-Key": "admin"}, json={"action": "resume"})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json(), {"action": "resume"})
