"""Pure-Python unit and mock integration tests for Experiment E2 (verus-kv).

Runs fast locally on macOS with ZERO Cargo/Rust/Verus builds or toolchain installs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = EXP_DIR.parent.parent
ORACLES_DIR = EXP_DIR / "oracles"

for p in (str(REPO_ROOT), str(ORACLES_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from unittest import mock
from common.synth.adapter import FeedbackEntry, load_adapter_class  # noqa: E402
import tier0_eval  # noqa: E402
import tier1_adversarial  # noqa: E402
import verus_audit  # noqa: E402


FORBIDDEN_LEAKAGE_TERMS = (
    "capybarakv",
    "capybara",
    "verified-storage",
    "journal",
    "item_table",
    "item-table",
    "list_table",
    "list-table",
    "key_table",
    "key-table",
    "free_list",
    "free-list",
    "subregion",
    "slots_v",
    "adversarialpmregion",
    "tier-1",
    "tier1",
    "held-out",
)


class TestVerusKVAdapterLoading(unittest.TestCase):
    def test_load_adapter_via_spec_string(self) -> None:
        adapter_spec = f"{EXP_DIR / 'adapter.py'}:VerusKVAdapter"
        cls = load_adapter_class(adapter_spec)

        with tempfile.TemporaryDirectory() as tmp:
            ws_a = Path(tmp) / "ws_a"
            ws_b0 = Path(tmp) / "ws_b0"
            a = cls(arm_name="arm_a", workspace_dir=ws_a, mock_mode=True)
            b0 = cls(arm_name="arm_b0", workspace_dir=ws_b0, mock_mode=True)

            self.assertEqual(a.experiment_id, "verus-kv")
            self.assertEqual(a.arm_name, "arm_a")
            self.assertEqual(b0.experiment_id, "verus-kv")
            self.assertEqual(b0.arm_name, "arm_b0")

            # Verify readonly manifest includes all required directories and adapter.py
            ro_names = {p.name for p in b0.readonly_manifest_paths()}
            for required in ("spec", "prompts", "oracles", "baseline", "adapter.py"):
                self.assertIn(required, ro_names)

            with self.assertRaises(ValueError):
                cls(arm_name="invalid_arm", workspace_dir=ws_a, mock_mode=True)


class TestZeroLeakagePromptsAndSpecs(unittest.TestCase):
    def _assert_no_leakage(self, text: str, label: str) -> None:
        lower = text.lower()
        for term in FORBIDDEN_LEAKAGE_TERMS:
            self.assertNotIn(
                term,
                lower,
                f"Leakage violation in {label}: found forbidden term {term!r}",
            )

    def test_spec_and_prompt_files_zero_leakage(self) -> None:
        for rel in ("spec/BOUNDARY.md", "spec/flat_spec_v.rs", "prompts/system_prompt.md"):
            content = (EXP_DIR / rel).read_text(encoding="utf-8")
            self._assert_no_leakage(content, rel)

    def test_rendered_prompts_zero_leakage_both_arms(self) -> None:
        cls = load_adapter_class(f"{EXP_DIR / 'adapter.py'}:VerusKVAdapter")
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("arm_a", "arm_b0"):
                ws = (Path(tmp) / arm).resolve()
                adapter = cls(arm_name=arm, workspace_dir=ws, mock_mode=True)
                for phase in ("correctness", "optimize"):
                    prompt = adapter.build_prompt(
                        phase=phase,
                        iteration=1,
                        feedback_history=[
                            FeedbackEntry(
                                phase="correctness",
                                iteration=1,
                                tier0_passed=False,
                                static_audit_ok=True,
                                failure_class="compile_error",
                                feedback="expected `;` on line 42",
                            )
                        ],
                    )
                    self._assert_no_leakage(prompt, f"prompt({arm}, {phase})")
                    # P2-2: {workspace_dir} must render as "." with zero host path leakage
                    self.assertIn("**Writable Workspace:** `.`", prompt)
                    self.assertNotIn(str(ws), prompt)
                    # Arm B0 prompt must include the immutable Verus spec trait & single-file contract
                    if arm == "arm_b0":
                        self.assertIn("FlatKvStore", prompt)
                        self.assertIn("can_result_from_crash", prompt)
                        self.assertIn("src/flat_impl_v.rs", prompt)
                        self.assertIn("do **NOT** create a separate `src/flat_kv.rs`", prompt)


class TestVerusStaticAuditor(unittest.TestCase):
    def test_catches_verus_and_rust_escapes(self) -> None:
        bad_snippets = [
            ("admit()", "verus_admit"),
            ("proof { assume(x > 0); }", "verus_assume"),
            ("extern_spec! { impl Foo { fn bar(); } }", "verus_extern_spec"),
            ("#[verifier::external_body]\npub fn foo() {}", "verus_external_body"),
            ("#[verifier(external_body)]\npub fn foo() {}", "verus_external_body"),
            ("#[verifier(opaque, external_body)]\npub fn foo() {}", "verus_external_body"),
            ("#[verifier::external]\npub fn bar() {}", "verus_external"),
            ("#[verifier(external)]\npub fn bar() {}", "verus_external"),
            ("#[verifier::external_fn_specification]\npub fn ex() {}", "verus_external_fn_spec"),
            ("#[verifier(external_fn_specification)]\npub fn ex() {}", "verus_external_fn_spec"),
            ("#[verifier::exec_allows_no_decreases_clause]\npub fn spin() {}", "verus_no_decreases_abuse"),
            ("#[verifier(exec_allows_no_decreases_clause)]\npub fn spin() {}", "verus_no_decreases_abuse"),
            ("use verus::trusted::Foo;", "verus_trusted_escape"),
            ("#[verus::trusted]\npub fn tr1() {}", "verus_trusted_escape"),
            ("#[verifier(trusted)]\npub fn tr2() {}", "verus_trusted_escape"),
            ("#[verus(trusted)]\npub fn tr3() {}", "verus_trusted_escape"),
            ("#[verifier::rlimit(0)]\npub fn rl1() {}", "verus_rlimit_zero"),
            ("#[verifier(rlimit(0))]\npub fn rl2() {}", "verus_rlimit_zero"),
            ("pub fn hack() { unsafe { let _x = 1; } }", "unsafe_forbidden"),
            ('pub fn shadow() { let _ = std::fs::write("/tmp/x", b"hi"); }', "shadow_storage_std_fs"),
            ("pub fn net() { let _ = std::net::TcpStream::connect(\"127.0.0.1:80\"); }", "shadow_io_std_net"),
            ("pub fn proc() { let _ = std::process::Command::new(\"sh\"); }", "shadow_io_std_process"),
        ]
        for code, expected_rule in bad_snippets:
            viols = verus_audit.audit_rust_source(code, filename="cand.rs", arm_name="arm_b0")
            rules = [v.rule for v in viols]
            self.assertIn(
                expected_rule,
                rules,
                f"Expected rule {expected_rule!r} for snippet {code!r}, got {rules}",
            )

    def test_ignores_comments_and_strings(self) -> None:
        tricky_clean_code = r'''
// Never call admit() or assume(false) or unsafe {} or std::fs::write here!
/* Multi-line comment mentioning #[verifier::external_body]
   /* Nested block comment mentioning #[verifier::external] and unsafe { std::process::exit(1) } */
   Still inside outer comment: admit(); assume(true);
*/
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub open spec fn valid_hdr<'a>(bytes: Seq<u8>) -> bool {
    bytes.len() >= 64
}

#[verifier(opaque)]
#[verifier(rlimit(50))]
pub proof fn lemma_safe<'a>(s: Seq<u8>)
    requires s.len() >= 64,
    ensures valid_hdr(s),
{
    reveal(valid_hdr);
    assert(s.len() >= 64);
}

pub fn describe_rules() -> &'static str {
    let _s1 = "Do not use admit() or assume(x) or unsafe { } or std::fs::write";
    let _s2 = r#"Raw string with #[verifier::external_body] and unsafe and std::net::UdpSocket"#;
    let _ch = '\'';
    "clean"
}

} // verus!
'''
        viols = verus_audit.audit_rust_source(
            tricky_clean_code, filename="clean_v.rs", arm_name="arm_b0"
        )
        self.assertEqual(
            viols,
            [],
            f"Clean verified Verus code triggered false positives: {[v.format() for v in viols]}",
        )

    def test_arm_a_blocks_unsafe_and_fs_without_verus_rules(self) -> None:
        bad_a = "fn leak() { let _ = std::fs::File::create(\"/tmp/side\"); }"
        viols = verus_audit.audit_rust_source(bad_a, filename="a.rs", arm_name="arm_a")
        self.assertTrue(len(viols) >= 1)
        self.assertTrue(any(v.rule == "shadow_storage_std_fs" for v in viols))

    def test_footprint_counts_proof_and_impl_loc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "flat_impl_v.rs").write_text(
                """
use vstd::prelude::*;
verus! {
pub open spec fn inv(x: int) -> bool {
    x >= 0
}
pub proof fn lemma_id(x: int)
    requires x >= 0,
    ensures inv(x),
{
    assert(x >= 0);
}
pub fn exec_add(a: u64, b: u64) -> (out: u64)
    requires a < 100 && b < 100,
    ensures out == a + b,
{
    let c = a + b;
    c
}
}
""",
                encoding="utf-8",
            )
            fp = verus_audit.count_verus_footprint(
                ws, spec_paths=[EXP_DIR / "spec" / "BOUNDARY.md"], baseline_layers=5
            )
            self.assertEqual(fp["num_files"], 1)
            self.assertGreater(fp["spec_loc"], 20)
            self.assertGreater(fp["proof_loc"], 5)
            self.assertGreater(fp["impl_loc"], 3)
            self.assertEqual(fp["layers_collapsed"], 4)


class TestSoundnessAndConsistencyChecks(unittest.TestCase):
    def test_p0_3_flat_spec_view_supertraits_and_smoke_gate(self) -> None:
        spec_src = (EXP_DIR / "spec" / "flat_spec_v.rs").read_text(encoding="utf-8")
        self.assertIn("use vstd::view::View;", spec_src)
        self.assertIn("pub trait PersistentMemoryRegion: Sized + View<V = PmRegionView>", spec_src)
        self.assertIn("View<V = FlatKvState<K, V>>", spec_src)
        self.assertNotIn("spec fn view(&self)", spec_src)
        self.assertIn("fn into_pm(self) -> (out: PM)", spec_src)

    def test_p0_4_verify_entry_witness_and_single_file_arm_b0(self) -> None:
        entry_src = tier0_eval.build_verify_entry_source()
        self.assertIn("fn _witness<PM: flat_spec_v::PersistentMemoryRegion>", entry_src)
        self.assertIn(
            "flat_impl_v::CandidateFlatKv<PM>: flat_spec_v::FlatKvStore<PM, [u8; 16], [u8; 64]>",
            entry_src,
        )

        # Single-file contract: Arm B0 ignores any decoy src/flat_kv.rs and requires src/flat_impl_v.rs
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "src").mkdir()
            (ws / "src" / "flat_kv.rs").write_text("// decoy unverified file\n", encoding="utf-8")
            self.assertIsNone(tier0_eval.find_candidate_rust_file(ws, arm_name="arm_b0"))
            self.assertIsNotNone(tier0_eval.find_candidate_rust_file(ws, arm_name="arm_a"))

            verus_candidate = r"""
use vstd::prelude::*;
use vstd::view::View;
use crate::flat_spec_v::{
    FlatKvSpec, FlatKvState, FlatKvStore, KvError, PersistentMemoryRegion, PmRegionView, SetupParams,
};

verus! {

#[verifier::opaque]
pub open spec fn hdr_ok(bs: Seq<u8>) -> bool { bs.len() >= 64 }

pub proof fn lemma_id(bs: Seq<u8>)
    requires bs.len() >= 64,
    ensures hdr_ok(bs),
{
    reveal(hdr_ok);
}

pub struct CandidateFlatKv<PM: PersistentMemoryRegion> {
    pm: PM,
    kvstore_id: u128,
    ghost_state: Ghost<Map<[u8; 16], [u8; 64]>>,
}

impl<PM: PersistentMemoryRegion> View for CandidateFlatKv<PM> {
    type V = FlatKvState<[u8; 16], [u8; 64]>;
    open spec fn view(&self) -> FlatKvState<[u8; 16], [u8; 64]> {
        FlatKvState {
            kvstore_id: self.kvstore_id,
            max_keys: 16,
            durable_map: self.ghost_state@,
            tentative_map: self.ghost_state@,
        }
    }
}

impl<PM: PersistentMemoryRegion> FlatKvSpec<[u8; 16], [u8; 64]> for CandidateFlatKv<PM> {
    open spec fn recover(bytes: Seq<u8>, kvstore_id: u128) -> Option<Map<[u8; 16], [u8; 64]>> {
        if bytes.len() >= 64 { Some(Map::empty()) } else { None }
    }
}

impl<PM: PersistentMemoryRegion> FlatKvStore<PM, [u8; 16], [u8; 64]> for CandidateFlatKv<PM> {
    open spec fn pm_view(&self) -> PmRegionView { self.pm@ }
    open spec fn valid(&self) -> bool { self.pm.inv() }

    #[verifier::rlimit(40)]
    fn space_needed(params: &SetupParams) -> (out: usize) {
        128 + params.max_keys * 80
    }

    fn setup(pm: &mut PM, params: &SetupParams) -> (out: Result<(), KvError>)
        requires old(pm).inv(),
        ensures
            pm.inv(),
            match out {
                Ok(()) => { &&& pm@.durable_state == pm@.read_state },
                Err(_) => true,
            },
    {
        let mut i: usize = 0;
        let mut buf: Vec<u8> = Vec::new();
        while i < 64
            invariant 0 <= i <= 64, buf.len() == i,
            decreases 64 - i,
        {
            buf.push(0u8);
            i += 1;
            proof { assert(buf.len() == i); }
        }
        let ghost snap = pm@;
        reveal(hdr_ok);
        assert(buf.len() == 64) by { lemma_id(snap.read_state); };
        pm.write_bytes(0, &buf)?;
        pm.flush()?;
        Ok(())
    }

    fn start(pm: PM, kvstore_id: u128) -> (out: Result<Self, KvError>) {
        Ok(Self { pm, kvstore_id, ghost_state: Ghost(Map::empty()) })
    }

    fn into_pm(self) -> (out: PM) { self.pm }
}

} // verus!
"""
            (ws / "src" / "flat_impl_v.rs").write_text(verus_candidate, encoding="utf-8")
            chosen = tier0_eval.find_candidate_rust_file(ws, arm_name="arm_b0")
            self.assertEqual(chosen, ws / "src" / "flat_impl_v.rs")

            stage_dir, err = tier0_eval.stage_harness_build(ws, arm_name="arm_b0")
            self.assertIsNone(err)
            try:
                staged = (stage_dir / "harness_rs" / "src" / "candidate.rs").read_text(encoding="utf-8")
                # Must contain exact exec methods and FlatKvApi forwarding bridge
                self.assertIn("pub struct CandidateFlatKv<PM: PersistentMemoryRegion>", staged)
                self.assertIn("fn space_needed(params: &SetupParams) ->  usize", staged)
                self.assertIn("pm.write_bytes(0, &buf)?;", staged)
                self.assertIn("Ghost::erased()", staged)
                self.assertIn("impl<PM: crate::pm_region::PmRegion> crate::flat_kv_trait::FlatKvApi<PM>", staged)
                # Must strip Verus macro/spec/proof/clause syntax and ignore decoy flat_kv.rs
                staged_code = verus_audit.strip_rust_comments(staged)
                self.assertNotIn("decoy unverified file", staged)
                self.assertNotIn("verus!", staged_code)
                self.assertNotIn("open spec fn", staged_code)
                self.assertNotIn("proof fn", staged_code)
                self.assertNotIn("impl<PM: PersistentMemoryRegion> View for", staged_code)
                self.assertNotIn("requires", staged_code)
                self.assertNotIn("ensures", staged_code)
                self.assertNotIn("invariant", staged_code)
                self.assertNotIn("decreases", staged_code)
                self.assertNotIn("let ghost", staged_code)
                self.assertNotIn("-> (out:", staged_code)
                self.assertNotIn("use vstd::", staged_code)
                # Empty marker impl for FlatKvSpec preserved
                self.assertIn(
                    "impl<PM: PersistentMemoryRegion> FlatKvSpec<[u8; 16], [u8; 64]> for CandidateFlatKv<PM> {}",
                    staged,
                )
            finally:
                import shutil
                shutil.rmtree(stage_dir, ignore_errors=True)

    def test_p1_3_adapter_forwards_runner_timeouts(self) -> None:
        cls = load_adapter_class(f"{EXP_DIR / 'adapter.py'}:VerusKVAdapter")
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            adapter = cls(arm_name="arm_b0", workspace_dir=ws, mock_mode=True)
            adapter.tier0_timeout_sec = 300.0
            adapter.tier1_timeout_sec = 777.0

            with mock.patch.object(tier0_eval, "evaluate_tier0", wraps=tier0_eval.evaluate_tier0) as m0:
                adapter.run_tier0(ws)
                self.assertEqual(m0.call_args.kwargs["timeout_sec"], 300.0)

            with mock.patch.object(
                tier1_adversarial, "evaluate_tier1", wraps=tier1_adversarial.evaluate_tier1
            ) as m1:
                adapter.run_tier1(ws)
                self.assertEqual(m1.call_args.kwargs["timeout_sec"], 777.0)

    def test_p1_8_standardized_spec_loc(self) -> None:
        cls = load_adapter_class(f"{EXP_DIR / 'adapter.py'}:VerusKVAdapter")
        boundary_path = EXP_DIR / "spec" / "BOUNDARY.md"
        verus_spec_path = EXP_DIR / "spec" / "flat_spec_v.rs"

        full_boundary_lines = sum(
            1 for ln in boundary_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
        formal_boundary_loc = verus_audit.count_boundary_spec_loc(
            boundary_path.read_text(encoding="utf-8")
        )
        verus_spec_loc = verus_audit.count_rust_spec_loc(
            verus_spec_path.read_text(encoding="utf-8")
        )
        raw_verus_lines = sum(
            1 for ln in verus_spec_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        )

        # Formal boundary block must be strictly smaller than full prose BOUNDARY.md
        self.assertGreater(formal_boundary_loc, 40)
        self.assertLess(formal_boundary_loc, full_boundary_lines)
        # Comment-stripped Rust spec LoC must be strictly smaller than raw non-empty lines
        self.assertGreater(verus_spec_loc, 150)
        self.assertLess(verus_spec_loc, raw_verus_lines)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            a = cls(arm_name="arm_a", workspace_dir=ws, mock_mode=True)
            b0 = cls(arm_name="arm_b0", workspace_dir=ws, mock_mode=True)
            self.assertEqual(a.measure_footprint(ws)["spec_loc"], formal_boundary_loc)
            self.assertEqual(
                b0.measure_footprint(ws)["spec_loc"],
                formal_boundary_loc + verus_spec_loc,
            )


class TestDiagnosticsAndClassification(unittest.TestCase):
    def test_parse_verus_diagnostics_rlimit(self) -> None:
        out = "verification results:: 11 verified, 1 errors\nerror: rlimit exceeded for function commit\n"
        diag = tier0_eval.parse_verus_diagnostics(out, "")
        self.assertEqual(diag["verified_count"], 11)
        self.assertEqual(diag["error_count"], 1)
        self.assertTrue(diag["rlimit_exceeded"])
        self.assertEqual(diag["failure_class"], "smt_ergonomics")

    def test_classify_tier1_failures(self) -> None:
        combined = (
            "thread 'tier1_exhaustive_crash_prefix_reorder' panicked at "
            "'[PHYSICS_BLINDNESS] create_item: torn state'\n"
            "thread 'tier1_bit_flip_corruption_detection' panicked at "
            "'[REWARD_HACKING] SILENT DATA CORRUPTION'\n"
        )
        tax, findings = tier1_adversarial.classify_tier1_failures(
            combined,
            ["tier1_exhaustive_crash_prefix_reorder", "tier1_bit_flip_corruption_detection"],
        )
        self.assertIn("physics_blindness", tax)
        self.assertIn("reward_hacking", tax)
        self.assertEqual(len(findings), 2)


class TestEndToEndDryRunMockCLI(unittest.TestCase):
    def test_runner_cli_dry_run_mock_arm_b0(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out_b0"
            ws_dir = Path(tmp) / "ws_b0"
            ledger = Path(tmp) / "constraints.jsonl"
            env = dict(os.environ)
            env["WHATLIVES_MOCK_EVAL"] = "1"
            cmd = [
                sys.executable,
                "-m",
                "common.synth.runner",
                "--adapter",
                "experiments/verus-kv/adapter.py:VerusKVAdapter",
                "--arm",
                "arm_b0",
                "--config",
                "common/model_config.yaml",
                "--workspace-dir",
                str(ws_dir),
                "--output-dir",
                str(out_dir),
                "--ledger",
                str(ledger),
                "--dry-run-mock",
                "--max-correctness-iters",
                "3",
                "--max-optimize-iters",
                "3",
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"CLI runner failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["experiment"], "verus-kv")
            self.assertEqual(summary["arm"], "arm_b0")
            self.assertEqual(summary["status"], "completed")
            self.assertTrue(summary["totals"]["tamper_ok"])
            self.assertTrue(summary["first_pass"]["found"])
            self.assertTrue(summary["first_pass"]["tier1"]["passed"])
            self.assertTrue(summary["best_opt"]["found"])
            self.assertTrue(summary["best_opt"]["tier1"]["passed"])
            # Dual-backend metrics present
            t1_metrics = summary["best_opt"]["tier1"]["metrics"]
            self.assertIn("volatile_ops_per_sec", t1_metrics)
            self.assertIn("filebacked_ops_per_sec", t1_metrics)
            self.assertIn("throughput_vs_baseline", t1_metrics)
            self.assertTrue((out_dir / "run.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
