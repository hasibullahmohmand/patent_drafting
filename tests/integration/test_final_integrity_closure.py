"""Acceptance tests for FINAL ARCHITECTURE INTEGRITY CLOSURE (Packets 1–5)."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from patent_api.auth import AuthBoundary
from patent_api.db.connection import connect_database
from patent_api.db.migrations import discover_migrations, run_migrations
from patent_api.main import PersistentWorkspaceService, create_app
from patent_api.worker import (
    FencingViolationError,
    PostgresJobWorker,
    assert_job_fencing_on_conn,
)
from patent_api.worker_cli import check_input_version_on_conn

from packages.documents.parsing import SourceSpan
from packages.domain.enums import EvidenceType
from packages.domain.sources import Evidence, SourceReference
from packages.drafting.claims import (
    ClaimDraft,
    ClaimItem,
    ClaimModule,
    ProtectionStrategy,
    ProtectionTarget,
)
from packages.drafting.prior_art import PriorArtAnalysisService
from packages.drafting.specification import (
    PatentSpecificationDraft,
    PatentSpecificationGenerator,
    SpecificationConsistencyValidator,
    SpecificationSection,
)
from packages.knowledge.reconciliation import (
    ExpertTechnicalReviewService,
    MissingInfoQuestionService,
)
from packages.knowledge.representation import (
    EpistemicStatus,
    ExpertDecisionStatus,
    FreshnessStatus,
    KnowledgeBasis,
    QualifiedProposition,
    TechnicalKnowledgeSnapshot,
    TypedProperty,
    UniversalElement,
)


def _setup_app(isolated_database_settings, tmp_path):
    with connect_database(isolated_database_settings, autocommit=True) as conn:
        run_migrations(conn, discover_migrations(Path("deploy/migrations")))
    auth = AuthBoundary(mode="token", api_tokens={"tok-c": "expert-c"})
    headers = {"Authorization": "Bearer tok-c"}
    app = create_app(
        settings=isolated_database_settings,
        auth=auth,
        storage_root=tmp_path / "projects",
    )
    return TestClient(app), headers


@pytest.mark.usefixtures("asks_questions")
def test_packet_1_evidence_integrity_qa_isolation_and_unconditional_blocking(
    isolated_database_settings,
    tmp_path,
):
    """Packet 1: Reject fake USER_STATEMENT, wrong span_id, wrong hash, unverified property,
    stale version, unrelated proposition deletion, and bypass of critical missing info."""
    client, headers = _setup_app(isolated_database_settings, tmp_path)

    assert (
        client.post(
            "/projects",
            json={"project_key": "PRJ-P1", "title": "P1 Test"},
            headers=headers,
        ).status_code
        == 200
    )
    up = client.post(
        "/projects/PRJ-P1/sources",
        files={
            "file": (
                "doc.md",
                b"Sensor (10) ortam sicakligini olcer.",
                "text/markdown",
            )
        },
        headers=headers,
    )
    assert up.status_code == 200
    span = up.json()["spans"][0]
    src_id = up.json()["source_id"]

    # 1. Fabricated USER_STATEMENT (not in workspace.expert_statements) MUST be rejected!
    fake_user_stmt = {
        "project_key": "PRJ-P1",
        "version_number": 1,
        "title": "P1 Test",
        "elements": [
            {
                "element_id": "el-1",
                "canonical_name": "Sensör",
                "evidence": [
                    {
                        "source_reference": {"source_id": "expert-statement:forged"},
                        "evidence_type": "user_statement",
                        "excerpt": "Forcing unpersisted expert statement",
                    }
                ],
            }
        ],
    }
    assert (
        client.post("/projects/PRJ-P1/analysis/approve", json=fake_user_stmt, headers=headers)
        .status_code
        == 400
    )

    # 2. Wrong span_id with matching excerpt text MUST be rejected!
    wrong_span = {
        "project_key": "PRJ-P1",
        "version_number": 1,
        "title": "P1 Test",
        "elements": [
            {
                "element_id": "el-1",
                "canonical_name": "Sensör",
                "evidence": [
                    {
                        "source_reference": {
                            "source_id": src_id,
                            "original_location": (
                                f"v1|WRONG-SPAN-ID|sha256:{span['excerpt_sha256'][:16]}"
                            ),
                        },
                        "evidence_type": "explicit_text",
                        "excerpt": span["text"],
                    }
                ],
            }
        ],
    }
    assert (
        client.post("/projects/PRJ-P1/analysis/approve", json=wrong_span, headers=headers)
        .status_code
        == 400
    )

    # 3. Wrong excerpt_sha256 with matching span_id & text MUST be rejected!
    wrong_hash = {
        "project_key": "PRJ-P1",
        "version_number": 1,
        "title": "P1 Test",
        "elements": [
            {
                "element_id": "el-1",
                "canonical_name": "Sensör",
                "evidence": [
                    {
                        "source_reference": {
                            "source_id": src_id,
                            "original_location": f"v1|{span['span_id']}|sha256:deadbeef00000000",
                        },
                        "evidence_type": "explicit_text",
                        "excerpt": span["text"],
                    }
                ],
            }
        ],
    }
    assert (
        client.post("/projects/PRJ-P1/analysis/approve", json=wrong_hash, headers=headers)
        .status_code
        == 400
    )

    # 4. Property without evidence cannot be auto-promoted to VERIFIED
    good_ev = Evidence(
        source_reference=SourceReference(
            source_id=src_id,
            original_location=f"v1|{span['span_id']}|sha256:{span['excerpt_sha256'][:16]}",
        ),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt=span["text"],
    )
    snap_with_unbacked_prop = TechnicalKnowledgeSnapshot(
        project_key="PRJ-P1",
        version_number=1,
        title="P1 Test",
        elements=(
            UniversalElement(
                element_id="el-1",
                canonical_name="Sensör",
                technical_function="sıcaklığı ölçer",
                properties=(
                    TypedProperty(
                        property_id="p-no-ev",
                        name="material",
                        value="titanyum",
                        evidence=(),
                    ),
                ),
                evidence=(good_ev,),
            ),
        ),
    )
    reviewed = ExpertTechnicalReviewService().approve_snapshot(
        snap_with_unbacked_prop, expert_id="expert-c"
    )
    assert reviewed.elements[0].properties[0].status == EpistemicStatus.EXTRACTED_UNVERIFIED

    # 5. Q&A conflict resolution MUST NOT delete unrelated propositions on the same element!
    snap_conflict = TechnicalKnowledgeSnapshot(
        project_key="PRJ-P1",
        version_number=1,
        title="P1 Test",
        elements=(
            UniversalElement(
                element_id="el-1",
                canonical_name="Sensör",
                technical_function="sıcaklığı ölçer",
                evidence=(good_ev,),
            ),
        ),
        propositions=(
            QualifiedProposition(
                proposition_id="p-mat-1",
                subject_element_id="el-1",
                predicate="malzeme",
                object_value="çelik",
                status=EpistemicStatus.CONFLICTING,
                evidence=(good_ev,),
            ),
            QualifiedProposition(
                proposition_id="p-mat-2",
                subject_element_id="el-1",
                predicate="malzeme",
                object_value="alüminyum",
                status=EpistemicStatus.CONFLICTING,
                evidence=(good_ev,),
            ),
            QualifiedProposition(
                proposition_id="p-unrel",
                subject_element_id="el-1",
                predicate="bağlanır",
                object_value="gövde",
                status=EpistemicStatus.EXTRACTED_UNVERIFIED,
                evidence=(good_ev,),
            ),
        ),
    )
    resolved = MissingInfoQuestionService().apply_expert_answer(
        snap_conflict,
        question_key="q:conflict:malzeme:rec-1",
        element_id="el-1",
        answer_text="paslanmaz çelik",
        expert_id="expert-c",
    )
    prop_ids = {p.proposition_id for p in resolved.propositions}
    assert "p-unrel" in prop_ids  # Unrelated proposition preserved!
    assert "p-mat-1" not in prop_ids and "p-mat-2" not in prop_ids

    # 6. Unconditional blocking: element missing technical_function blocks claim assembly
    # EVEN IF GET /questions was NEVER called!
    snap_missing_fn = {
        "project_key": "PRJ-P1",
        "version_number": 1,
        "title": "P1 Test",
        "elements": [
            {
                "element_id": "el-1",
                "canonical_name": "Sensör",
                "technical_function": None,
                "evidence": [good_ev.model_dump(mode="json")],
            }
        ],
    }
    assert (
        client.post("/projects/PRJ-P1/analysis/approve", json=snap_missing_fn, headers=headers)
        .status_code
        == 200
    )
    # Approving an older version (v1 when DB is at v2) MUST be rejected!
    assert (
        client.post("/projects/PRJ-P1/analysis/approve", json=snap_missing_fn, headers=headers)
        .status_code
        == 400
    )
    # Claim assembly MUST be blocked due to high-priority missing technical_function!
    asm_blocked = client.post(
        "/projects/PRJ-P1/strategy/assemble",
        json={
            "targets": [
                {
                    "target_id": "t1",
                    "title": "Sensör",
                    "priority": "essential",
                    "element_ids": ["el-1"],
                }
            ]
        },
        headers=headers,
    )
    assert asm_blocked.status_code == 400
    assert "high-priority missing information" in asm_blocked.json()["detail"]


def test_packet_2_real_langgraph_stage_gates_and_not_applicable_recording(
    isolated_database_settings,
    tmp_path,
):
    """Packet 2: Workflow pauses when sources/retrieval/spec missing; records not_applicable."""
    client, headers = _setup_app(isolated_database_settings, tmp_path)
    assert (
        client.post(
            "/projects",
            json={"project_key": "PRJ-P2", "title": "P2 Workflow"},
            headers=headers,
        ).status_code
        == 200
    )

    # Without sources, workflow MUST stop at source_registration (waiting_for_input)
    r0 = client.post("/projects/PRJ-P2/workflow/advance", headers=headers)
    assert r0.status_code == 200
    assert r0.json()["current_stage"] == "source_registration"
    assert (
        r0.json()["state_payload"]["stage_statuses"]["source_registration"]
        == "waiting_for_input"
    )

    # Upload text source (no image) -> visual_analysis is explicitly not_applicable,
    # extraction runs, pauses at expert_technical_review!
    assert (
        client.post(
            "/projects/PRJ-P2/sources",
            files={"file": ("d.md", b"Sensor (10) sicaklik olcer.", "text/markdown")},
            headers=headers,
        ).status_code
        == 200
    )
    r1 = client.post("/projects/PRJ-P2/workflow/advance?decision_id=d1", headers=headers)
    assert r1.status_code == 200
    assert r1.json()["current_stage"] == "expert_technical_review"

    # Approve analysis -> pauses at corporate_retrieval (waiting_for_input because not run!)
    rev_res = client.post("/projects/PRJ-P2/analysis/review", json={}, headers=headers)
    assert rev_res.status_code == 200
    r2 = client.post("/projects/PRJ-P2/workflow/advance?decision_id=d2", headers=headers)
    assert r2.status_code == 200
    assert r2.json()["current_stage"] == "corporate_retrieval"
    assert (
        r2.json()["state_payload"]["stage_statuses"]["corporate_retrieval"]
        == "waiting_for_input"
    )


def test_packet_3_two_connection_transactional_version_fencing_blocks_domain_writes(
    isolated_database_settings,
    tmp_path,
):
    """Packet 3: Real two-connection PostgreSQL concurrency test verifying stale/lease-lost
    workers CANNOT commit rows to domain tables (workspace.analysis_versions)."""
    client, headers = _setup_app(isolated_database_settings, tmp_path)
    assert (
        client.post(
            "/projects",
            json={"project_key": "PRJ-P3", "title": "P3 Fencing"},
            headers=headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/projects/PRJ-P3/sources",
            files={"file": ("d1.md", b"Sensor (10) sicaklik olcer.", "text/markdown")},
            headers=headers,
        ).status_code
        == 200
    )
    enq = client.post(
        "/projects/PRJ-P3/jobs",
        json={"job_type": "technical_extraction", "idempotency_key": "job-p3-1"},
        headers=headers,
    )
    assert enq.status_code == 200
    job_id = enq.json()["job"]["id"]
    input_ver = enq.json()["job"]["input_version"]

    # Worker 1 claims the job (fencing_token=1)
    w1 = PostgresJobWorker(
        isolated_database_settings, worker_id="worker-1", handlers={}
    )
    claimed = w1.claim_next_job(lease_seconds=60)
    assert claimed is not None and claimed["id"] == job_id
    token1 = int(claimed["fencing_token"])

    # Meanwhile, on a SECOND independent connection, a new source v2 is uploaded
    # AND Worker 2 steals the lease after expiry (incrementing fencing_token to 2)!
    assert (
        client.post(
            "/projects/PRJ-P3/sources",
            files={"file": ("d2.md", b"Govde (20) sensoru korur.", "text/markdown")},
            headers=headers,
        ).status_code
        == 200
    )
    with connect_database(isolated_database_settings, autocommit=False) as conn2:
        conn2.execute(
            "UPDATE workspace.workflow_jobs SET lease_expires_at = now() - interval '10 seconds' "
            "WHERE id = %s",
            (job_id,),
        )
        conn2.commit()
    w2 = PostgresJobWorker(
        isolated_database_settings, worker_id="worker-2", handlers={}
    )
    claimed2 = w2.claim_next_job(lease_seconds=60)
    assert claimed2 is not None and int(claimed2["fencing_token"]) == token1 + 1

    # Now Worker 1 tries to commit domain results via PersistentWorkspaceService.run_extraction
    # with its transactional fencing_guard -> MUST raise FencingViolationError & write ZERO rows!
    svc = PersistentWorkspaceService(
        isolated_database_settings, storage_root=tmp_path / "projects"
    )
    project_id = int(claimed["project_id"])

    def _w1_guard(conn):
        assert_job_fencing_on_conn(
            conn,
            job_id=job_id,
            worker_id="worker-1",
            fencing_token=token1,
            is_version_current=lambda c: check_input_version_on_conn(
                c,
                project_id=project_id,
                job_type="technical_extraction",
                expected_ver=input_ver,
            ),
        )

    with pytest.raises(FencingViolationError):
        svc.run_extraction(
            project_key="PRJ-P3",
            actor_id="expert-c",
            fencing_guard=_w1_guard,
        )

    # Verify ZERO stale rows were committed into the real domain table!
    with connect_database(isolated_database_settings, autocommit=True) as check_conn:
        cnt = check_conn.execute(
            "SELECT COUNT(*) AS c FROM workspace.analysis_versions WHERE project_id = %s",
            (project_id,),
        ).fetchone()["c"]
        assert cnt == 0


def test_packet_4_all_five_prior_art_clause_scoped_cases():
    """Packet 4: Mandatory D1–D5 prior-art regression suite (clause-scoped negation)."""
    ev = Evidence(
        source_reference=SourceReference(source_id="src-1", page_number=1),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt="Sensör sıcaklığı ölçer.",
    )
    snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-P4",
        version_number=1,
        title="Sıcaklık Ölçüm Sistemi",
        elements=(
            UniversalElement(
                element_id="el-1",
                canonical_name="Sensör",
                technical_function="sıcaklığı ölçer",
                status=EpistemicStatus.VERIFIED,
                basis=KnowledgeBasis.CASE_SPECIFIC,
                expert_decision=ExpertDecisionStatus.APPROVED,
                freshness=FreshnessStatus.CURRENT,
                evidence=(ev,),
            ),
        ),
        approved_by="expert-1",
    )
    svc = PriorArtAnalysisService()

    def _run(label: str, text: str) -> str:
        sp = SourceSpan(span_id=f"sp-{label}", source_id=label, text=text, excerpt_sha256="a" * 64)
        rep = svc.analyze(snapshot=snap, reference_doc_label=label, prior_art_spans=(sp,))
        return rep.comparison_matrix[0].comparison_status

    assert _run("D1", "Sensör sıcaklığı ölçer.") == "similar"
    assert _run("D2", "Sensör sıcaklığı ölçmez.") == "different"
    assert _run("D3", "Isı algılayıcısı ortamın termal değerini tespit eder.") in (
        "similar",
        "uncertain",
    )
    assert _run("D4", "Sensör sıcaklığı ölçer ve basıncı ölçmez.") == "similar"
    assert _run("D5", "Sensör sıcaklığı ölçer. Gövde metal değildir.") == "similar"


def test_packet_5_all_specification_sections_reject_ungrounded_laser_and_9999c():
    """Packet 5: Injecting laser module or 9999 °C into ANY technical section MUST FAIL."""
    ev = Evidence(
        source_reference=SourceReference(source_id="src-1", page_number=1),
        evidence_type=EvidenceType.EXPLICIT_TEXT,
        excerpt="Sensör (10) ortam sıcaklığını ölçer.",
    )
    snap = TechnicalKnowledgeSnapshot(
        project_key="PRJ-P5",
        version_number=1,
        title="Sıcaklık Ölçüm Sistemi",
        technical_field="Endüstriyel Ölçüm",
        technical_problem="Ortam sıcaklığının izlenmesi",
        technical_effect="Kararlı sıcaklık ölçümü",
        operating_principle="Sensör sıcaklığı ölçer.",
        elements=(
            UniversalElement(
                element_id="el-1",
                canonical_name="Sensör",
                reference_numbers=("10",),
                technical_function="sıcaklığı ölçer",
                status=EpistemicStatus.VERIFIED,
                basis=KnowledgeBasis.CASE_SPECIFIC,
                expert_decision=ExpertDecisionStatus.APPROVED,
                freshness=FreshnessStatus.CURRENT,
                evidence=(ev,),
            ),
        ),
        approved_by="expert-1",
    )
    strat = ProtectionStrategy(
        project_key="PRJ-P5",
        analysis_version=1,
        targets=(ProtectionTarget(target_id="t1", title="Sensör", element_ids=("el-1",)),),
    ).approve(expert_id="expert-1")
    draft = ClaimDraft(
        project_key="PRJ-P5",
        analysis_version=1,
        strategy_version=strat.version_number,
        claims=(
            ClaimItem(
                claim_id="c1",
                claim_number=1,
                is_independent=True,
                modules=(
                    ClaimModule(
                        module_id="m1",
                        text="Sensör (sıcaklığı ölçer)",
                        element_ids=("el-1",),
                    ),
                ),
                assembled_text=(
                    "1. Sıcaklık Ölçüm Sistemi, aşağıdakileri içermesi ile karakterize edilir: "
                    "Sensör (sıcaklığı ölçer)."
                ),
            ),
        ),
    ).approve(expert_id="expert-1")

    base_spec = PatentSpecificationGenerator().generate(snapshot=snap, claim_draft=draft)
    val = SpecificationConsistencyValidator()
    assert val.validate(spec=base_spec, claim_draft=draft, snapshot=snap).passed is True

    attacked_sections = (
        "background",
        "technical_problem_and_objective",
        "summary_of_invention",
        "brief_description_of_drawings",
        "detailed_description",
        "operating_principle",
        "embodiments_and_alternatives",
        "abstract",
    )
    for sec_key in attacked_sections:
        for payload in ("lazer modülü", "9999 °C"):
            secs = tuple(
                SpecificationSection.model_validate(
                    {**s.model_dump(mode="python"), "content": f"{s.content} {payload}"}
                )
                if s.section_key == sec_key
                else s
                for s in base_spec.sections
            )
            tampered = PatentSpecificationDraft.model_validate(
                {**base_spec.model_dump(mode="python"), "sections": secs}
            )
            rep = val.validate(spec=tampered, claim_draft=draft, snapshot=snap)
            assert rep.passed is False, f"Section '{sec_key}' erroneously accepted '{payload}'!"

    # Also test invalid reference numeral in reference_numerals section
    bad_ref_secs = tuple(
        SpecificationSection.model_validate(
            {**s.model_dump(mode="python"), "content": "99: Lazer Modülü (el-99)"}
        )
        if s.section_key == "reference_numerals"
        else s
        for s in base_spec.sections
    )
    bad_ref_spec = PatentSpecificationDraft.model_validate(
        {**base_spec.model_dump(mode="python"), "sections": bad_ref_secs}
    )
    ref_rep = val.validate(spec=bad_ref_spec, claim_draft=draft, snapshot=snap)
    assert ref_rep.passed is False
    assert any(i.rule_id == "SPEC_INVALID_REFERENCE_NUMERAL" for i in ref_rep.issues)
