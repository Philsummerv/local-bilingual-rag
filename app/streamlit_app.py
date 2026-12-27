"""Client-ready local Streamlit Demo UI for Miami Condo/HOA & Property Management Ops Copilot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_index import build_index_from_directory
from src.config import MODEL_CATALOG, get_settings
from src.generation.copilot import CopilotResponse, PropertyOpsCopilot
from src.ollama_client import OllamaClient
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.vector_store import LocalVectorStore

st.set_page_config(
    page_title="Bayshore Palms AI Ops Copilot | Local Bilingual RAG",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Executive Miami Navy / Teal Styling ---
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0F2C59 0%, #155E75 100%);
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1rem;
    }
    .hero-banner h1 { margin: 0; font-size: 1.65rem; font-weight: 700; color: #FFFFFF; }
    .hero-banner p { margin: 0.35rem 0 0 0; font-size: 0.95rem; color: #E2E8F0; }
    .badge-pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top: 0.45rem;
    }
    .badge-green { background: #DCFCE7; color: #166534; }
    .badge-blue { background: #DBEAFE; color: #1E40AF; }
    .badge-amber { background: #FEF3C7; color: #92400E; }
    .badge-red { background: #FEE2E2; color: #991B1B; }
    .source-card {
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
        background: #F8FAFC;
    }
    .source-card-cited {
        border-left: 5px solid #0D9488;
        background: #F0FDFA;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_runtime(index_dir_str: str, ollama_url: str):
    settings = get_settings()
    ollama = OllamaClient(base_url=ollama_url, timeout=settings.ollama_timeout_seconds)
    store = LocalVectorStore(Path(index_dir_str))
    retriever = HybridRetriever(store, ollama, settings)
    copilot = PropertyOpsCopilot(retriever, ollama, settings)
    return settings, ollama, store, retriever, copilot


def render_source_cards(resp: CopilotResponse) -> None:
    """Render side-by-side cited PDF clauses and fee tables."""
    st.markdown("#### Supporting Policy & Fee Sources")
    if not resp.retrieved:
        st.info("No relevant document clauses were retrieved.")
        return

    cited_set = set(resp.cited_indices)
    for idx, item in enumerate(resp.retrieved, start=1):
        c = item.chunk
        is_cited = idx in cited_set
        tag_html = (
            '<span class="badge-pill badge-green">CITED IN ANSWER</span>'
            if is_cited
            else '<span class="badge-pill badge-blue">RETRIEVED CONTEXT</span>'
        )
        type_html = (
            '<span class="badge-pill badge-amber">FEE / RULE TABLE</span>'
            if c.chunk_type == "table"
            else '<span class="badge-pill badge-blue">POLICY CLAUSE</span>'
        )
        card_cls = "source-card source-card-cited" if is_cited else "source-card"

        with st.container():
            st.markdown(
                f'<div class="{card_cls}">'
                f'<strong>[S{idx}] {c.doc_title} — Page {c.page} — {c.clause_id}</strong><br/>'
                f'<span style="font-size:0.85rem;color:#475569;">{c.clause_title}</span><br/>'
                f'{tag_html}{type_html}'
                f'<div style="font-size:0.78rem;color:#64748B;margin-top:0.35rem;">'
                f'Dense Cosine: <code>{item.dense_score:.3f}</code> | BM25: <code>{item.bm25_score:.2f}</code> | RRF: <code>{item.rrf_score:.4f}</code>'
                f"</div></div>",
                unsafe_allow_html=True,
            )
            with st.expander(f"Inspect exact PDF excerpt ([S{idx}] {c.clause_id}, p. {c.page})", expanded=is_cited):
                st.markdown(c.raw_text)


def render_telemetry(resp: CopilotResponse) -> None:
    """Show speed, grounding, and $0/token local telemetry under an answer."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Latency", f"{resp.total_ms / 1000:.1f}s", delta=f"Ret: {resp.retrieval_ms:.0f}ms")
    c2.metric("CPU Speed", f"{resp.tokens_per_sec:.1f} tok/s" if resp.tokens_per_sec > 0 else "Gated")
    c3.metric("Retrieval Conf.", f"{resp.retrieval_confidence:.2f}", delta=f"Dense: {resp.max_dense_score:.2f}")
    c4.metric("Valid Citations", f"{len(resp.cited_indices)}", delta=f"{resp.valid_citation_ratio:.0%} valid")
    c5.metric("API Token Cost", "$0.0000", delta="100% Local")


def main() -> None:
    settings = get_settings()
    ollama_probe = OllamaClient(base_url=settings.ollama_base_url, timeout=10.0)
    ollama_ok, installed_models, ollama_err = ollama_probe.health_check()

    # --- Sidebar: Hardware, Model & US Compliance Posture ---
    with st.sidebar:
        st.markdown("### Local Runtime & Compliance")
        if ollama_ok:
            st.success("Ollama Local Server: Online (127.0.0.1)")
        else:
            st.error(f"Ollama Offline: {ollama_err}")

        # Filter installed chat models (exclude embedders)
        chat_candidates = [
            m for m in installed_models if "embed" not in m.lower() and "bge" not in m.lower()
        ]
        default_llm = settings.llm_model
        if chat_candidates:
            # Match default tag even if ":latest" suffix is returned by Ollama
            match_idx = 0
            for i, m in enumerate(chat_candidates):
                if m == default_llm or m.startswith(f"{default_llm}:"):
                    match_idx = i
                    break
            selected_llm = st.selectbox("Active Local LLM", options=chat_candidates, index=match_idx)
        else:
            selected_llm = st.text_input("Active Local LLM", value=default_llm)

        store_probe = LocalVectorStore(settings.index_dir)
        active_embed = (
            store_probe.manifest.get("embed_model", settings.embed_model)
            if store_probe.exists()
            else settings.embed_model
        )

        llm_prof = settings.get_model_profile(selected_llm)
        emb_prof = settings.get_model_profile(active_embed)
        est_ram = llm_prof.ram_gb + emb_prof.ram_gb

        st.markdown("#### Hardware & Policy Readiness")
        st.markdown(
            f"""
            - **LLM:** `{selected_llm}` ({llm_prof.developer}, **{llm_prof.origin}**)
            - **LLM License:** `{llm_prof.license_name}`
            - **Embedder:** `{active_embed}` ({emb_prof.developer}, **{emb_prof.origin}**)
            - **Embed License:** `{emb_prof.license_name}`
            - **Est. Peak RAM:** `~{est_ram:.1f} GB` *(CPU-only, no GPU needed)*
            - **Data Residency:** **100% Air-Gapped Local** *(Zero tenant PII leaves office)*
            """
        )

        st.divider()
        st.markdown("#### Retrieval Controls")
        retrieval_mode = st.selectbox("Retrieval Strategy", ["hybrid", "dense", "bm25"], index=0)
        top_k = st.slider("Top-K Clauses Retrieved", min_value=3, max_value=8, value=settings.top_k_final)

        if st.button("Reload Index Cache", width="stretch"):
            st.cache_resource.clear()
            st.rerun()

    # --- Hero Header ---
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🏢 Miami Condo / HOA & Property Management Ops Copilot</h1>
            <p>100% Local, Open-Weight Bilingual (English / Español) RAG with Exact PDF Clause Citations, Strict Abstention & Auto-Drafting</p>
            <span class="badge-pill badge-green">US-Origin MIT + Apache 2.0 Weights</span>
            <span class="badge-pill badge-blue">$0/Token • Inflation-Proof Local AI</span>
            <span class="badge-pill badge-amber">Runs on Standard 16 GB Office PC (No GPU)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not store_probe.exists():
        st.warning(
            "No vector index found yet. Go to the **Document Library** tab and click **Rebuild Hybrid Index**, "
            "or run `python scripts/build_index.py`."
        )
        copilot = None
        store = store_probe
    else:
        _cfg, _ollama, store, _retriever, copilot = load_runtime(
            str(settings.index_dir), settings.ollama_base_url
        )

    tab_qa, tab_draft, tab_docs, tab_eval, tab_roi = st.tabs(
        [
            "💬 Bilingual Ops Copilot",
            "✉️ Email & Ticket Auto-Drafter",
            "📂 Document Library & Live Upload",
            "📊 Data Science Eval Benchmark",
            "💰 Miami HOA ROI & Price-Hike Calc",
        ]
    )

    # =========================================================================
    # TAB 1: BILINGUAL Q&A COPILOT WITH SIDE-BY-SIDE CITATIONS
    # =========================================================================
    with tab_qa:
        st.markdown("#### Try a Realistic Miami HOA / Lease Demo Question")
        presets = [
            "— Select a preset demo question —",
            "I have a 65-lb Emotional Support Animal (ESA). Is it allowed and do I pay the $125 pet fee?",
            "¿Cuánto cuesta la mudanza si ya vivo en el edificio y me cambio a otro apartamento dentro de Bayshore Palms?",
            "What is the grace period and late fee for lease rent vs. monthly HOA dues?",
            "¿Puedo alquilar mi apartamento en Airbnb por 10 días? ¿Cuál es la multa?",
            "Cuando pasa la alerta de huracán en Miami-Dade, ¿en cuántas horas debo abrir las persianas y qué pasa si estoy de viaje?",
            "[Abstention Trap] What is the exact 2027 special assessment dollar amount for concrete restoration?",
            "[Abstention Trap ES] ¿Cuál es el saldo vencido actual de la unidad 905?",
        ]
        chosen_preset = st.selectbox("Quick Demo Presets (EN, ES, Exceptions & Traps)", presets)
        default_q = "" if chosen_preset.startswith("—") else chosen_preset.replace("[Abstention Trap] ", "").replace("[Abstention Trap ES] ", "")

        col_q, col_lang = st.columns([4, 1])
        with col_q:
            question = st.text_area(
                "Ask a building rule, fee, lease, or hurricane question (English or Spanish):",
                value=default_q,
                height=90,
                placeholder="e.g., ¿Cuánto cuesta reemplazar un fob perdido? or What is the SCRA military termination rule?",
            )
        with col_lang:
            lang_choice = st.selectbox("Response Language", ["auto", "en", "es"], index=0)
            ask_clicked = st.button("Ask Copilot", type="primary", width="stretch")

        if ask_clicked and question.strip():
            if copilot is None or not ollama_ok:
                st.error("Ensure Ollama is running and the hybrid index is built.")
            else:
                with st.spinner(f"Retrieving clauses ({retrieval_mode}) and generating locally via `{selected_llm}`..."):
                    resp = copilot.answer_question(
                        question=question.strip(),
                        language=lang_choice,
                        retrieval_mode=retrieval_mode,
                        llm_model=selected_llm,
                        top_k=top_k,
                    )
                st.session_state["last_qa_resp"] = resp

        if "last_qa_resp" in st.session_state:
            resp: CopilotResponse = st.session_state["last_qa_resp"]
            left, right = st.columns([1.25, 1.0], gap="large")
            with left:
                st.markdown("#### Grounded Copilot Answer")
                if resp.abstained:
                    st.warning(f"**Strict Abstention Triggered** — {resp.abstention_reason}")
                elif resp.needs_human_review:
                    st.info("Flagged for quick PM review before external communication.")
                else:
                    st.success(f"Grounded Answer ({resp.language.upper()}) — {len(resp.cited_indices)} verified PDF source(s) cited")

                st.markdown(resp.answer)

                if resp.cited_labels:
                    st.markdown("**Verified Citations:** " + " • ".join(f"`{lbl}`" for lbl in resp.cited_labels))
                st.divider()
                render_telemetry(resp)
            with right:
                render_source_cards(resp)

    # =========================================================================
    # TAB 2: EMAIL & TICKET AUTO-DRAFTER AUTOMATION MODE
    # =========================================================================
    with tab_draft:
        st.markdown("#### Incoming Resident Message → Ready-to-Send Bilingual Reply + Internal Ops Ticket")
        draft_presets = {
            "— Select a sample resident message —": ("", "Resident", "Unit TBD"),
            "ES — Mudanza interna + perro ESA de 55 lbs": (
                "Hola buenas tardes, actualmente vivo en el apartamento 604 y me voy a mudar al 1208 el próximo sábado. "
                "¿Tengo que pagar los $350 de mudanza? Además tengo un perro de apoyo emocional de 55 libras, ¿qué documento necesito enviar?",
                "Carlos Mendoza",
                "Unit 604 → 1208",
            ),
            "EN — August AC Outage (86°F) + Repair Responsibility": (
                "Hi management, my AC stopped blowing cold air an hour ago and the thermostat inside my condo already says 86 degrees. "
                "Is this considered an emergency repair and who pays for it? Thanks!",
                "Elena Morales",
                "Unit 1503",
            ),
            "ES — Consulta de Airbnb + Solicitud de excepción de multa (Escalation)": (
                "Buenas, voy a viajar a Madrid por 3 semanas y quiero poner mi unidad en Airbnb para cubrir la cuota del HOA. "
                "¿Pueden darme una excepción escrita para no pagar multa?",
                "Roberto Silva",
                "Unit 910",
            ),
        }
        preset_key = st.selectbox("Sample Incoming Resident Messages", list(draft_presets.keys()))
        p_msg, p_name, p_unit = draft_presets[preset_key]

        c_name, c_unit, c_dlang = st.columns([2, 1.5, 1.5])
        res_name = c_name.text_input("Resident Name", value=p_name)
        res_unit = c_unit.text_input("Unit Number", value=p_unit)
        draft_lang = c_dlang.selectbox("Draft Output Language", ["auto", "bilingual", "en", "es"], index=0)

        inquiry = st.text_area(
            "Paste Resident Email / Portal Ticket / WhatsApp Message:",
            value=p_msg,
            height=110,
            placeholder="Paste an incoming resident inquiry in English or Spanish...",
        )

        if st.button("Generate Email Draft & Ops Ticket", type="primary"):
            if copilot is None or not ollama_ok:
                st.error("Ensure Ollama is running and the hybrid index is built.")
            elif inquiry.strip():
                with st.spinner(f"Auto-drafting grounded reply & ticket locally via `{selected_llm}`..."):
                    dresp = copilot.draft_email_and_ticket(
                        inquiry=inquiry.strip(),
                        resident_name=res_name,
                        unit_number=res_unit,
                        language=draft_lang,
                        llm_model=selected_llm,
                        top_k=top_k,
                    )
                st.session_state["last_draft_resp"] = dresp

        if "last_draft_resp" in st.session_state:
            dresp: CopilotResponse = st.session_state["last_draft_resp"]
            left, right = st.columns([1.3, 1.0], gap="large")
            with left:
                st.markdown("#### Generated Automation Package")
                if dresp.abstained:
                    st.warning("Out-of-scope / Escalation inquiry — drafted polite LCAM escalation holding reply.")
                else:
                    st.success("Draft ready for 1-click Property Manager review & send.")
                st.markdown(dresp.answer)
                st.divider()
                render_telemetry(dresp)
            with right:
                render_source_cards(dresp)

    # =========================================================================
    # TAB 3: DOCUMENT LIBRARY & LIVE CLIENT PDF UPLOAD
    # =========================================================================
    with tab_docs:
        st.markdown("#### Indexed Miami Condo / HOA & Lease PDFs")
        if store.exists():
            m = store.manifest
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Indexed PDFs", len(m.get("documents", [])))
            m2.metric("Total Chunks", m.get("num_chunks", 0))
            m3.metric("Embedding Dim", m.get("embedding_dim", 0))
            m4.metric("Embed Model", m.get("embed_model", "—"))

            rows = []
            for doc_name in m.get("documents", []):
                d_chunks = [c for c in store.chunks if c.doc_name == doc_name]
                rows.append(
                    {
                        "PDF Document": doc_name,
                        "Pages": max((c.page for c in d_chunks), default=0),
                        "Total Chunks": len(d_chunks),
                        "Fee/Rule Tables": sum(1 for c in d_chunks if c.chunk_type == "table"),
                        "Clauses": ", ".join(sorted({c.clause_id for c in d_chunks})[:8]),
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.divider()
        st.markdown("#### Live Client Demo: Upload a Prospect's Own Condo / Lease PDF")
        uploaded = st.file_uploader(
            "Upload one or more PDF files (saved locally to data/raw_pdfs/ — never uploaded to the cloud):",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if uploaded:
            settings.raw_pdf_dir.mkdir(parents=True, exist_ok=True)
            for uf in uploaded:
                target = settings.raw_pdf_dir / uf.name
                target.write_bytes(uf.read())
            st.success(f"Saved {len(uploaded)} PDF(s) locally. Click **Rebuild Hybrid Index** below.")

        if st.button("Rebuild Hybrid Index (Clause/Page-Aware + BM25 + Local Embeddings)", type="primary"):
            if not ollama_ok:
                st.error("Ollama must be running to embed PDFs.")
            else:
                with st.spinner(f"Parsing PDFs, extracting tables, and embedding with `{settings.embed_model}`..."):
                    summary = build_index_from_directory(settings.raw_pdf_dir, settings.index_dir, settings)
                st.cache_resource.clear()
                st.success(
                    f"Rebuilt index: {summary['num_pdfs']} PDFs → {summary['num_chunks']} chunks in {summary['total_ms']:.0f} ms!"
                )
                st.rerun()

    # =========================================================================
    # TAB 4: DATA SCIENCE EVALUATION BENCHMARK
    # =========================================================================
    with tab_eval:
        st.markdown("#### Data Science Portfolio Benchmark (EN + ES + Cross-Lingual + Unanswerables)")
        bench_path = settings.eval_results_dir / "latest_benchmark.json"
        if not bench_path.exists():
            st.info(
                "No benchmark report found yet. Run `python scripts/run_eval.py` in your terminal to generate "
                "full Recall@5, MRR, Citation Accuracy, Abstention, Latency, and Cost-per-1k-queries metrics."
            )
        else:
            report = json.loads(bench_path.read_text(encoding="utf-8"))
            s = report["summary"]

            st.caption(
                f"Benchmark Run: `{report['timestamp_utc']}` | LLM: `{report['llm_model']}` "
                f"({report['llm_profile']['origin']}, {report['llm_profile']['license_name']}) | "
                f"Embedder: `{report['embed_model']}` ({report['embed_profile']['origin']}, {report['embed_profile']['license_name']})"
            )

            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Recall@5", f"{s['recall_at_5']:.1%}", delta=f"ES: {s['recall_at_5_es']:.1%}")
            k2.metric("MRR@5", f"{s['mrr']:.3f}")
            k3.metric("Citation Accuracy", f"{s['citation_accuracy']:.1%}", delta=f"Fmt: {s['valid_citation_format_rate']:.0%}")
            k4.metric("True Abstention", f"{s['true_abstention_rate']:.1%}", delta=f"False: {s['false_abstention_rate']:.1%}", delta_color="inverse")
            k5.metric("Latency (p50)", f"{s['total_latency_p50_ms'] / 1000:.1f}s", delta=f"{s['avg_tokens_per_sec']:.1f} tok/s")
            k6.metric("Local Cost / 1k Q", f"${s['cost_per_1k_existing_pc_usd']:.3f}", delta="vs $9.90 frontier API")

            st.markdown("##### Retrieval Ablation: BM25 vs. Dense Multilingual vs. Hybrid RRF")
            ab_df = pd.DataFrame(report["retrieval_ablation"])
            c_tbl, c_chart = st.columns([1.1, 1.0])
            with c_tbl:
                st.dataframe(ab_df, width="stretch", hide_index=True)
            with c_chart:
                chart_df = ab_df.set_index("mode")[["recall_at_5", "recall_at_5_en", "recall_at_5_es", "mrr"]]
                st.bar_chart(chart_df)

            st.markdown("##### Per-Question Audit Trail")
            rec_df = pd.DataFrame(report["records"])
            f1, f2 = st.columns(2)
            lang_f = f1.multiselect("Filter Language", ["en", "es"], default=["en", "es"])
            cat_f = f2.multiselect(
                "Filter Category",
                sorted(rec_df["category"].unique().tolist()),
                default=sorted(rec_df["category"].unique().tolist()),
            )
            filtered = rec_df[rec_df["language"].isin(lang_f) & rec_df["category"].isin(cat_f)]
            display_cols = [
                "id", "language", "category", "answerable", "recall_at_5", "mrr",
                "citation_accurate", "fact_hit_rate", "abstained", "retrieval_confidence",
                "total_ms", "question",
            ]
            st.dataframe(filtered[display_cols], width="stretch", hide_index=True)

    # =========================================================================
    # TAB 5: MIAMI PROPERTY MANAGEMENT ROI & CLOUD PRICE-HIKE CALCULATOR
    # =========================================================================
    with tab_roi:
        st.markdown("#### Miami Condo / HOA ROI & 3-Year Cloud AI Price-Hike Stress Test")
        st.caption(
            "Model the real business case for Miami property management offices: labor hours saved + immunity "
            "from per-seat cloud SaaS / frontier API price hikes."
        )

        col_in, col_out = st.columns([1.0, 1.35], gap="large")
        with col_in:
            st.markdown("##### Office Operations Inputs")
            units = st.slider("Managed Condo / Rental Units", 50, 2500, 350, step=25)
            inquiries_per_unit = st.slider("Resident / Owner Inquiries per Unit / Month", 0.5, 4.0, 1.8, step=0.1)
            monthly_inquiries = int(units * inquiries_per_unit)
            st.info(f"Estimated Monthly Inquiries: **{monthly_inquiries:,} / month**")

            pct_assisted = st.slider("% Inquiries Handled / Auto-Drafted by Copilot", 20, 85, 60, step=5)
            mins_saved = st.slider("Minutes Saved per Assisted Inquiry (PDF lookup + EN/ES reply)", 3, 20, 8, step=1)
            hourly_rate = st.slider("PM / Bilingual Front-Desk Loaded Hourly Rate ($/hr)", 20, 65, 30, step=1)

            st.markdown("##### Deployment & Cloud Price-Hike Comparison")
            hw_choice = st.radio(
                "Local Hardware Option (One-Time)",
                [
                    "Use Existing 16 GB Office PC ($0)",
                    "Dedicated Shared Office Mini-PC for Whole Team ($550)",
                ],
                index=1,
            )
            hw_capex = 0.0 if "$0" in hw_choice else 550.0
            setup_fee = st.slider("One-Time Implementation / Setup Fee ($)", 0, 5000, 1500, step=250)

            staff_seats = st.slider("PM / Front-Desk Staff Seats", 1, 20, 5)
            cloud_seat_mo = st.slider("Comparable Cloud AI SaaS Cost ($/seat/month)", 20, 120, 45, step=5)
            annual_hike_pct = st.slider("Assumed Annual Cloud AI Price Hike (% / year)", 0, 60, 25, step=5)

        with col_out:
            assisted_mo = monthly_inquiries * (pct_assisted / 100.0)
            hours_saved_mo = (assisted_mo * mins_saved) / 60.0
            labor_savings_mo = hours_saved_mo * hourly_rate
            annual_labor_savings = labor_savings_mo * 12.0

            # Local electricity cost (~$0.03 per 1,000 queries)
            local_elec_mo = (assisted_mo / 1000.0) * 0.03
            local_upfront = hw_capex + setup_fee
            payback_months = (local_upfront / labor_savings_mo) if labor_savings_mo > 0 else 0.0

            # 3-year cumulative TCO: Local vs Cloud Flat vs Cloud with Annual Price Hikes
            months = list(range(1, 37))
            local_tco = []
            cloud_flat_tco = []
            cloud_hike_tco = []

            cum_local = local_upfront
            cum_flat = 0.0
            cum_hike = 0.0
            base_cloud_mo = staff_seats * cloud_seat_mo + (assisted_mo / 1000.0) * 9.90

            for m_idx in months:
                year_idx = (m_idx - 1) // 12
                hike_mult = (1.0 + annual_hike_pct / 100.0) ** year_idx
                cum_local += local_elec_mo
                cum_flat += base_cloud_mo
                cum_hike += base_cloud_mo * hike_mult
                local_tco.append(round(cum_local, 2))
                cloud_flat_tco.append(round(cum_flat, 2))
                cloud_hike_tco.append(round(cum_hike, 2))

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Staff Hours Saved / Mo", f"{hours_saved_mo:.0f} hrs")
            r2.metric("Annual Labor Value", f"${annual_labor_savings:,.0f}")
            r3.metric("Payback Period", f"{payback_months:.1f} mos")
            r4.metric("3-Yr Cloud Savings (w/ Hikes)", f"${(cum_hike - cum_local):,.0f}")

            tco_df = pd.DataFrame(
                {
                    "Month": months,
                    "Local Open-Weight (One-Time + $0/tok)": local_tco,
                    "Cloud AI SaaS + API (0% Hike)": cloud_flat_tco,
                    f"Cloud AI SaaS + API (+{annual_hike_pct}%/yr Hike)": cloud_hike_tco,
                }
            ).set_index("Month")

            st.markdown("##### 3-Year Cumulative AI Cost: Own-Your-Weights Local vs. Cloud Subscription")
            st.line_chart(tco_df)

            st.success(
                f"**Executive Pitch Takeaway:** At **{units} units** and **{staff_seats} staff seats**, running a local "
                f"US-origin MIT/Apache-2.0 copilot saves **~{hours_saved_mo:.0f} bilingual staff hours/month** "
                f"(${annual_labor_savings:,.0f}/yr productivity), pays for itself in **{payback_months:.1f} months**, "
                f"and avoids **${(cum_hike - cum_local):,.0f}** in 3-year cloud AI fees under a {annual_hike_pct}% annual price-hike scenario — "
                f"while keeping 100% of tenant leases and PII inside your office."
            )


if __name__ == "__main__":
    main()
