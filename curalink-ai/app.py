from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from textwrap import dedent

import requests
import streamlit as st
from PyPDF2 import PdfReader


PUBMED_SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_SUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
PUBMED_FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
OPENALEX_URL = "https://api.openalex.org/works"
CLINICAL_TRIALS_URL = "https://clinicaltrials.gov/api/v2/studies"
CURRENT_YEAR = datetime.utcnow().year
MAX_PDF_CHARS = 12000


def secret(name: str, default: str = "") -> str:
    return str(st.secrets.get(name, default)).strip()


def timeout_seconds() -> int:
    value = secret("REQUEST_TIMEOUT_SECONDS", "25")
    return int(value) if value.isdigit() else 25


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def location_terms(location: str) -> list[str]:
    chunks = [clean(piece).lower() for piece in re.split(r"[,\-/]", location) if clean(piece)]
    words = {word for piece in chunks for word in piece.split() if len(word) > 2}
    ordered: list[str] = []
    for item in chunks + sorted(words, key=len, reverse=True):
        if item and item not in ordered:
            ordered.append(item)
    return ordered


def location_hit(text: str, location: str) -> bool:
    lower_text = clean(text).lower()
    return any(term in lower_text for term in location_terms(location))


def recency_score(year: int | None) -> float:
    if not year:
        return 0.0
    years_old = max(0, CURRENT_YEAR - year)
    return max(0.0, 3.0 - years_old * 0.35)


def provider_name() -> str:
    return secret("LLM_PROVIDER", "ollama").lower()


def provider_status() -> tuple[str, str]:
    if provider_name() == "openai_compatible":
        base_url = secret("OPENAI_COMPAT_BASE_URL")
        api_key = secret("OPENAI_COMPAT_API_KEY")
        model = secret("OPENAI_COMPAT_MODEL", "open-source-model")
        if base_url and api_key and model:
            return "Configured", f"Hosted open-source model ready: `{model}`"
        return "Missing config", "Add the OpenAI-compatible secrets for your hosted open-source model."

    base_url = secret("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model = secret("OLLAMA_MODEL", "llama3.1:8b")
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        response.raise_for_status()
        models = {item.get("name", "") for item in response.json().get("models", [])}
        if model in models:
            return "Connected", f"Ollama is ready with `{model}`"
        return "Model missing", f"Ollama responded, but `{model}` is not installed yet."
    except Exception as exc:  # noqa: BLE001
        return "Offline", f"Ollama is not reachable: {exc}"


def llm(messages: list[dict[str, str]]) -> str:
    if provider_name() == "openai_compatible":
        response = requests.post(
            f"{secret('OPENAI_COMPAT_BASE_URL').rstrip('/')}/chat/completions",
            headers={
                "Authorization": f"Bearer {secret('OPENAI_COMPAT_API_KEY')}",
                "Content-Type": "application/json",
            },
            json={
                "model": secret("OPENAI_COMPAT_MODEL", "open-source-model"),
                "messages": messages,
                "temperature": 0.2,
            },
            timeout=timeout_seconds(),
        )
        response.raise_for_status()
        return clean(response.json()["choices"][0]["message"]["content"])

    response = requests.post(
        f"{secret('OLLAMA_BASE_URL', 'http://localhost:11434').rstrip('/')}/api/chat",
        json={
            "model": secret("OLLAMA_MODEL", "llama3.1:8b"),
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=timeout_seconds(),
    )
    response.raise_for_status()
    return clean(response.json().get("message", {}).get("content", ""))


def pubmed_abstract_map(ids: list[str]) -> dict[str, dict[str, str]]:
    if not ids:
        return {}

    response = requests.get(
        PUBMED_FETCH_URL,
        params={"db": "pubmed", "id": ",".join(ids), "retmode": "xml"},
        timeout=timeout_seconds(),
    )
    response.raise_for_status()
    root = ET.fromstring(response.text)
    records: dict[str, dict[str, str]] = {}

    for article in root.findall(".//PubmedArticle"):
        pmid = clean(article.findtext(".//PMID"))
        abstract_parts = [
            clean("".join(node.itertext()))
            for node in article.findall(".//Abstract/AbstractText")
            if clean("".join(node.itertext()))
        ]
        affiliations = [
            clean("".join(node.itertext()))
            for node in article.findall(".//AffiliationInfo/Affiliation")
            if clean("".join(node.itertext()))
        ]
        records[pmid] = {"abstract": " ".join(abstract_parts), "affiliations": " ".join(affiliations)}

    return records


@st.cache_data(show_spinner=False, ttl=900)
def pubmed_results(disease: str, location: str) -> list[dict]:
    esearch = requests.get(
        PUBMED_SEARCH_URL,
        params={
            "db": "pubmed",
            "term": f'("{disease}"[Title/Abstract] OR "{disease}"[MeSH Terms])',
            "retmode": "json",
            "retmax": 10,
            "sort": "relevance",
        },
        timeout=timeout_seconds(),
    )
    esearch.raise_for_status()
    ids = esearch.json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []

    summary = requests.get(
        PUBMED_SUMMARY_URL,
        params={"db": "pubmed", "id": ",".join(ids), "retmode": "json"},
        timeout=timeout_seconds(),
    )
    summary.raise_for_status()
    raw = summary.json().get("result", {})
    abstracts = pubmed_abstract_map(ids)
    results = []

    for pmid in ids:
        item = raw.get(pmid, {})
        year_match = re.search(r"(19|20)\d{2}", item.get("pubdate", ""))
        year = int(year_match.group()) if year_match else None
        abstract = abstracts.get(pmid, {}).get("abstract", "")
        affiliation_blob = abstracts.get(pmid, {}).get("affiliations", "")
        loc_bonus = 1.3 if location_hit(f"{abstract} {affiliation_blob}", location) else 0.0
        results.append(
            {
                "kind": "publication",
                "source": "PubMed",
                "title": clean(item.get("title", "Untitled publication")),
                "label": item.get("fulljournalname") or item.get("source") or "PubMed",
                "year": year,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "summary": abstract or "Abstract not available from PubMed.",
                "score": 5.0 + recency_score(year) + loc_bonus,
                "why": "Location-aware signal found." if loc_bonus else "Strong disease relevance from PubMed.",
            }
        )

    return sorted(results, key=lambda item: item["score"], reverse=True)


def openalex_abstract(index: dict | None) -> str:
    if not index:
        return ""

    max_pos = max((position for positions in index.values() for position in positions), default=-1)
    words = [""] * (max_pos + 1)
    for word, positions in index.items():
        for position in positions:
            words[position] = word
    return clean(" ".join(words))


@st.cache_data(show_spinner=False, ttl=900)
def openalex_results(disease: str, location: str) -> list[dict]:
    response = requests.get(
        OPENALEX_URL,
        params={
            "search": disease,
            "per-page": 10,
            "filter": "language:en,from_publication_date:2019-01-01",
            "sort": "relevance_score:desc",
        },
        timeout=timeout_seconds(),
    )
    response.raise_for_status()
    results = []

    for item in response.json().get("results", []):
        abstract = openalex_abstract(item.get("abstract_inverted_index"))
        countries = " ".join(
            country
            for authorship in item.get("authorships", [])
            for country in authorship.get("countries", [])
        )
        citations = item.get("cited_by_count", 0)
        loc_bonus = 1.0 if location_hit(f"{abstract} {countries}", location) else 0.0
        results.append(
            {
                "kind": "publication",
                "source": "OpenAlex",
                "title": clean(item.get("display_name") or item.get("title") or "Untitled work"),
                "label": item.get("primary_location", {}).get("source", {}).get("display_name", "OpenAlex"),
                "year": item.get("publication_year"),
                "url": item.get("primary_location", {}).get("landing_page_url") or item.get("id") or "",
                "summary": abstract or "Abstract not available from OpenAlex.",
                "score": 4.0 + recency_score(item.get("publication_year")) + math.log1p(citations) * 0.45 + loc_bonus,
                "why": "High OpenAlex relevance score with location-aware bonus."
                if loc_bonus
                else "High OpenAlex relevance score.",
                "citations": citations,
            }
        )

    return sorted(results, key=lambda item: item["score"], reverse=True)


def trial_status_score(status: str) -> float:
    weights = {
        "RECRUITING": 3.4,
        "NOT_YET_RECRUITING": 3.0,
        "ACTIVE_NOT_RECRUITING": 2.3,
        "COMPLETED": 1.8,
    }
    return weights.get((status or "").upper(), 1.0)


@st.cache_data(show_spinner=False, ttl=900)
def trial_results(disease: str, location: str) -> list[dict]:
    response = requests.get(
        CLINICAL_TRIALS_URL,
        params={"query.cond": disease, "query.locn": location, "pageSize": 12},
        timeout=timeout_seconds(),
    )
    response.raise_for_status()
    results = []

    for study in response.json().get("studies", []):
        protocol = study.get("protocolSection", {})
        identity = protocol.get("identificationModule", {})
        status_module = protocol.get("statusModule", {})
        description = protocol.get("descriptionModule", {})
        locations = protocol.get("contactsLocationsModule", {}).get("locations", [])
        matches = []

        for site in locations:
            site_text = ", ".join(
                filter(
                    None,
                    [clean(site.get("city", "")), clean(site.get("state", "")), clean(site.get("country", ""))],
                )
            )
            if site_text and location_hit(site_text, location):
                matches.append(site_text)

        last_update = status_module.get("lastUpdatePostDateStruct", {}).get("date", "")
        year_match = re.search(r"(19|20)\d{2}", last_update)
        year = int(year_match.group()) if year_match else None
        nct_id = identity.get("nctId", "")
        status = status_module.get("overallStatus", "UNKNOWN")
        results.append(
            {
                "kind": "trial",
                "title": clean(identity.get("briefTitle", "Untitled trial")),
                "status": status,
                "phase": ", ".join(protocol.get("designModule", {}).get("phases", [])) or "Not listed",
                "summary": clean(description.get("briefSummary", "Summary not available.")),
                "url": f"https://clinicaltrials.gov/study/{nct_id}" if nct_id else "https://clinicaltrials.gov/",
                "nct_id": nct_id,
                "matches": matches[:4],
                "score": trial_status_score(status) + recency_score(year) + min(len(matches), 4) * 0.25,
                "last_update": last_update,
            }
        )

    return sorted(results, key=lambda item: item["score"], reverse=True)


def merged_publications(disease: str, location: str) -> list[dict]:
    seen: set[str] = set()
    merged = []
    combined = pubmed_results(disease, location) + openalex_results(disease, location)
    for item in sorted(combined, key=lambda record: record["score"], reverse=True):
        key = clean(item["title"]).lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
        if len(merged) >= 8:
            break
    return merged


def evidence_context(publications: list[dict], trials: list[dict]) -> str:
    lines = ["PUBLICATIONS"]
    for index, item in enumerate(publications[:6], start=1):
        lines.append(
            f"P{index}: {item['title']}. Source: {item['label']}. Year: {item.get('year') or 'Unknown'}. "
            f"Why relevant: {item['why']}. Summary: {item['summary']}. URL: {item['url']}"
        )
    lines.append("TRIALS")
    for index, item in enumerate(trials[:6], start=1):
        match_text = ", ".join(item["matches"]) if item["matches"] else "No exact top-site match listed."
        lines.append(
            f"T{index}: {item['title']}. Status: {item['status']}. Phase: {item['phase']}. "
            f"Last update: {item['last_update']}. Matching sites: {match_text}. "
            f"Summary: {item['summary']}. URL: {item['url']}"
        )
    return "\n".join(lines)


def history_context() -> str:
    if not st.session_state["history"]:
        return "No prior conversation."
    return "\n".join(f"{item['role'].upper()}: {item['content']}" for item in st.session_state["history"][-4:])


def research_answer(
    disease: str,
    location: str,
    question: str,
    publications: list[dict],
    trials: list[dict],
) -> tuple[str, bool]:
    question = clean(question) or "What are the latest research-backed insights and relevant clinical trial options?"
    system_prompt = (
        "You are CuraLink AI, a medical research assistant. "
        "Use only the supplied evidence. Do not diagnose. Cite evidence keys like [P1] and [T2]."
    )
    user_prompt = dedent(
        f"""
        Disease or condition: {disease}
        Location: {location}
        User question: {question}

        Recent conversation:
        {history_context()}

        Evidence:
        {evidence_context(publications, trials)}

        Format the answer with these headings:
        1. Research Snapshot
        2. What the Publications Suggest
        3. Clinical Trial Outlook
        4. Why Location Matters
        5. Follow-Up Questions to Ask a Doctor or Research Team
        6. Safety Note
        """
    ).strip()

    try:
        answer = llm([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}])
        return answer, True
    except Exception:  # noqa: BLE001
        fallback = [
            f"### Research Snapshot for {disease}",
            f"Location focus: {location}",
            "",
            "### What surfaced most strongly",
        ]
        for index, item in enumerate(publications[:3], start=1):
            fallback.append(
                f"- [P{index}] {item['title']} ({item.get('year') or 'Year not listed'}, {item['label']}) "
                f"- {item['why']}"
            )
        if not publications:
            fallback.append("- No strong publication matches were returned in the current search.")
        fallback.append("")
        fallback.append("### Clinical Trial Outlook")
        for index, item in enumerate(trials[:3], start=1):
            match_text = ", ".join(item["matches"]) if item["matches"] else "no exact top-site match surfaced"
            fallback.append(f"- [T{index}] {item['title']} ({item['status']}, {item['phase']}) - {match_text}")
        if not trials:
            fallback.append("- No clinical trial matches were returned in the current search.")
        fallback.append("")
        fallback.append("### Safety Note")
        fallback.append("- Connect Ollama or a hosted open-source model endpoint to enable full narrative answers.")
        return "\n".join(fallback), False


def extract_pdf_text(file) -> str:
    reader = PdfReader(file)
    extracted_pages = [clean(page.extract_text() or "") for page in reader.pages]
    return "\n\n".join(text for text in extracted_pages if text)


def pdf_answer(name: str, text: str) -> tuple[str, bool]:
    prompt = dedent(
        f"""
        You are CuraLink AI, a medical research assistant.
        Summarize this PDF in plain language.

        File: {name}
        Text:
        {text[:MAX_PDF_CHARS]}

        Format the answer with these headings:
        1. Document Type
        2. Key Findings
        3. Methodology
        4. Practical Insights
        5. Limitations
        6. Questions Worth Following Up
        """
    ).strip()

    try:
        return (
            llm(
                [
                    {"role": "system", "content": "Summarize medical PDFs carefully and preserve uncertainty."},
                    {"role": "user", "content": prompt},
                ]
            ),
            True,
        )
    except Exception:  # noqa: BLE001
        fallback = (
            "### Document Type\nUploaded PDF\n\n### Key Findings\nPDF text was extracted, but an LLM provider is not connected yet."
            "\n\n### Methodology\nConnect Ollama or a hosted open-source model endpoint to enable full briefings."
            "\n\n### Practical Insights\nThe extraction path is working, so the file is ready for summarization."
            "\n\n### Limitations\nThis fallback does not interpret the study findings."
            "\n\n### Questions Worth Following Up\n- What patient group was studied?\n- What outcome measures were used?\n- How generalizable are the findings?"
        )
        return fallback, False


def render_item(item: dict, prefix: str, index: int) -> None:
    st.markdown(f"**{prefix}{index}. {item['title']}**")
    if item["kind"] == "publication":
        year = item.get("year") or "Year unknown"
        st.caption(f"{item['source']} | {item['label']} | {year} | score {item['score']:.1f}")
        st.write(item["summary"][:500] + ("..." if len(item["summary"]) > 500 else ""))
        st.write(f"Why it ranked: {item['why']}")
    else:
        st.caption(f"{item['status']} | {item['phase']} | score {item['score']:.1f}")
        st.write(item["summary"][:500] + ("..." if len(item["summary"]) > 500 else ""))
        if item["matches"]:
            st.write("Matching sites: " + ", ".join(item["matches"]))
    st.markdown(f"[Open source]({item['url']})")


def init_state() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("publications", [])
    st.session_state.setdefault("trials", [])
    st.session_state.setdefault("answer", "")
    st.session_state.setdefault("used_llm", False)
    st.session_state.setdefault("active_disease", "")
    st.session_state.setdefault("active_location", "")


def reset_case() -> None:
    st.session_state["history"] = []
    st.session_state["publications"] = []
    st.session_state["trials"] = []
    st.session_state["answer"] = ""
    st.session_state["used_llm"] = False
    st.session_state["active_disease"] = ""
    st.session_state["active_location"] = ""


def main() -> None:
    st.set_page_config(page_title="CuraLink AI", page_icon="AI", layout="wide")
    st.markdown(
        "<style>.stApp{background:linear-gradient(180deg,#faf7f1 0%,#f1f5f4 100%);}</style>",
        unsafe_allow_html=True,
    )

    init_state()

    status, note = provider_status()
    st.sidebar.header("Assignment Fit")
    st.sidebar.markdown(
        "- Disease plus location flow\n"
        "- PubMed, OpenAlex, and ClinicalTrials\n"
        "- Conversation memory\n"
        "- Open-source LLM path\n"
        "- PDF summarizer bonus"
    )
    st.sidebar.markdown("---")
    st.sidebar.write(f"Provider: `{provider_name()}`")
    st.sidebar.write(f"Status: **{status}**")
    st.sidebar.caption(note)
    if st.sidebar.button("Start New Case", use_container_width=True):
        reset_case()

    st.title("CuraLink AI - Medical Research Assistant")
    st.markdown(
        "Ask about a disease, add a location, and get research-backed publications plus clinical trials in one view."
    )

    metrics = st.columns(3)
    metrics[0].metric("Evidence sources", "3")
    metrics[1].metric("Conversation turns", len(st.session_state["history"]))
    metrics[2].metric("Model status", status)

    research_tab, evidence_tab, pdf_tab = st.tabs(
        ["Research Assistant", "Evidence Board", "PDF Briefing"]
    )

    with research_tab:
        with st.form("research-form"):
            disease = st.text_input(
                "Disease or condition",
                value=st.session_state["active_disease"],
                placeholder="Example: lung cancer",
            )
            location = st.text_input(
                "Location",
                value=st.session_state["active_location"],
                placeholder="Example: India or Boston, MA",
            )
            question = st.text_area(
                "Research question",
                placeholder="Example: What are the latest treatments and active trials near me?",
                height=140,
            )
            refresh = st.checkbox("Refresh evidence from live APIs", value=True)
            submitted = st.form_submit_button(
                "Analyze Research Landscape",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            disease = clean(disease)
            location = clean(location)
            question = clean(question)
            if not disease or not location:
                st.error("Please enter both a disease and a location.")
            else:
                needs_refresh = (
                    refresh
                    or disease != st.session_state["active_disease"]
                    or location != st.session_state["active_location"]
                    or not st.session_state["publications"]
                )
                try:
                    with st.spinner("Collecting publications and clinical trials..."):
                        if needs_refresh:
                            st.session_state["publications"] = merged_publications(disease, location)
                            st.session_state["trials"] = trial_results(disease, location)
                        answer, used_llm = research_answer(
                            disease,
                            location,
                            question,
                            st.session_state["publications"],
                            st.session_state["trials"],
                        )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Unable to fetch live evidence right now: {exc}")
                else:
                    st.session_state["active_disease"] = disease
                    st.session_state["active_location"] = location
                    st.session_state["answer"] = answer
                    st.session_state["used_llm"] = used_llm
                    st.session_state["history"].append(
                        {
                            "role": "user",
                            "content": (
                                f"Disease: {disease}\n"
                                f"Location: {location}\n"
                                f"Question: {question or 'General evidence overview'}"
                            ),
                        }
                    )
                    st.session_state["history"].append({"role": "assistant", "content": answer})

        if st.session_state["answer"]:
            st.success("Research scan complete.")
            st.markdown(st.session_state["answer"])
            st.download_button(
                "Download Research Brief",
                data=st.session_state["answer"],
                file_name="curalink-research-brief.md",
                mime="text/markdown",
                use_container_width=True,
            )
            if st.session_state["history"]:
                with st.expander("Recent conversation memory"):
                    for item in st.session_state["history"][-6:]:
                        st.write(f"{item['role'].upper()}:")
                        st.write(item["content"])

    with evidence_tab:
        pubs = st.session_state["publications"]
        trials = st.session_state["trials"]
        info = st.columns(3)
        info[0].metric("Ranked publications", len(pubs))
        info[1].metric("Clinical trials", len(trials))
        info[2].metric("Recruiting now", sum(1 for item in trials if item["status"].upper() == "RECRUITING"))

        left, right = st.columns(2)
        with left:
            st.subheader("Publications")
            if pubs:
                for index, item in enumerate(pubs[:6], start=1):
                    render_item(item, "P", index)
            else:
                st.info("Run a research search first.")

        with right:
            st.subheader("Clinical Trials")
            if trials:
                for index, item in enumerate(trials[:6], start=1):
                    render_item(item, "T", index)
            else:
                st.info("Run a research search first.")

    with pdf_tab:
        uploaded_file = st.file_uploader("Choose a medical paper or report", type=["pdf"])
        if uploaded_file is not None and st.button("Summarize PDF", use_container_width=True):
            with st.spinner("Extracting and summarizing the PDF..."):
                extracted = extract_pdf_text(uploaded_file)
                if not extracted:
                    st.error("No readable text was extracted from this PDF.")
                else:
                    answer, _ = pdf_answer(uploaded_file.name, extracted)
                    st.success("PDF briefing complete.")
                    st.markdown(answer)
                    with st.expander("Preview extracted text"):
                        st.text_area(
                            "Extracted text",
                            value=extracted[:3000],
                            height=260,
                            disabled=True,
                            label_visibility="collapsed",
                        )
                    st.download_button(
                        "Download PDF Brief",
                        data=answer,
                        file_name="curalink-pdf-brief.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )

    st.markdown("---")
    st.markdown(
        "This prototype is for research support only. It does not replace a licensed clinician, diagnosis, or emergency care."
    )


if __name__ == "__main__":
    main()
