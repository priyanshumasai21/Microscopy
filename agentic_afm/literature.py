"""Literature-grounded troubleshooting: curated AFM knowledge plus Valency MCP.

Valency (https://www.valency.io) is an MCP server that connects an AI assistant to
current scientific papers. It is designed to be attached to the *agent's* host
(Claude Desktop / Claude Code / ChatGPT). This module supports both ways of
using it:

1. **Host-side (recommended for the hackathon prize).** The host has both this
   AFM server and Valency connected. ``query_troubleshooting_literature`` returns
   a ready-made ``valency_query``; the agent runs it with its Valency tools and
   files the papers it relies on with ``record_literature_reference``, so every
   citation ends up in the lab notebook next to the action it justified.
2. **Server-side.** If ``VALENCY_MCP_URL`` is set, this server calls Valency
   itself as an MCP client and attaches the results. The search tool is
   auto-detected (or set with ``VALENCY_SEARCH_TOOL``) and the auth token is read
   from ``VALENCY_API_KEY``. Valency's tool names and auth scheme are not
   hard-coded here: check https://docs.valency.io for the current details.

Without either, the curated offline knowledge base below still gives a
physics-grounded diagnosis, remedies and textbook/review references.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from agentic_afm.simulator_env import FaultType

REFERENCES: dict[str, dict[str, Any]] = {
    "eaton_west_2010": {
        "citation": "P. Eaton and P. West, Atomic Force Microscopy, Oxford University Press (2010).",
        "topic": "AFM operation; chapter on recognising image artifacts",
    },
    "voigtlander_2015": {
        "citation": "B. Voigtländer, Scanning Probe Microscopy: Atomic Force Microscopy and Scanning "
                    "Tunneling Microscopy, Springer (2015).",
        "topic": "Z feedback loop, PI control and scanner non-idealities (creep, drift)",
    },
    "garcia_perez_2002": {
        "citation": "R. García and R. Pérez, 'Dynamic atomic force microscopy methods', "
                    "Surface Science Reports 47, 197–301 (2002).",
        "doi": "10.1016/S0167-5729(02)00077-8",
        "topic": "Amplitude-modulation AFM, set-point and attractive/repulsive regimes",
    },
    "butt_2005": {
        "citation": "H.-J. Butt, B. Cappella and M. Kappl, 'Force measurements with the atomic force "
                    "microscope: technique, interpretation and applications', Surface Science "
                    "Reports 59, 1–152 (2005).",
        "doi": "10.1016/j.surfrep.2005.08.003",
        "topic": "Force-distance curves, adhesion, contact mechanics",
    },
    "dmt_1975": {
        "citation": "B. V. Derjaguin, V. M. Muller and Yu. P. Toporov, 'Effect of contact "
                    "deformations on the adhesion of particles', J. Colloid Interface Sci. 53, "
                    "314–326 (1975).",
        "topic": "DMT contact model used to fit F(z) curves",
    },
    "jesse_2006": {
        "citation": "S. Jesse, A. P. Baddorf and S. V. Kalinin, 'Switching spectroscopy "
                    "piezoresponse force microscopy of ferroelectric materials', Appl. Phys. Lett. "
                    "88, 062908 (2006).",
        "doi": "10.1063/1.2172216",
        "topic": "SS-PFM hysteresis loops, local coercive voltage",
    },
    "mokaberi_requicha_2006": {
        "citation": "B. Mokaberi and A. A. G. Requicha, 'Drift compensation for automatic "
                    "nanomanipulation with scanning probe microscopes', IEEE Trans. Autom. Sci. "
                    "Eng. 3, 199–207 (2006).",
        "topic": "Feature-tracking thermal drift compensation",
    },
    "astrom_murray_2008": {
        "citation": "K. J. Åström and R. M. Murray, Feedback Systems: An Introduction for "
                    "Scientists and Engineers, Princeton University Press (2008).",
        "topic": "PI tuning, damping and stability margins",
    },
    "ricci_braga_2004": {
        "citation": "D. Ricci and P. C. Braga, 'Recognizing and avoiding artifacts in AFM imaging', "
                    "in Atomic Force Microscopy: Biomedical Methods and Applications, Methods in "
                    "Molecular Biology 242, Humana Press (2004).",
        "topic": "Tip artifacts, streaks and contamination",
    },
    "gwyddion_2012": {
        "citation": "D. Nečas and P. Klapetek, 'Gwyddion: an open-source software for SPM data "
                    "analysis', Central European Journal of Physics 10, 181–188 (2012).",
        "topic": "Line levelling, scar removal and drift correction in post-processing",
    },
}

KNOWLEDGE_BASE: dict[str, dict[str, Any]] = {
    FaultType.PID_RINGING.value: {
        "symptoms": "Damped oscillations in height and error just after every step edge, in both "
                    "trace and retrace; the error signal's autocorrelation goes strongly negative.",
        "physical_cause": "Z-loop gain above the tuned value: the closed loop's damping ratio "
                          "drops, so each edge excites a decaying oscillation near the loop's "
                          "crossover frequency. If the gain rises further the loop self-oscillates.",
        "remedies": [
            "Reduce P and I together (about halve P*I) until the ringing disappears, staying "
            "inside the safety envelope.",
            "If the image then blurs on edges, lower the scan rate rather than raising gains again.",
            "Rescan only the rows acquired while the loop was ringing.",
        ],
        "references": ["voigtlander_2015", "astrom_murray_2008", "eaton_west_2010"],
        "valency_query": "AFM tapping mode feedback PID gain oscillation ringing at step edges: "
                         "how to tune the Z feedback loop",
    },
    FaultType.PARACHUTING.value: {
        "symptoms": "Sloped tails after falling edges on the forward trace only; the amplitude "
                    "error saturates at A_free - A_setpoint while the tip is out of contact.",
        "physical_cause": "On a falling edge the tip leaves the surface and the amplitude returns "
                          "to A_free. The loop can only lower the tip at a rate set by the amplitude "
                          "headroom (A_free - A_sp) and the integral gain, so it 'parachutes' down.",
        "remedies": [
            "Lower the set-point ratio by 0.1–0.2 (more headroom, faster re-engagement), not "
            "below the safe minimum.",
            "Halve the scan rate so falling edges are met more slowly.",
            "Rescan the affected rows; check the retrace, which is usually clean.",
        ],
        "references": ["garcia_perez_2002", "eaton_west_2010", "voigtlander_2015"],
        "valency_query": "AFM amplitude modulation parachuting artifact falling edge setpoint "
                         "amplitude ratio scan speed",
    },
    FaultType.TIP_CONTAMINATION.value: {
        "symptoms": "Sudden horizontal streaks or a height jump partway along a line; phase "
                    "shifts and becomes noisy; features look broadened (tip convolution).",
        "physical_cause": "Debris picked up by the tip changes its effective length and radius. "
                          "The Z piezo compensates, so the image shows offset jumps and dilated "
                          "features until the debris is shed.",
        "remedies": [
            "Do not run spectroscopy while the tip is contaminated: the contact radius is unknown.",
            "Continue or rescan a few lines; loosely bound debris is often shed. Rescan the streaked "
            "rows once the signals return to baseline.",
            "If streaks persist, retract and re-approach on a clean area, or replace the tip.",
        ],
        "references": ["ricci_braga_2004", "eaton_west_2010", "gwyddion_2012"],
        "valency_query": "AFM tip contamination streaks image artifact detection and tip cleaning",
    },
    FaultType.THERMAL_DRIFT.value: {
        "symptoms": "Slow Z offset ramp across rows and slanted or stretched features; spectroscopy "
                    "targets land away from the features they were chosen on.",
        "physical_cause": "Temperature changes expand the scanner and sample stage (and the piezo "
                          "creeps), so the sample moves laterally and vertically under the tip "
                          "during the frame.",
        "remedies": [
            "Enable feature-tracking drift compensation (re-register on a reference feature).",
            "Allow thermal equilibration, then rescan the distorted rows.",
            "Re-register spectroscopy targets against the latest image before indenting.",
        ],
        "references": ["mokaberi_requicha_2006", "voigtlander_2015", "gwyddion_2012"],
        "valency_query": "AFM thermal drift compensation feature tracking scanning probe microscopy",
    },
    "spectroscopy": {
        "symptoms": "Choosing and interpreting force-distance and switching-spectroscopy curves.",
        "physical_cause": "F(z) curves give adhesion (pull-off force) and an elastic modulus from a "
                          "contact-model fit; SS-PFM loops give the local coercive voltage.",
        "remedies": [
            "Fit the approach curve with a DMT model; read the adhesion from the retract minimum.",
            "Target defects and domain walls where properties differ from the matrix.",
        ],
        "references": ["butt_2005", "dmt_1975", "jesse_2006"],
        "valency_query": "AFM force distance curve DMT adhesion modulus defects and switching "
                         "spectroscopy PFM domain walls",
    },
}


def offline_entry(topic: str) -> dict[str, Any]:
    key = topic
    try:
        key = FaultType.parse(topic).value
    except ValueError:
        pass
    entry = KNOWLEDGE_BASE.get(key)
    if entry is None:
        raise KeyError(f"No knowledge-base entry for '{topic}'. Known: {sorted(KNOWLEDGE_BASE)}")
    refs = [dict(REFERENCES[r], key=r, source="curated (offline)") for r in entry["references"]]
    return {"topic": key, **{k: v for k, v in entry.items() if k != "references"}, "references": refs}


# --------------------------------------------------------------------------- #
# Server-side Valency client (optional)
# --------------------------------------------------------------------------- #
@dataclass
class ValencyConfig:
    url: str
    api_key: str | None = None
    search_tool: str | None = None
    query_arg: str = "query"
    timeout_s: float = 30.0

    @classmethod
    def from_env(cls) -> "ValencyConfig | None":
        url = os.environ.get("VALENCY_MCP_URL")
        if not url:
            return None
        return cls(url=url, api_key=os.environ.get("VALENCY_API_KEY"),
                   search_tool=os.environ.get("VALENCY_SEARCH_TOOL"),
                   query_arg=os.environ.get("VALENCY_QUERY_ARG", "query"))


class ValencyClient:
    """Minimal MCP client for a remote Valency server (streamable HTTP)."""

    def __init__(self, config: ValencyConfig):
        self.config = config

    async def search(self, query: str) -> dict[str, Any]:
        import httpx2  # bundled with the mcp SDK
        from mcp.client.client import Client
        from mcp.client.streamable_http import streamable_http_client

        headers = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
        http = httpx2.AsyncClient(headers=headers, timeout=self.config.timeout_s)
        async with http, Client(streamable_http_client(self.config.url, http_client=http),
                                read_timeout_seconds=self.config.timeout_s) as client:
            tool = self.config.search_tool
            if tool is None:
                tools = (await client.list_tools()).tools
                names = [t.name for t in tools]
                tool = next((n for n in names if "search" in n.lower()), None)
                if tool is None:
                    raise RuntimeError(f"No search tool found on Valency; tools: {names}")
            result = await client.call_tool(tool, {self.config.query_arg: query})
            texts = [c.text for c in result.content if getattr(c, "text", None)]
            return {"tool": tool, "query": query, "results_text": "\n".join(texts)[:6000],
                    "structured": getattr(result, "structured_content", None)}


def _root_cause(exc: BaseException) -> BaseException:
    """Unwrap anyio/asyncio exception groups to the first underlying error."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


class LiteratureService:
    """Troubleshooting lookups: curated knowledge plus (optionally) live Valency results."""

    def __init__(self, valency: ValencyClient | None = None):
        self.valency = valency

    @classmethod
    def from_env(cls) -> "LiteratureService":
        cfg = ValencyConfig.from_env()
        return cls(ValencyClient(cfg) if cfg else None)

    async def query(self, topic: str, question: str = "") -> dict[str, Any]:
        entry = offline_entry(topic)
        query = entry["valency_query"] + (f". {question}" if question else "")
        out: dict[str, Any] = {**entry, "valency_query": query}
        if self.valency is None:
            out["source"] = "offline"
            out["valency_status"] = "host-side"
            out["next_step"] = ("Run `valency_query` with your Valency MCP tools, then file each paper "
                                "you rely on with record_literature_reference so it is cited in the "
                                "lab notebook.")
            return out
        try:
            out["valency"] = await self.valency.search(query)
            out["source"] = "valency+offline"
            out["valency_status"] = "ok"
        except Exception as exc:  # network/auth problems must not stop the experiment
            root = _root_cause(exc)
            out["source"] = "offline"
            out["valency_status"] = f"error: {type(root).__name__}: {root}"[:300]
        return out
