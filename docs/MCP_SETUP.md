# Running the AFM MCP server with an AI agent

The server exposes the AFM digital twin as safety-gated MCP tools. An AI agent (Claude Desktop,
Claude Code, or any MCP client) drives the experiment; a second MCP server, **Valency**, gives
the same agent access to current scientific literature. Every diagnosis, safety decision,
parameter change, rescan, spectroscopy point and cited paper lands in
`outputs/run_<time>/experiment_log.md` and `metrics.json`.

## 1. Start the AFM server

```bash
pip install -r requirements.txt
python -m agentic_afm.afm_mcp_server                    # stdio (for Claude Desktop / Code)
python -m agentic_afm.afm_mcp_server --transport streamable-http --port 8765   # HTTP at /mcp
```

Options: `--pixels 128 --seed 0 --out-dir outputs/demo`, or `--dtmicroscope-dataset
third_party/dset_spm1.h5` to scan a real DTMicroscope AFM dataset. The first start trains and
caches the artifact detector (about a minute); later starts load it from `models/`.

**Claude Code:** the repository's `.mcp.json` registers the server automatically when you open
the project (approve it when prompted).

**Claude Desktop:** add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "afm-digital-twin": {
      "command": "python",
      "args": ["-m", "agentic_afm.afm_mcp_server", "--out-dir", "outputs/desktop_run"],
      "cwd": "/absolute/path/to/Microscopy"
    }
  }
}
```

## 2. Connect Valency (literature)

Create a free academic account at Valency (sign-up link on the hackathon Resources page) and
follow the setup guide at https://docs.valency.io to add Valency to the same assistant. The
exact connection URL and sign-in method are in that guide.

There are two ways the AFM server uses it:

* **Host-side (default, no configuration here).** `query_troubleshooting_literature` returns the
  physics of the artifact, curated references and a `valency_query`. The agent runs that query
  with its Valency tools and files every paper it relies on with `record_literature_reference`,
  so the notebook ties each citation to the action it justified.
* **Server-side (optional).** Set these and the AFM server queries Valency itself:

  ```bash
  export VALENCY_MCP_URL="<Valency MCP endpoint from docs.valency.io>"
  export VALENCY_API_KEY="<token, if your account issues one>"
  export VALENCY_SEARCH_TOOL="<tool name>"   # optional: auto-detects a tool with 'search' in its name
  export VALENCY_QUERY_ARG="query"           # optional: argument name of that tool
  ```

  If Valency is unreachable the server falls back to the curated references and records the
  error in the result (`valency_status`); the experiment never stops for a literature lookup.

## 3. Tools

| Tool | What it does |
|---|---|
| `get_instrument_status` | Progress, parameters, safe envelope, open artifact events, pending corrupted rows |
| `scan_next_lines` | Advance the raster; every line is screened by the online artifact detector |
| `get_latest_scan_lines` | Recent trace/retrace lines (height, phase, amplitude, error), downsampled |
| `detect_scan_artifact` | Type, confidence, corrupted rows, severity and a suggested remedy, judged only on lines since the last parameter change |
| `update_scan_params` | Scan rate, set-point, P/I gains, drift correction, through the tip-protection layer |
| `rescan_line_window` | Re-acquire only the corrupted rows and re-check them |
| `propose_spectroscopy_targets` | Gaussian-process active learner: where to measure next |
| `acquire_point_spectroscopy` | F(z) or SS-PFM curve with extracted properties; refused while the tip is contaminated |
| `query_troubleshooting_literature` | Physics, remedies, references and a Valency query for an artifact |
| `record_literature_reference` | File a paper (e.g. from Valency) in the notebook |
| `get_lab_notebook` / `finalize_notebook` | Read the notebook; write the reference list and final metrics |
| `inject_fault` | **Simulation only**: inject an artifact for a demo |
| `reset_frame` | New frame with the current parameters |

## 4. Tip-protection safety layer

Each parameter has a soft envelope (clamp and explain) and a hard envelope (reject the whole
command, nothing changes). There are also per-command step limits and cross-checks:

| Check | Clamp | Reject | Physics |
|---|---|---|---|
| Scan rate | above the tip-speed limit (10 µm/s × √min(P·I, 1)) | above 2× that | the Z loop cannot follow topography; the tip strikes edges |
| Set-point A_sp/A_free | outside 0.35–0.92 | outside 0.20–0.98 | hard contact wears the tip; too little headroom loses the surface |
| P, I gains | outside 0.1–2.5, or a step larger than ×2.5 | outside 0.02–6 | loop transients, self-oscillation, or crashes on rising edges |
| Loop gain P·I | above 2.5 (both scaled down) | above 5 | damping ≈ 0.75/(P·I): sustained ringing taps the tip into the surface |
| Lowering gains | scan rate reduced to the new bandwidth limit | | lower gain means lower bandwidth |
| Spectroscopy | | outside the frame, tip contaminated, wear budget used | debris changes the contact radius and can be pressed into the sample |
| Rescans | trimmed to the frame, at most 32 rows per call | entirely outside the frame | check that a fix worked before spending more scan time |

## 5. A prompt to try

> Scan the sample with the AFM tools. Watch for artifacts. When one appears, look up its physics,
> search Valency for supporting papers and record the ones you use, fix the scan parameters within
> the safety limits, and rescan only the corrupted rows. When the frame is clean, spend at most 15
> spectroscopy points on the most interesting sites. Finish by finalising the lab notebook.

For a live demo, inject a fault mid-scan with `inject_fault` (for example `pid_ringing` or
`parachuting`).
