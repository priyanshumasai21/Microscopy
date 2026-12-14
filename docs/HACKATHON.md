# Machine Learning for Microscopy Hackathon 3: event notes

- **Dates:** Dec 15–17, 2026
- **Announcement (MNCF CeNSE, IISc):** https://www.linkedin.com/posts/mncf-cense-iisc-share-7510232795105943560-xOwO
- **Resources page:** https://kaliningroup.github.io/mic_hackathon_3/resources/
- **Digital twin used here:** https://github.com/pycroscopy/DTMicroscope
  (AFM notebooks: `notebooks/AFM/2_AFM_PID_tuning_COLAB_Hackaton.ipynb`,
  `notebooks/AFM/3_AFM_Sparse_Scanning_COLAB_Hackaton.ipynb`)

## Prizes this project targets

From the hackathon repository (`kaliningroup/mic_hackathon_3`, `awards.md` and `resources.md`):

- **Best Use of Valency MCP** (sponsored by Valency): $750 / $500 / $250. Valency connects the
  assistant (Claude or ChatGPT) to current papers. It is free for academics and judged on how
  well it helped the project, not on how many searches were run. Sign up via the Resources page;
  setup guide at https://docs.valency.io. Help: hackathon Slack.
- **Award for Cross-Correlative Measurements & Control in Microscopy** (Zurich Instruments): $1,000.
  This matches the closed-loop control plus targeted spectroscopy here.

How this project uses Valency: the agent gets a literature query for every diagnosed artifact,
runs it through Valency, and files each paper it relies on with `record_literature_reference`.
The lab notebook then shows which paper justified which parameter change (see docs/MCP_SETUP.md).

## Submission checklist

- [ ] Video, about 2 minutes
- [ ] Summary, 1–2 pages (Google Docs preferred)
- [ ] Code: link to this GitHub repository (or a shared drive folder)

## Support

Organizers are on Zoom and Slack from 7:30 PM to 3:30 AM IST daily. The Slack link will be shared later.
