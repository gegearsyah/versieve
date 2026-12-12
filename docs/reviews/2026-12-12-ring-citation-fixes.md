# Ring citation fixes, 2026-12-12

Scope: `paper/versieve-knowledge-as-a-ring.bib` only (manuscript `.tex` untouched; it was being rewritten concurrently). Every entry below was verified by opening an arXiv abstract page, ACL Anthology page, or Hugging Face model card; metadata (authors, title, venue, pages, DOI) was taken from that page. No key was invented where a page could not be opened.

| Item | Page opened (URL) | Bib key | Finding | Manuscript change needed |
|---|---|---|---|---|
| Ubuntu corpus author name | https://aclanthology.org/P19-1374/ | `kummerfeld2019ubuntu` (kept) | Authors confirmed; "Gunasekaran" corrected to "Gunasekara", "Polymenakos, Lazaros C." to "Polymenakos, Lazaros" per the Anthology author list. DOI added. Existing `\citep` calls keep working, no tex edit. |
| Late chunking title and venue | https://arxiv.org/abs/2409.04701 | `gunther2025latechunking` (kept, entry rewritten) | Title is "Late Chunking: Contextual Chunk Embeddings **Using** Long-Context Embedding Models" (not "with"). Authors are Günther, Mohr, Williams, Wang, Xiao (the old Milliken/Geuter/Mastrapas list does not match any arXiv version). No published venue: the claimed "18th EACL System Demonstrations 2025" volume does not exist on the Anthology (`/volumes/2025.eacl-*` all 404), and the arXiv page gives none. Entry is now `@misc` arXiv:2409.04701 (2024). No tex edit; the display text "Late Chunking \citep{gunther2025latechunking}" still resolves. |
| HippoRAG 2 venue | https://arxiv.org/abs/2502.14802 | `gutierrez2025hipporag2` (kept) | Comments field says "ICML 2025". Changed `@misc` to `@inproceedings` with booktitle International Conference on Machine Learning, year 2025. |
| HippoRAG 1 added | https://arxiv.org/abs/2405.14831 | `gutierrez2024hipporag` (new) | "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models", Gutiérrez, Shu, Gu, Yasunaga, Su; NeurIPS 2024 (comments field). Add a citation in the related-work comparison table in the "Community and open-IE GraphRAG" row, or in the intro where the graph-judging lineage is described, as the earlier system preceding HippoRAG 2. |
| TurboRAG venue | https://aclanthology.org/2025.emnlp-main.334/ (bibtex `.bib` file of that page) | `lu2025turborag` (kept) | Venue confirmed: EMNLP 2025 main, pages 6588--6601, DOI 10.18653/v1/2025.emnlp-main.334 (authors match). Added pages and DOI. |
| LFM3 by model card | https://huggingface.co/LiquidAI/LFM3-1.7B | `liquidai2026lfm3card` (new; replaces `liquidai2025lfm3`) | Model card exists (title "LFM3-1.7B", Liquid AI, 2026, tri-hybrid architecture, 256K context). The old entry's title "Hybrid Convolutional, Gated, and Attention-based Foundation Models" and "Technical Release, 2025" were unverifiable. Key renamed (old key `liquidai2025lfm3` -> new key `liquidai2026lfm3card`); the current tex does not cite the old key, so no breakage. The manuscript must add a citation for `liquidai2026lfm3card` wherever the tenth LoRA arm `lfm3-ring-edge` (LFM3-1.7B) is discussed (scope-boundaries / conclusion). |
| Computational chiasmus detection | https://arxiv.org/abs/2501.10739 | `mcgovern2025chiasmus` (new) | "Computational Discovery of Chiasmus in Ancient Religious Text", McGovern, Sirin, Lippincott (2025), arXiv preprint only (no venue on page). Add a citation in the related-work comparison (the literary ring composition row) or in the introduction/representation section where the computational detection of chiasmus is compared against pivoted ring layout. |
| Prompt Cache (modular attention reuse, KV cache) | https://arxiv.org/abs/2311.04934 | `gim2024promptcache` (new) | "Prompt Cache: Modular Attention Reuse for Low-Latency Inference", Gim, Chen, Lee, Sarda, Khandelwal, Zhong; comments field "To appear at MLSys 2024". Cited with booktitle Proceedings of Machine Learning and Systems (MLSys); the PMLR volume/page could not be opened, so none is stated. Add a citation in the KV-cache RAG serving row of the comparison table, or in the cache-survival part of the conclusion. |
| SIGIR 2026 document-position reproduction | https://arxiv.org/abs/2605.27105 | `gabin2026lostinevidence` (new) | "Lost in the Evidence? Reproducing Document Position and Context Size Effects in RAG", Gabín, Perez, Parapar; comments field "Accepted at SIGIR 2026". Add a citation next to `liu2024lostinmiddle` in the "Cross-document pretraining and context order" row or in the position-effect discussion. |

## Keys added, renamed, or removed

- Added: `gutierrez2024hipporag`, `mcgovern2025chiasmus`, `gim2024promptcache`, `gabin2026lostinevidence`, `liquidai2026lfm3card`.
- Renamed: `liquidai2025lfm3` -> `liquidai2026lfm3card` (wrong title/year; model card is the cited artefact). The .tex does not reference the old key.
- All other keys unchanged; existing `\citep` calls continue to resolve.

## Not added

- **van Dolder on the structure of Sura 2 — NOT ADDED.** Crossref, OpenAlex, arXiv and Google Books return no scholarly work by an author named "van Dolder" on the structure of Sura 2 / al-Baqarah, and search-result pages I could actually open show no such reference with an author, title and year. One ungrounded search summary mentioned a possible 1997 Dutch study, but no page behind it could be opened, so the rule "add only after its page is opened" is not met.
- **Mirsattarov — NOT ADDED.** No arXiv, Crossref or OpenAlex record matches the author name; the only web hits are a war veteran's biography page, an unrelated RSC journal mention and social media. Nothing verifiable with the stated author, title and year could be opened, so it is left out.

## Notes

- All booktitles were written without page numbers or ordinals where the opened page did not state them (MLSys 2024, SIGIR 2026, ICML 2025, NeurIPS 2024), so nothing is invented.
- The web-search tool intermittently returned ungrounded LLM summaries instead of results; every citation above rests on a directly opened page meta tag or official `.bib` file, not on those summaries.
