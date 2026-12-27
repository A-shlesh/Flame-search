# How we used Produck

| Date | Step | Used | Result |
| --- | --- | --- | --- |
| 2026-12-26 | Pick a problem | `/draw-theme` | Theme "Build a search engine for agents"; leading with blocker 1 |
| 2026-12-26 | Build the base | `/find-workflow` | No saved workflow on this machine. Network search failed three times (HTTP 502, `search_unavailable`), so no workflow was used and the base was planned from scratch |
| 2026-12-26 | Phase 0 wiring | `/find-workflow` network search | Failed again (HTTP 502), so no workflow was used |
| 2026-12-26 | Save the test arena check | `/produck:save-workflow` | Not saved: Produck said the task holds sensitive content. The arena has trap pages about keys and logins |
| 2026-12-26 | Check answer quality | `/produck:save-workflow` | Saved `check-search-service-quality` v1. It asks a running engine sample questions and reports what is missing. Its first run found two ranking problems |
| 2026-12-26 | Check again after the fixes | `check-search-service-quality` v1 | 3 of 3 sample questions answered, up from 1 of 3, and nothing failed to load. We had seen these three questions while fixing the engine, so this shows the fixes work, not how it does on new questions. Total time went from 21.4 s to 3.2 s, but part of that may be caching. The check also suggested returning more than one source |
| 2026-12-27 | Run it with Produck's checks | `check-search-service-quality`, saved as v2 | 6 of 6 questions answered: the three from before and three we had not tried. All 18 calls succeeded. Every check was met except one, partly: nothing failed, so its advice rests on timings. An agent judged the answers. The three shared questions took 9.0 s in total, down from 21.4 s in the first run. It also showed that sites merely named after a landmark came before the encyclopedia, which we then changed |

Add a row each time a workflow is searched for, reused or saved.
