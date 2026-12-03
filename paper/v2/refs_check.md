# Reference check for paper/v2/refs.tex (2026-12-03)

Metadata sources: Crossref API `api.crossref.org/works/<doi>` (authors, venue, volume, issue, pages), arXiv API
`export.arxiv.org/api/query` (author lists, comments), OpenAlex records, alphaXiv full text/report (descriptions).
"Description" = the sentence in related.tex was checked against the abstract or paper text named.

| # | key | how verified | still unverified / notes |
|---|---|---|---|
| 1 | viola2001cascade | Crossref 10.1109/cvpr.2001.990517 (vol 1, pp I-511–I-518); description vs OpenAlex abstract | Crossref gives no print date; year 2001 from proceedings title |
| 2 | kang2017noscope | Crossref 10.14778/3137628.3137664 (10(11):1586–1597); description vs alphaXiv text 1703.02529 | — |
| 3 | hsieh2018focus | arXiv API 1801.03493 (7 authors); description vs alphaXiv text | OSDI 2018 venue/pages not seen in any record; cited as arXiv |
| 4 | canel2019filterforward | arXiv API 1905.13536 (8 authors; comment: extended version of SysML '19 paper); description vs alphaXiv text | SysML proceedings pages not seen |
| 5 | li2020reducto | Crossref 10.1145/3387514.3405874 (pp 359–376); description (51–97%) vs OpenAlex abstract | — |
| 6 | chen2015glimpse | Crossref 10.1145/2809695.2809711 (pp 155–168); description vs OpenAlex abstract | — |
| 7 | zhang2017videostorm | OpenAlex W2599379624 (NSDI, pp 377–392, usenix.org landing page); description vs abstract | no DOI exists in record (USENIX) |
| 8 | jiang2018chameleon | Crossref 10.1145/3230543.3230574 (pp 253–266); description vs OpenAlex abstract | — |
| 9 | zhang2018awstream | Crossref 10.1145/3230543.3230554 (pp 236–252); description vs OpenAlex abstract | — |
| 10 | du2020dds | Crossref 10.1145/3387514.3405887 (pp 557–570); description vs OpenAlex abstract | — |
| 11 | xu2023evasurvey | Crossref 10.1109/comst.2023.3323091 (25(4):2951–2982) | described only by its title (survey); abstract not re-read |
| 12 | zhang1993partitioning | Crossref 10.1007/bf01210504 (1(1):10–28) | no abstract available; "twin-comparison for gradual transitions" rests on the Semantic Scholar machine TLDR. Check the paper before submission |
| 13 | zivkovic2004gmm | Crossref 10.1109/icpr.2004.1333992 (Vol. 2, pp 28–31); description vs OpenAlex abstract | — |
| 14 | zivkovic2006density | Crossref 10.1016/j.patrec.2005.11.005 (27(7):773–780) | no abstract; "non-parametric density estimate" from Semantic Scholar machine TLDR |
| 15 | wang2004ssim | Crossref 10.1109/tip.2003.819861 (13(4):600–612); description vs OpenAlex abstract | — |
| 16 | leys2013mad | Crossref 10.1016/j.jesp.2013.03.013 (49(4):764–766) | no abstract; claim follows the paper's title only |
| 17 | redmon2016yolo | Crossref 10.1109/cvpr.2016.91 (pp 779–788); description vs abstract | — |
| 18 | redmon2018yolov3 | arXiv API 1804.02767 (2 authors, "Tech Report"); "multi-scale predictions" vs alphaXiv report | — |
| 19 | wang2023yolov7 | Crossref 10.1109/cvpr52729.2023.00721 (pp 7464–7475); description vs abstract | — |
| 20 | jocher2023ultralytics | Software: CITATION.cff in github.com/ultralytics/ultralytics (authors Jocher, Qiu, Chaurasia; version 8.0.0; released 2023-01-10; AGPL-3.0) | Version cited is the CFF's 8.0.0; replace with the ultralytics version actually installed on the Jetson (`pip show ultralytics`) |
| 21 | bewley2016sort | Crossref 10.1109/icip.2016.7533003 (pp 3464–3468); description vs abstract | — |
| 22 | wojke2017deepsort | Crossref 10.1109/icip.2017.8296962 (pp 3645–3649); description vs abstract | — |
| 23 | zhang2022bytetrack | Crossref 10.1007/978-3-031-20047-2_1 (pp 1–21, 9 authors); description vs alphaXiv report 2110.06864 | LNCS volume number not seen; omitted |
| 24 | wang2024qwen2vl | arXiv API 2409.12191 (19 authors); description vs alphaXiv report | — |
| 25 | bai2025qwen25vl | arXiv API 2502.13923 (27 authors; PDF byline "Qwen Team"); description vs alphaXiv text | — |
| 26 | marafioti2025smolvlm | arXiv API 2504.05299 (17 authors); "<1 GB GPU memory" vs alphaXiv report | — |
| 27 | hf2025smolvlm2 | Model card huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct (HTTP 200; HF API createdAt 2025-02-08, Apache-2.0); "extends to video" vs HF blog "SmolVLM2: Bringing Video Understanding to Every Device" (2025-02-20) | Cited as model card with corporate author; no paper exists |
| 28 | chu2023mobilevlm | arXiv API + PDF first page 2312.16886 (11 authors; garbled record fixed); Snapdragon 888 / Jetson Orin claim vs abstract | — |
| 29 | chen2024fastv | Crossref 10.1007/978-3-031-73004-7_2 (pp 19–35; Crossref print year 2025, ECCV 2024); description vs alphaXiv report 2403.06764 | LNCS volume number not seen |
| 30 | bolya2023tome | arXiv API 2210.09461 (6 authors; comment "Accepted ICLR 2023 Oral") | — |
| 31 | shang2025prumerge | Crossref 10.1109/iccv51701.2025.02122 (pp 22857–22867); description vs abstract + alphaXiv report (IQR outliers, key clustering) | — |
| 32 | yang2025visionzip | Crossref 10.1109/cvpr52734.2025.01843 (pp 19792–19802); "8× prefilling" vs abstract | — |
| 33 | tang2025aks | Crossref 10.1109/cvpr52734.2025.02711 (pp 29118–29128); description vs abstract | — |
| 34 | chen2024videollmonline | Crossref 10.1109/cvpr52733.2024.01742 (pp 18407–18418); description vs abstract | — |
| 35 | xu2025streamingvlm | arXiv API 2510.09608 (6 authors, name forms fixed); cache policy and "8 FPS on H100" vs alphaXiv report | ICLR 2026 acceptance (in source list) not seen by me; cited as arXiv 2025 |
| 36 | guo2026eventvstream | arXiv API + PDF first page 2601.15655 (11 authors; 5th author is "Ahmed Ahmed" → Ahmed A, fixing "Ahmed AH" in the source list); description (boundary cues, keep-alive, LLaMA-3-8B, RTX 6000 Ada, OVOBench/Ego4D) vs alphaXiv text/report | — |
| 37 | baid2026blue | arXiv API 2607.19515 (5 authors); description (VIRAT/CHAD, ~53% estimated call reduction) vs alphaXiv text | — |
| 38 | oh2011virat | Crossref 10.1109/cvpr.2011.5995586 (pp 3153–3160, 24 authors) | — |
| 39 | liao2026seeing | arXiv API 2610.20136 (4 authors); description (Pi 5 + Hailo-10H, Orin Nano Super, llama-server GGUF, INA228 vs tegrastats) vs alphaXiv text | — |
| 40 | llamacpp | Software: GitHub API ggml-org/llama.cpp (MIT) | No version/build given; add the llama.cpp build number/commit used on the Jetson |
| 41 | duan2026edgevlm | arXiv text 2611.00036 (4 authors from first page; arXiv comment: ICDM 2026 Teen Research Track); 92–97% figure vs abstract | — |
| 42 | corona2021meva | Crossref 10.1109/wacv48630.2021.00110 (WACV 2021, pp 1059–1067; 4 authors), found by Crossref title search; arXiv 2012.00914 | DOI was missing in the source list; now verified |

Not cited from refs_v2.md: Ekya, Nan et al. 2023, Clopper–Pearson, Holm, Efron (statistics belong in Methods).
