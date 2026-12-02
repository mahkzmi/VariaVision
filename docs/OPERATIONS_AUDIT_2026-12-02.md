# Varia Vision — Deployment and Pilot-Readiness Audit
**Audit date:** 2026-12-02  
**Scope:** repository `mahkzmi/VariaVision`, Render service configuration and the current API implementation.

## Current deployment topology
Two Render services are connected to the same repository:
- `VariaVision-1` — active, free plan, Oregon region, branch `main`, start command `uvicorn main:app --host 0.0.0.0 --port 8000`, URL `https://variavision-1.onrender.com`.
- `VariaVision` — suspended, Virginia region, branch `main`, URL `https://variavision.onrender.com`.

The active service is the candidate canonical API. The older service is suspended and should not be deleted until domain references, API consumers and environment variables are checked.

## Current implementation observed in main.py
- FastAPI application version 0.2.0.
- ONNX Runtime CPU inference.
- Model downloaded from Hugging Face when no local model path is configured.
- Default model filename: `best_int8.onnx`.
- Default repository: `mahkzmi/Varia-Vision-Model`.
- One default class label (`weed`) if model metadata does not contain class names.
- Routes: `GET /`, `GET /health`, `POST /detect`.
- Upload controls: default 25 MB file limit, 30 million pixel limit and 2048-pixel maximum side.
- Detection output includes class, confidence, bounding box, image dimensions and processing time.
- The API currently has wildcard CORS and no application-level customer authentication.
- Rate limiting is stored in process memory, keyed by client IP, with a default of 10 requests/day per running instance. This resets on process restart and is not shared across instances; it is not a production-grade quota or abuse-prevention control.

## Immediate risks / blockers
1. No persistent or distributed rate limiting.
2. No customer authentication, API key issuance, tenant-level quotas or usage metering.
3. No configured Render health-check path despite the API exposing `/health`.
4. Wildcard CORS should be narrowed to the actual approved frontend origins if browser clients are used.
5. The public endpoint's operational availability, cold-start behavior and model download path need live checks.
6. Model artifact hash, model card, training data provenance, label policy and evaluation report must be versioned alongside the API.
7. No evidence in this audit establishes field validation, customer acceptance or production reliability.

## Required pilot-readiness tests
- [ ] Verify active API root and `/health`.
- [ ] Verify the model actually loads on a cold start.
- [ ] Test a valid image, empty file, invalid image, oversized image and decompression-bomb image.
- [ ] Test no-detection and multiple-detection cases.
- [ ] Confirm bounding-box coordinate convention and scaling against known examples.
- [ ] Confirm confidence threshold and IoU threshold against the evaluation protocol.
- [ ] Benchmark cold start and warm inference on the actual Render plan.
- [ ] Run repeated requests to measure memory growth and concurrency behavior.
- [ ] Verify rate-limit reset behavior and document its current per-instance limitation.
- [ ] Add persistent rate limiting before any paid or public customer pilot.
- [ ] Add API-key authentication and per-customer usage limits before commercial API access.
- [ ] Restrict CORS and upload formats to the actual client needs.
- [ ] Add request IDs, structured error logs and an operational alert path.
- [ ] Document model version, dataset provenance, metrics and failure cases.
- [ ] Test representative customer imagery under an agreed protocol.

## Recommended sequence
**P0 — Reliability:** canonicalize the active service; configure `/health`; verify model load and inference; measure cold starts and failure modes.  
**P1 — Safe pilot:** implement persistent quotas, API keys, upload safeguards, CORS allowlist, request logging and a customer-specific evaluation report.  
**P2 — Evidence:** freeze model artifact and evaluation dataset; report precision, recall, F1, mAP@0.5 and mAP@0.5:0.95; include per-class and domain-specific failure analysis.  
**P3 — Commercial delivery:** define data ownership, permitted use, retention, support boundaries, acceptance criteria and an eligible contracting/payment route.

## Approved external description
Varia Vision is an internal computer-vision prototype exploring weed detection in RGB aerial imagery. It exposes an experimental ONNX inference API. Field validation, customer authentication, persistent usage controls and production-readiness checks remain outstanding. It should not be sold as a validated production API at this stage.
