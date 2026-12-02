# Varia Vision — Initial Product Audit
Date: 2026-12-03
Repository: https://github.com/mahkzmi/VariaVision
Branch reviewed: main
Latest commit reviewed: 468038abd8b3318cf3ec83553680d5ffcb537a8a (2026-11-13)

## Executive status

Varia Vision is currently a deployable-looking single-image weed-detection API backed by an ONNX Runtime model downloaded from Hugging Face. The repository code is not yet evidence of a field-ready precision-agriculture product. No independent model evaluation, field trial, customer validation, georeferenced output, prescription map, or verified economic outcome was available in the material reviewed.

Current product maturity assessment: **prototype / technical demo**. This is a preliminary assessment, not a certification.

## Evidence inspected

- Repository metadata and default branch.
- Recent commit history through 2026-11-13.
- `main.py` at the default branch.
- `requirements.txt`.
- `.github/workflows/ci.yml`.
- `.gitignore`.
- Historical commit diff for image-upload and memory hardening.
- Current Render service metadata for `VariaVision-1`.

## What exists

- FastAPI application with `/`, `/health`, and `POST /detect`.
- Model loading from local path or Hugging Face repository `mahkmi/Varia-Vision-Model` (configured default in code: `mahkzmi/Varia-Vision-Model`).
- ONNX Runtime CPU inference.
- Image upload byte limit (default 25 MiB), pixel limit (30 million), and maximum working image side (2048 px).
- Letterbox-style resize/padding to model input dimensions.
- Confidence filtering and class-wise NMS for non-end-to-end YOLO output.
- Basic in-memory per-client daily request counter.
- Basic CI workflow and historical unit-test commits.
- Render web service exists and was reported as not suspended at inspection time.

## Confirmed engineering risks

### P0 — CI dependency mismatch
The CI workflow installs FastAPI, multipart, Hugging Face Hub, Pillow and httpx, but does not install the full runtime dependencies in `requirements.txt` (notably NumPy and ONNX Runtime). The workflow then imports `main.py` through unittest discovery. This is likely to fail on a clean runner unless those dependencies happen to be preinstalled. Re-run CI on a clean runner and align CI installation with the runtime dependency manifest.

### P0 — No production-grade usage enforcement
The daily request limit is stored in a process-local Python dictionary keyed by client IP. It resets on restart, is not shared across instances, and is not suitable as a paid-plan quota or abuse-control mechanism. Behind a reverse proxy, client IP handling must also be verified; blindly trusting forwarded headers would create a spoofing risk.

### P0 — No authentication or tenant boundary
The detection endpoint is unauthenticated. The only control is the process-local IP counter. There is no API-key lifecycle, customer identity, tenant isolation, billing integration, or auditable usage ledger.

### P1 — CORS is permissive
CORS currently allows every origin, method and header. This is not a direct authorization boundary, but should be narrowed to the actual product clients before a production release.

### P1 — Error and resource cleanup path
Image parsing and model inference are mostly guarded, but the image object and uploaded byte buffer are only explicitly closed/deleted in the inference try/finally. A rate-limit exception occurs before that block. Move cleanup into an outer finally or use context-managed ownership so every exit path releases resources.

### P1 — Model contract is assumed, not validated
The loader validates rank and floating-point input type, but does not fully validate input channel count, batch dimension, output tensor contract, coordinate convention, preprocessing contract, or model version. The postprocessor assumes either a six-column end-to-end output or a YOLO-style tensor with four box values followed by class scores. This must be tested against the actual deployed ONNX artifact, not inferred from code comments.

### P1 — Single-class fallback can conceal metadata problems
If ONNX metadata does not contain class names, the API silently falls back to one class named `weed`. This can mask a mismatch between the deployed model and the API's assumptions. Model metadata and expected class count should be explicit and versioned; fail closed on mismatch.

### P1 — Reproducibility and model provenance are missing from the API contract
The response does not identify model version, dataset/version, preprocessing version, or calibration. The API also does not return uncertainty or a calibrated decision category. A confidence score from an object detector must not be presented as a probability of correctness without calibration.

### P1 — No geospatial workflow
The API accepts one image and returns pixel-coordinate bounding boxes. It does not accept or preserve geospatial metadata, camera/UAV pose, orthomosaic transform, field boundary, coordinate reference system, or produce GeoJSON/GeoTIFF/shapefile outputs. Therefore it cannot yet support operational prescription maps or traceable field-level analysis.

### P2 — Operational limits are not benchmarked
There is no verified latency, throughput, memory, concurrency, cold-start, or field-device benchmark in the inspected repository material. The inference lock serializes model execution within a process; this may protect memory but limits parallel throughput.

## Critical evidence gaps

The following were not independently verified in this audit:
- The ONNX model binary, graph metadata, quantization method, file hash, size, and exact class labels.
- Original training dataset, source licenses, label quality, geographic coverage, class balance, and train/validation/test split.
- Reported mAP@50 = 0.788 and its evaluation protocol.
- Precision, recall, AP per class, mAP@50:95, confusion matrix, PR curves, calibration, and confidence intervals.
- Independent test set and cross-field/cross-season generalization.
- Live API response and real image inference: the public service URL could not be inspected with the available web reader.
- Current GitHub Actions run status.
- Full contents of the tests directory and whether historical tests have since been replaced.

## Product differentiation: preliminary conclusion

Weed detection from imagery is already a mature and commercially active category. Existing approaches include UAV-based offline weed mapping, prescription maps, sensor-guided spot spraying, edge AI, RGB/depth fusion, and commercial selective-spraying systems. A generic YOLO weed detector or a basic weed heatmap is not a defensible uniqueness claim and is not, by itself, a credible patent proposition.

A more promising hypothesis to investigate is a **low-cost, sensor-agnostic, uncertainty-aware weed intelligence workflow for fragmented or resource-constrained farms**, combining:
1. image ingestion from ordinary UAV/phone imagery;
2. image-quality and model-confidence diagnostics;
3. field/orthomosaic georeferencing;
4. weed density and spatial-cluster estimation;
5. configurable operational zones and prescription-map export;
6. human review for uncertain detections;
7. before/after comparison and auditable outcome reporting.

This is a product hypothesis, not a novelty finding. Each component and the combination require prior-art review, customer discovery, and technical validation before any patent or invention claim.

## Prioritized next work

1. Obtain the actual model artifact and its metadata; record SHA-256, input/output tensor shapes, labels, and model provenance.
2. Recover the training/evaluation materials and reproduce the reported mAP@50 from a frozen, independent test set.
3. Build a benchmark protocol with per-class precision/recall, mAP@50:95, PR curves, confusion matrix, calibration, latency, and memory.
4. Add deterministic unit tests for preprocessing, letterbox reversal, output decoding, NMS, malformed images, limits, and model-contract mismatch.
5. Repair CI so a clean runner installs all declared runtime/test dependencies and actually executes the current tests.
6. Replace process-local limits with a persistent, customer-aware quota and add authentication before exposing a paid pilot.
7. Design a geospatial proof of concept only after confirming input imagery and field metadata available from a pilot partner.
8. Conduct customer interviews before choosing crop, weed species, region, drone type, or prescription-map format.

## Decision

Do not market Varia Vision as an autonomous spraying system, a field-proven weed-mapping platform, or an invention at this stage. Position it internally as a weed-detection prototype under technical revalidation. The next release gate is **reproducible model performance on independent field imagery**, not a new website or branding exercise.
