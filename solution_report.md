# Part 4: AI Solution Design — Healthcare Medical Image Triage

**Student Role:** AI Business Analyst  
**Domain:** Healthcare  
**Prepared for:** AI Business Analysis Assignment — Part 4

---

## Task 1: Business Domain

**Selected Domain: Healthcare**

Healthcare is one of the most impactful domains for AI adoption. Radiological image interpretation is a high-volume, time-critical, and expertise-constrained process — making it an ideal candidate for AI-assisted triage. The World Health Organization estimates a global shortage of over 4 million health workers, with radiology among the most understaffed specialties in low- and middle-income countries.

---

## Task 2: Business Problem Definition

### Problem Statement

Hospitals and diagnostic centres receive hundreds of chest X-rays and CT scans daily. Radiologists must manually review every image to identify findings such as pneumonia, pleural effusion, nodules, or normal cases. This process is time-consuming, prone to fatigue-related errors, and creates significant backlogs — delaying treatment for critical patients.

### What Problem Is Being Solved?

An AI triage system will automatically classify incoming radiology images as:
- **Critical** (immediate radiologist attention required)
- **Urgent** (review within 2–4 hours)
- **Routine** (standard queue)
- **Normal** (low priority)

This prioritises the radiologist's workload so the most critical cases are never delayed by queue position.

### Stakeholders

| Stakeholder | Role |
|---|---|
| Radiologists | Primary end-users; interpret flagged images |
| Hospital administrators | Oversee throughput, costs, SLA compliance |
| Patients | Benefit from faster, more accurate diagnoses |
| IT/Data teams | Maintain the model pipeline and integrations |
| Regulatory bodies | Approve AI tools used in clinical settings |

### Current Manual Process

1. X-ray or scan is captured and uploaded to the PACS (Picture Archiving and Communication System)
2. Images enter a first-come, first-served queue
3. Radiologist reviews images sequentially
4. Findings are dictated and sent to the referring physician
5. Average turnaround: 24–48 hours for routine, 4–8 hours for urgent

### Limitations of the Current Process

- **No intelligent prioritisation**: Critical cases may wait behind routine ones
- **Radiologist fatigue**: High volume leads to reduced accuracy, especially in late shifts
- **Workforce shortage**: Insufficient radiologists globally, especially in rural/underserved areas
- **Inconsistency**: Inter-radiologist variability in interpretation
- **Scalability**: Volume growth is outpacing workforce growth

---

## Task 3: AI Task Type

### Selected Task Type: Image Classification

The problem maps directly to **multi-class image classification**: given a radiology image, assign it to one of several triage priority classes.

### Why Image Classification?

- The input is raw pixel data (X-ray or CT scan images) — inherently a vision task
- The output is a discrete class label from a fixed set of categories (Critical / Urgent / Routine / Normal)
- There is no temporal sequence dependency (each scan is independent)
- Large annotated medical image datasets (ChestX-ray14, CheXpert, MIMIC-CXR) exist for training
- CNNs and transfer learning models have demonstrated radiologist-level performance in peer-reviewed studies (Stanford CheXNet, Google DeepMind)

This is **not** object detection (we do not need bounding boxes in triage, though it can be added in v2), and **not** regression (the output is categorical, not continuous).

---

## Task 4: Data Requirement Plan

### Type of Data Required

| Data Type | Description |
|---|---|
| Primary | Chest X-ray images (DICOM or JPEG/PNG format) |
| Secondary | CT scan slices (for expansion) |
| Metadata | Patient age, sex, prior imaging history, referring diagnosis |
| Labels | Radiologist-assigned triage priority and pathology flags |

### Structured vs Unstructured

- **Unstructured**: Raw image files (X-ray/CT scans) — primary input
- **Structured**: Patient metadata and labels — supplementary input

### Input Features

- Pixel intensity arrays from normalised grayscale X-ray images (resized to 224×224 or 512×512)
- Optional: Patient age, sex (concatenated to the dense layer, not the image)

### Target Variable / Labels

- Multi-class label: `{0: Normal, 1: Routine, 2: Urgent, 3: Critical}`
- Derived from radiologist reports using NLP keyword extraction or direct annotation

### Data Collection Method

| Source | Method |
|---|---|
| Hospital PACS | Retrospective export of de-identified images + reports |
| Public datasets | NIH ChestX-ray14 (~112,000 images), CheXpert (~224,000 images) |
| Partner hospitals | Data sharing agreements; federated learning if privacy-sensitive |
| Radiologist annotation | Active learning loop: model flags uncertain cases for expert review |

### Data Quality Risks

| Risk | Mitigation |
|---|---|
| Class imbalance (few critical cases) | Oversampling (SMOTE for metadata), weighted loss functions |
| Label noise (inter-radiologist disagreement) | Majority-vote labelling from 3 radiologists |
| Poor image quality (artefacts, rotations) | Preprocessing pipeline: normalisation, histogram equalisation |
| Missing metadata | Imputation or train model without metadata as a fallback |
| Privacy & HIPAA/GDPR compliance | Full de-identification using pydicom anonymisation |

---

## Task 5: Model Recommendation

### Recommended Model: Transfer Learning with EfficientNet-B4 (CNN)

#### Architecture

```
Input Layer: Chest X-ray image (224×224×1, grayscale)
    ↓
EfficientNet-B4 Backbone (pre-trained on ImageNet)
    ↓
Global Average Pooling
    ↓
Dense Layer (256 units, ReLU) + Dropout (0.4)
    ↓ [optional metadata concatenation here]
Dense Layer (128 units, ReLU)
    ↓
Output Layer: Softmax (4 classes)
```

### Why EfficientNet-B4 with Transfer Learning?

| Reason | Detail |
|---|---|
| Pre-trained weights | ImageNet pre-training captures low-level edge and texture features useful for medical images |
| Compound scaling | EfficientNet balances depth, width, and resolution — superior accuracy per parameter vs ResNet/VGG |
| Transfer learning efficiency | Requires far less labelled medical data than training from scratch |
| Proven in medical imaging | EfficientNet variants underpin many top-performing models on CheXpert and Kaggle RSNA benchmarks |
| Inference speed | Fast enough for real-time triage (< 2 seconds per image on GPU) |

### Alternative Considered

- **Vision Transformer (ViT)**: Higher accuracy on large datasets but requires more data and compute. Recommended for v2 with federated learning across hospitals.
- **ResNet-50**: Solid baseline but less efficient than EfficientNet at equivalent parameter count.

### Training Strategy

1. **Phase 1**: Freeze backbone, train only classification head (5 epochs)
2. **Phase 2**: Unfreeze top 30% of backbone layers, fine-tune end-to-end (15–20 epochs)
3. **Augmentation**: Random rotation (±15°), horizontal flip, brightness/contrast jitter, Gaussian noise

---

## Task 6: Evaluation Plan

### Technical Metrics

| Metric | Target | Rationale |
|---|---|---|
| **Recall (Sensitivity) — Critical class** | ≥ 0.95 | Missing a critical case is clinically unacceptable |
| **Macro F1-Score** | ≥ 0.85 | Balanced performance across all 4 classes |
| **AUC-ROC** | ≥ 0.92 | Discriminative ability across thresholds |
| **Precision — Critical class** | ≥ 0.80 | Avoid excessive false alarms exhausting radiologists |
| **Inference latency** | < 2 seconds | Real-time triage requirement |

### Business Metrics (Linked to KPI Sample Data)

Using the provided KPI data as a baseline (avg. resolution time ~29 hours, error rate ~6.8%):

| KPI | Current Baseline | Target with AI |
|---|---|---|
| Average resolution time (critical cases) | ~35 hours | < 4 hours |
| Manual image review hours/month | ~450–567 hours | Reduce by 35–50% |
| Error rate (missed critical findings) | ~6.8% | < 2% |
| Customer (patient) satisfaction score | 6.4–8.6 / 10 | > 8.5 consistently |
| Monthly cases handled | ~2,700 | Scale to 4,000+ without additional staff |

### Possible Failure Cases

- **False negatives on critical cases**: Model misses pneumothorax — patient deteriorates without urgent care
- **Distribution shift**: Model trained on one hospital's scanner performs poorly on different equipment
- **Rare pathologies**: Unusual presentations not in training data are misclassified
- **Adversarial image artefacts**: Pacemakers, foreign objects causing confounding features

### Human Review and Validation Process

1. **Shadow mode deployment**: Model runs in parallel with existing workflow for 60 days; no clinical decisions made on AI output
2. **Calibration review**: Weekly review of model predictions vs radiologist outcomes
3. **Mandatory human override**: All Critical flags reviewed by a senior radiologist before escalation
4. **Audit trail**: Every prediction logged with confidence score, timestamp, and radiologist outcome for retrospective analysis
5. **Quarterly retraining**: Model retrained on new labelled data every quarter

---

## Task 7: Responsible AI Considerations

### 1. Bias in Data

**Risk**: Training data from large urban hospitals may underperform on images from smaller, older equipment used in rural hospitals. Demographic bias may arise if training data skews toward certain age groups, ethnicities, or sex — leading to unequal triage accuracy.

**Mitigation**: Audit performance metrics disaggregated by subgroup. Actively source diverse training data. Use fairness-aware loss functions.

### 2. Incorrect Predictions (Clinical Risk)

**Risk**: A false negative (missing a critical finding) can directly harm a patient. A false positive creates alarm fatigue and inefficiency.

**Mitigation**: Set conservative thresholds for the Critical class (accept higher false positive rate to protect recall). All AI Critical flags require mandatory radiologist confirmation — AI is an assistant, not a decision-maker.

### 3. Privacy and Data Protection

**Risk**: Medical images contain sensitive personal health information protected under HIPAA (US) and equivalent legislation (GDPR in EU, DISHA in India).

**Mitigation**: Full DICOM de-identification before any data leaves hospital systems. Federated learning to keep data on-premises. Encryption at rest and in transit. Strict role-based access controls.

### 4. Over-Reliance on AI

**Risk**: Radiologists may become deskilled, deferring entirely to the model even when their clinical intuition conflicts with the AI's output. This is known as automation bias.

**Mitigation**: Train radiologists on the model's known limitations. Display confidence scores alongside predictions. Design the UI to show the original image prominently — not just the AI label. Foster a "co-pilot" culture, not an "autopilot" culture.

### 5. Impact on Users (Patients)

**Risk**: If a patient's case is deprioritised incorrectly (Routine instead of Critical), the consequences are life-threatening. Conversely, over-alarming creates unnecessary patient anxiety.

**Mitigation**: Conservative triage thresholds. Hard rule: any case with model confidence < 0.7 is escalated to human review regardless of predicted class.

### 6. Need for Human Oversight

**Risk**: Fully automated triage without oversight removes accountability and violates medical AI regulation in most jurisdictions.

**Mitigation**: Maintain a "human-in-the-loop" architecture. Log all AI decisions. Assign clinical responsibility to the reviewing radiologist, not the AI system. Ensure compliance with FDA 510(k), CE marking (EU MDR), or applicable national regulatory standards.

---

## Task 8: Final Solution Summary

### One-Page Summary

---

**Problem**  
Radiological image queues in hospitals are first-come, first-served, causing critical cases to be delayed behind routine scans. Manual review is slow, inconsistent, and unsustainable given workforce shortages.

**Proposed AI Solution**  
An AI-powered triage system using a fine-tuned EfficientNet-B4 CNN model that classifies incoming chest X-ray images into four triage priority levels (Normal / Routine / Urgent / Critical) in under 2 seconds. The system integrates into the existing PACS workflow and reorders the radiologist's worklist automatically — highest-priority cases first.

**Required Data**  
- Chest X-ray images (DICOM format, de-identified)
- Radiologist-labelled triage classes
- Public datasets: NIH ChestX-ray14, CheXpert
- Patient metadata (age, sex) as supplementary features

**Model Recommendation**  
EfficientNet-B4 with transfer learning (ImageNet pre-training → fine-tuned on hospital data). Two-phase training: frozen backbone warm-up followed by full end-to-end fine-tuning.

**Expected Business Impact**

| Outcome | Impact |
|---|---|
| Critical case response time | 35 hours → < 4 hours |
| Monthly radiologist review hours | Reduced by 40% |
| Diagnostic error rate | 6.8% → < 2% |
| Patient satisfaction | Target > 8.5 / 10 |
| Scalability | Handle 50% more volume without added staff |

**Risks and Mitigation Plan**

| Risk | Mitigation |
|---|---|
| False negative (missed critical case) | Conservative threshold; mandatory human review for all Critical flags |
| Data bias | Disaggregated performance audits; diverse training data |
| Privacy breach | DICOM de-identification; federated learning; encryption |
| Automation bias | Confidence scores displayed; radiologist remains accountable |
| Regulatory non-compliance | Shadow deployment; clinical validation; CE/FDA pathway |

---

*Report prepared for Part 4: AI Solution Design submission.*
