# GuardEye Diagrams

## System Architecture

```mermaid
flowchart LR
    A["Recorded video input"] --> B["Frame extraction"]
    B --> C["YOLOv8 object detection"]
    B --> D["Pose / motion analysis"]
    B --> E["Face detection and privacy blur"]
    B --> F["Person tracking and proximity analysis"]
    A --> G["Audio loud-event analysis"]
    C --> H["Risk scoring"]
    D --> H
    E --> H
    F --> H
    G --> H
    H --> I["Risk level: SAFE / LOW / MEDIUM / HIGH"]
    I --> J["Alert generation"]
    J --> K["Streamlit dashboard"]
    H --> L["Textual explanation and risk contribution panel"]
    L --> K
    E --> K
```

## Video Processing Flowchart

```mermaid
flowchart TD
    A["Start"] --> B["Select or upload video"]
    B --> C["Read next frame"]
    C --> D{"Frame available?"}
    D -- "No" --> M["Show summary and export CSV"]
    D -- "Yes" --> E["Run object detection"]
    E --> F["Estimate pose / motion features"]
    F --> G["Detect and blur faces"]
    G --> H["Track people and compute proximity"]
    H --> I["Calculate weighted risk score"]
    I --> J{"Risk >= threshold?"}
    J -- "Yes" --> K["Generate alert and explanation"]
    J -- "No" --> L["Continue without alert"]
    K --> C
    L --> C
```

## Risk Scoring Pipeline

```mermaid
flowchart LR
    A["Object score"] --> F["Weighted late fusion"]
    B["Pose score"] --> F
    C["Action score"] --> F
    D["Face / affective cue score"] --> F
    E["Proximity score"] --> F
    F --> G["Smoothed risk score"]
    G --> H["Threshold profile"]
    H --> I["SAFE / LOW / MEDIUM / HIGH"]
```

Risk formula:

```text
Risk = 0.35*S_object + 0.20*S_pose + 0.25*S_action + 0.10*S_face + 0.10*S_proximity
```

Threshold profiles:

| Mode | LOW | MEDIUM | HIGH | Use case |
|---|---:|---:|---:|---|
| high_recall | 0.07 | 0.09 | 0.16 | Early warning, detects more risky segments |
| balanced | 0.09 | 0.105 | 0.18 | General demo and evaluation |
| low_false_alarm | 0.10 | 0.13 | 0.18 | Conservative alerting |

## Evaluation Pipeline

```mermaid
flowchart TD
    A["Labeled video dataset"] --> B["GuardEye batch evaluation"]
    B --> C["Per-video risk scores"]
    B --> D["Alert counts"]
    B --> E["Face blur counts"]
    B --> F["Audio scores"]
    C --> G["Threshold sweep"]
    G --> H["Accuracy, Precision, Recall, F1, FAR"]
    H --> I["Tables and graphs for report"]
```
