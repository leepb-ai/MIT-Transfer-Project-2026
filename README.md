# MIT Transfer Project 2026

This repository documents my academic journey and the development of
**HealthComm**, a learning project exploring vector representations and
workflow ideas for healthcare communication in low-connectivity environments.

> **Prototype status:** the code and design notes are experiments, not a
> validated clinical system. They must not be used to prioritize or treat
> patients. No live hospital integration, clinical validation, or production
> deployment is provided here.

## HealthComm overview

The project investigates how structured case features might be represented as
vectors and passed through a workflow prototype. The current vector-manager
code models five raw case features; specialty is one-hot encoded, producing an
8-element vector. `patient_case_vector_manager.py` contains a separate
specialty-embedding experiment. The design is evolving, and older notes may
describe earlier dimensionalities.

## Current prototype flow

```mermaid
flowchart LR
    Inputs["Structured case features"]
    Vector["Vector manager"]
    Bridge["Logic bridge"]
    Router["Action router"]
    Review["Human review or prototype route"]
    Inputs --> Vector --> Bridge --> Router --> Review
```

The vector manager and workflow components are separate experiments. The
diagram is conceptual and does not imply a deployed or clinically approved
system.

## Repository guide

| Path | Purpose |
| --- | --- |
| `patient_case_vector_manager.py` | Database-backed vector manager and demonstration code. |
| `patient_case_vector_manager_v2.py` | Feature scaling and one-hot specialty encoding experiment. |
| `db/` | Draft SQL schemas for clinical-case data. |
| `project_structure/` | Prototype configuration, data-transfer objects, bridge, and routing modules. |
| `docs/design_doc.md` | Design notes describing an earlier model iteration. |

## Run the vector demonstration

The vector manager imports NumPy and Psycopg2:

```bash
python -m pip install numpy psycopg2-binary
python patient_case_vector_manager.py
```

The script includes database connection settings for a local development
database. Replace those values with environment-based configuration before
using any database-backed methods; never commit real credentials.

## Learning goals

- Apply vector geometry and feature scaling to a concrete problem.
- Compare raw features with one-hot categorical encoding.
- Separate data normalization from workflow decisions.
- Record design changes and assumptions as the project develops.

## Next steps

The immediate engineering work is to reconcile the different model versions,
add reproducible tests, document safe synthetic examples, and keep the design
clearly separated from validated clinical guidance. Any future clinical
application would require extensive qualified review and regulatory assessment.


