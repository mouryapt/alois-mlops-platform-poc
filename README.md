# alois-mlops-platform-poc

MLOps platform POC demonstrating production ML model operations: deployment pipeline with CI/CD evaluation gates, Grafana-style monitoring with data drift detection, automated incident management, and model governance framework.

## What This Demonstrates

- **ML Model Deployment Pipeline**: Containerised model serving with Docker/Kubernetes, automated promotion through dev/staging/prod
- **Production Monitoring**: Grafana dashboard configurations for model endpoint health, prediction drift, and evaluation metrics
- **Data Drift Detection**: Automated statistical tests (KS test, PSI) for feature distribution shift with threshold-based alerting
- **Model Governance**: Version-controlled artefact management, deployment audit logs, and change control workflows
- **Incident Automation**: ServiceNow-style alert routing, automated rollback triggers, and MTTR tracking

## Architecture

```
┌─────────────────── CI/CD Pipeline ────────────────────┐
│  Model Train → Evaluate → Package → Gate → Deploy       │
└───────────────────────┬────────────────────────────────┘
                        │
┌───────────────────────▼────────────────────────────────┐
│           Kubernetes Model Serving Layer                │
│  ┌─────────────────┐    ┌──────────────────────────┐   │
│  │  ML Inference   │    │  Sidecar: Metrics        │   │
│  │  Container      │───▶│  Exporter (Prometheus)   │   │
│  └─────────────────┘    └──────────────────────────┘   │
└───────────────────────┬────────────────────────────────┘
                        │
┌───────────────────────▼────────────────────────────────┐
│              Observability Stack                        │
│  Prometheus → Grafana Dashboards → AlertManager        │
│  Data Drift Detector → Incident Router → ServiceNow    │
└────────────────────────────────────────────────────────┘
```

## Files

- `model_deployer.py` — Deployment pipeline: Docker build, registry push, Kubernetes rollout
- `drift_detector.py` — Data drift detection: KS test, PSI score, threshold alerting
- `model_monitor.py` — Production monitoring: metrics collection, evaluation scoring, Grafana config
- `incident_manager.py` — Incident automation: alert routing, rollback triggers, MTTR tracking
- `tests/` — Tests for all components

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
python model_deployer.py --config deploy_config.yaml
```

## Key Technical Patterns

### Deployment Pipeline Gate
```python
evaluator = ModelEvaluator()
result = evaluator.evaluate(model, test_dataset)
if result.accuracy < THRESHOLD or result.drift_score > MAX_DRIFT:
    pipeline.fail(f"Gate failed: accuracy={result.accuracy}, drift={result.drift_score}")
else:
    pipeline.deploy(model)
```

### Data Drift Detection
```python
detector = DriftDetector(baseline_data=training_features)
drift_report = detector.check(production_features)
if drift_report.psi_score > 0.2:
    alert_manager.trigger("HIGH_DRIFT", drift_report)
```

### Automated Rollback
```python
monitor = ModelMonitor(endpoint="ml-service:8080")
if monitor.accuracy_below_threshold(threshold=0.85):
    k8s.rollback_deployment("ml-model-v2", to="ml-model-v1")
    incident.create(severity="P1", description="Accuracy degradation")
```

## Test Coverage

```bash
pytest tests/ -v
# 38+ tests covering deployment gates, drift detection, monitoring, incident routing
```
