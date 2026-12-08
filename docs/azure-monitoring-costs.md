# Azure inference monitoring and job compute estimates

## Azure Monitor

Use the **Log Analytics Workspace ID** linked to your Application Insights
component, not the Application ID of that component. Pass the component's full
Azure Resource Manager ID and deployment/model identifiers to avoid combining
rows from unrelated deployments or resources in the same workspace.

```bash
agentic-mlops monitor --source azure-monitor \
  --endpoint-name detector-staging --deployment-name blue --model-version 7 \
  --app-insights-workspace-id "$LOG_ANALYTICS_WORKSPACE_ID" \
  --app-insights-resource-id "$APP_INSIGHTS_RESOURCE_ID" --monitoring-window 24h
```

The caller's Azure identity needs read access to query workspace logs. The
scorer must emit `inference_record` traces containing the exact endpoint,
deployment and model version. Historic unscoped records are not included.
Authentication, query, partial result, and schema failures are shown as failed
reports with a nonzero CLI exit; no traffic is not evidence of model health.
Results describe **captured traces only**. Missing instrumentation, export
delays and sampling can make telemetry incomplete even when the query succeeds.

References: [AppTraces schema](https://learn.microsoft.com/en-us/azure/azure-monitor/reference/tables/apptraces)
and [Azure Monitor Query SDK](https://learn.microsoft.com/en-us/python/api/overview/azure/monitor-query-readme).

## Job compute estimates (not Azure billing)

Create a YAML file using a rate applicable to your cluster/SKU, region and
currency. The value below is illustrative, not an Azure rate quote.

```yaml
currency: USD
rates:
  training-cluster: 2.50
```

```bash
agentic-mlops cost-report WORKFLOW_ID --pricing-config pricing.yaml --format json
```

The command uses persisted remote job timestamps, named compute and known
instance counts; local CPU and fake steps carry no Azure compute charge.
A missing rate or job field produces `null`, not zero. A run with any unknown
steps has no full total; a known subtotal is shown separately. The dashboard
never mixes currencies. These are step runtime estimates, not Azure Cost
Management records, and do not include idle/autoscaled capacity, serving,
storage, networking, logging, retries not tracked by this workflow, or taxes.
