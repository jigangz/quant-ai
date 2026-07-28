# EKS Thin Slice

Minimal deployment that proves the Kafka/K8s pipeline on **managed AWS EKS**:
API + Kafka (KRaft, single broker) + 1 events consumer, one produce→consume
round-trip, evidence captured, then the cluster is deleted.

- No Postgres / Redis / Supabase — `DATABASE_URL` falls back to sqlite
  in-memory, queue/cache run in `memory` mode. Kafka uses `emptyDir`
  (throwaway by design; skips the EBS CSI addon).
- `REPLACE_ME_ECR` in `20-api.yaml` / `30-consumer.yaml` is substituted with
  the real ECR registry at apply time.
- Full runbook (budget guard, ECR push, eksctl, evidence, teardown, cost):
  vault → `01-projects/quant-ai/eks-thin-slice-2026-07.md`

```powershell
# render + apply (after ECR images are pushed)
$ecr = "<acct>.dkr.ecr.us-west-2.amazonaws.com"
Get-ChildItem *.yaml | Get-Content -Raw |
  ForEach-Object { $_ -replace "REPLACE_ME_ECR", $ecr } | kubectl apply -f -
```
