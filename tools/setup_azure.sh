#!/usr/bin/env bash
# Create coursework workspace/assets and a cluster configured to scale to zero.
# Requires an authenticated Azure CLI. This provisions billable Azure services.
set -euo pipefail
cd "$(dirname "$0")/.."

region=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --region)
      if [[ $# -lt 2 ]]; then
        printf '%s\n' '--region requires an Azure region code.' >&2
        exit 2
      fi
      region="$2"
      shift 2
      ;;
    --help|-h)
      printf '%s\n' 'Usage: bash tools/setup_azure.sh [--region northeurope]'
      printf '%s\n' 'Default region is read from azure/workspace.yaml. Existing resource groups are reused.'
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      exit 2
      ;;
  esac
done

if [[ ! -x .venv/bin/python ]]; then
  printf '%s\n' 'Run bash tools/setup_local.sh first.' >&2
  exit 1
fi

if [[ -z "$region" ]]; then
  region="$(.venv/bin/python -c 'import pathlib,yaml; print(yaml.safe_load(pathlib.Path("azure/workspace.yaml").read_text())["location"])')"
fi
if [[ ! "$region" =~ ^[a-z0-9]+$ ]]; then
  printf '%s\n' 'Use an Azure region code such as northeurope.' >&2
  exit 2
fi

printf 'Setup region: %s\n' "$region"
printf '%s\n' '[1/7] Checking provider registrations...'
for provider_namespace in Microsoft.MachineLearningServices Microsoft.Quota Microsoft.Storage Microsoft.KeyVault Microsoft.ContainerRegistry Microsoft.Insights Microsoft.OperationalInsights Microsoft.Compute; do
  registration_state="$(az provider show --namespace "$provider_namespace" --query registrationState --output tsv --only-show-errors)"
  if [[ "$registration_state" == 'Registered' ]]; then
    printf '  %s: Registered\n' "$provider_namespace"
  else
    printf '  Registering %s (current state: %s)...\n' "$provider_namespace" "$registration_state"
    az provider register --namespace "$provider_namespace" --wait --only-show-errors
  fi
done

printf '[2/7] Checking AML quota in %s...\n' "$region"
.venv/bin/python tools/azure_preflight.py --region "$region"
printf '%s\n' '[3/7] Checking prepared dataset...'
.venv/bin/python -m tools.check_prepared

printf '%s\n' '[4/7] Preparing resource group and workspace...'
group_exists="$(az group exists --name rg-art-coursework --output tsv --only-show-errors)"
if [[ "$group_exists" == 'true' ]]; then
  printf '%s\n' '  Reusing rg-art-coursework; its metadata location can differ from the workspace location.'
else
  az group create --name rg-art-coursework --location "$region" --output table
fi
workspace_location="$(az ml workspace list --resource-group rg-art-coursework --query "[?name=='ml-art-coursework'].location | [0]" --output tsv --only-show-errors)"
if [[ -n "$workspace_location" && "$workspace_location" != "$region" ]]; then
  printf 'Existing ml-art-coursework workspace is in %s; it cannot be moved by this script.\n' "$workspace_location" >&2
  exit 1
fi
if [[ -n "$workspace_location" ]]; then
  printf '  Reusing ml-art-coursework in %s.\n' "$workspace_location"
else
  az ml workspace create --file azure/workspace.yaml --resource-group rg-art-coursework --location "$region" --output table
fi
printf '%s\n' '[5/7] Configuring CPU cluster (minimum 0, maximum 2 nodes)...'
az ml compute create --file azure/compute.yaml --resource-group rg-art-coursework --workspace-name ml-art-coursework --output table
printf '%s\n' '[6/7] Registering training environment...'
az ml environment create --file azure/environment.yaml --resource-group rg-art-coursework --workspace-name ml-art-coursework --output table
printf '%s\n' '[7/7] Registering data asset and showing cluster...'
az ml data create --file azure/data.yaml --resource-group rg-art-coursework --workspace-name ml-art-coursework --output table
az ml compute show --name art-cpu --resource-group rg-art-coursework --workspace-name ml-art-coursework --output table

printf '%s\n' 'Azure setup complete. Workspace, cluster configuration, environment and data asset are registered.'
printf '%s\n' 'Cluster configuration: minimum 0 nodes, maximum 2 nodes. No training job has been submitted by this script.'
