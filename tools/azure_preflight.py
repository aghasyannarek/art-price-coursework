"""Read-only subscription/AML quota check before workspace or compute creation."""
import argparse
import json
import math
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


def azure_json(arguments):
    result = subprocess.run(["az", *arguments, "--output", "json", "--only-show-errors"], check=True,
                            capture_output=True, text=True)
    return json.loads(result.stdout)


def quota_category(item):
    """Classify subscription quotas without relying on one exact type label."""
    item_type = str(item.get("type", "")).lower()
    item_id = str(item.get("id", "")).lower()
    if any(marker in item_id or marker in item_type for marker in ("/resourcegroups/", "/workspaces/", "/workspace/", "/computes/")):
        return None
    names = item.get("name", {})
    if not isinstance(names, dict):
        names = {"value": str(names)}
    compact_names = [re.sub(r"[^a-z0-9]", "", str(names.get(field, "")).lower())
                     for field in ("value", "localizedValue")]
    words = " ".join(compact_names)
    if "lowpriority" in words or "spot" in words or "lowpriority" in item_type:
        return None
    if item_type == "microsoft.machinelearningservices/dedicatedcores/usages":
        return "regional_dedicated"
    if ("dedicated" in words and ("regional" in words or "total" in words)
            and ("vcpu" in words or "cores" in words) and "family" not in words and "gpu" not in words):
        return "regional_dedicated"
    # Match the whole CPU family name: NDSv2 is a different GPU family.
    dsv2 = any(re.fullmatch(r"(?:standard)?dsv2(?:family)?(?:cluster)?(?:dedicated)?(?:vcpus|cores)?", name)
               for name in compact_names)
    family_type = item_type.endswith(("/vmfamily/usages", "/vmfamily/dedicatedcores/usages"))
    if dsv2 and ("dedicated" in words or family_type):
        return "dsv2_dedicated"
    return None


def safe_quota(item):
    """Keep useful schema evidence and omit Azure resource/account identifiers."""
    names = item.get("name", {})
    if not isinstance(names, dict):
        names = {"value": str(names)}
    return {"key": names.get("value"), "name": names.get("localizedValue") or names.get("value"),
            "type": item.get("type"), "used": item.get("currentValue"), "limit": item.get("limit"),
            "unit": item.get("unit"), "category": quota_category(item)}


def fetch_usages(url):
    items = []
    visited = set()
    first = urlparse(url)
    while url:
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.netloc != first.netloc or parsed.path != first.path or url in visited:
            raise SystemExit("Unexpected quota pagination URL; stopping without following it.")
        visited.add(url)
        response = azure_json(["rest", "--method", "get", "--url", url])
        if isinstance(response, list):
            page, url = response, None
        elif isinstance(response, dict) and isinstance(response.get("value"), list):
            page, url = response["value"], response.get("nextLink")
        else:
            keys = sorted(response) if isinstance(response, dict) else type(response).__name__
            raise SystemExit(f"Unrecognized Azure quota response shape (fields: {keys}); no capacity conclusion can be drawn.")
        if not all(isinstance(item, dict) for item in page):
            raise SystemExit("Azure returned non-object quota entries; no capacity conclusion can be drawn.")
        items.extend(page)
    return items


def preflight(region, diagnose=False, output=None):
    account = azure_json(["account", "show"])
    subscription = account["id"]
    print(f'Subscription: {account["name"]}; state: {account["state"]}; region: {region}', flush=True)
    if account["state"].lower() != "enabled":
        raise SystemExit("The selected subscription is not enabled. Check its state in Azure before continuing.")
    provider = azure_json(["provider", "show", "--namespace", "Microsoft.MachineLearningServices"])
    registration = provider.get("registrationState", "Unknown")
    print(f"Machine Learning provider: {registration}", flush=True)
    if registration.lower() != "registered":
        raise SystemExit(
            "Machine Learning provider registration is incomplete. Run:\n"
            "az provider register --namespace Microsoft.MachineLearningServices --wait\n"
            "Then rerun this read-only preflight."
        )
    url = (f"https://management.azure.com/subscriptions/{subscription}/providers/"
           f"Microsoft.MachineLearningServices/locations/{region}/usages?api-version=2025-12-01")
    items = fetch_usages(url)
    entries = [safe_quota(item) for item in items]
    grouped = {"regional_dedicated": [], "dsv2_dedicated": []}
    relevant = []
    for entry in entries:
        used, limit = entry["used"], entry["limit"]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 for v in (used, limit))
        if entry["category"] and numeric:
            group = grouped[entry["category"]]
            if not any((q["used"], q["limit"]) == (used, limit) for q in group):
                group.append({"category": entry["category"], "name": entry["name"], "used": used, "limit": limit, "available": limit - used})
    unresolved = [category for category, group in grouped.items() if len(group) != 1]
    for group in grouped.values():
        relevant.extend(group)
    status = "unresolved" if unresolved else "insufficient" if any(q["available"] < 4 for q in relevant) else "sufficient"
    summary = {"region": region, "checked_utc": datetime.now(timezone.utc).isoformat(),
               "required_vcpus_for_two_DS2_v2_nodes": 4, "returned_entry_count": len(entries),
               "status": status, "unresolved_categories": unresolved, "quota": relevant}
    print(json.dumps(summary, indent=2))
    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({**summary, "returned_quota_entries": entries}, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Saved quota names/limits/usage without resource identifiers: {target}")
    if diagnose or unresolved:
        shown = entries if diagnose else entries[:12]
        print(f"Returned quota entries ({len(shown)} of {len(entries)}):")
        for entry in shown:
            print(json.dumps(entry, ensure_ascii=False))
    print("Read-only check: no Azure resources created. Confirm credit balance/expiry and regional VM availability separately.")
    if not entries:
        raise SystemExit("Azure returned no quota entries. Capacity is unknown, not confirmed zero. After first-time registration, retry later; if this persists, contact Azure ML support about quota-service onboarding.")
    if unresolved:
        raise SystemExit("Regional and DSv2-family quotas could not both be identified uniquely. Capacity is unknown. Inspect the saved report or rerun with --diagnose to see all returned entries.")
    if status == "insufficient":
        raise SystemExit("Insufficient quota for two DS2_v2 nodes. Choose another region or request an increase.")


def failure_message(error):
    detail = error.stderr or str(error)
    lower = detail.lower()
    if "subscriptionnotfounderror" in lower or "is not found in quota service" in lower:
        return (
            "Azure's ML quota service has no record for this subscription yet.\n"
            "This does not establish that your CPU quota is zero.\n"
            "Check service registration with:\n"
            "az provider register --namespace Microsoft.MachineLearningServices --wait\n"
            "az provider register --namespace Microsoft.Quota --wait\n"
            "Then retry after registration has completed. If the same error persists,\n"
            "contact Azure support about Machine Learning quota-service onboarding;\n"
            "request 4 dedicated regional vCPUs and 4 DSv2-family vCPUs in the selected region.\n"
            "No compute resources have been created by this preflight."
        )
    if any(marker in lower for marker in ("name resolution", "failed to resolve", "nameresolutionerror")):
        return "Cannot reach Azure because DNS/network access failed. Run this check in a terminal with Azure connectivity."
    # Avoid echoing subscription/user identifiers from a long nested Azure error.
    cleaned = re.sub(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", "<id>", detail, flags=re.I)
    return cleaned.strip()[:1200] + "\nAzure preflight failed. Check the Azure error above before continuing."


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="northeurope")
    p.add_argument("--diagnose", action="store_true", help="Print all returned quota names, types, limits and usage; omit resource IDs")
    p.add_argument("--output", default="reports/azure-quota-check.json")
    a = p.parse_args()
    try:
        preflight(a.region, diagnose=a.diagnose, output=a.output)
    except subprocess.CalledProcessError as error:
        raise SystemExit(failure_message(error)) from None
