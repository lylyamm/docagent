# Infrastructure as code

Every Google Cloud resource of DocAgent, described with Terraform. They were first
created by hand (see [deploy/README.md](../deploy/README.md)), then brought under
Terraform with `import` blocks ([imports.tf](imports.tf)), without recreating anything.

| File | What |
| --- | --- |
| [apis.tf](apis.tf) | the Google APIs the project uses |
| [storage.tf](storage.tf) | the bucket of the search index, and the bucket of Terraform's state |
| [registry.tf](registry.tf) | the image repository, keeping the 3 most recent images |
| [secrets.tf](secrets.tf) | the three secrets (not their values) |
| [service_accounts.tf](service_accounts.tf), [iam.tf](iam.tf) | one account per program, and what each may do |
| [wif.tf](wif.tf) | Workload Identity Federation for GitHub Actions |
| [run.tf](run.tf) | the two Cloud Run services and who may call them |
| [iap.tf](iap.tf) | who may open the demo |

**Who owns what.** Terraform owns the resources and the access rights. The deployment
([deploy.yml](../.github/workflows/deploy.yml)) owns what runs in the services: the image
of each commit and the settings of [api.env.yaml](../deploy/api.env.yaml). Terraform
ignores those fields, so a deployment never shows up as a difference.

**Kept out on purpose.** Secret values (added in the console, never in the state); the
OAuth consent screen, the OAuth client and the IAP settings (the provider would write the
client secret into the state); the Google Group itself (Google Groups, not Google Cloud).
All IAM bindings are additive: Terraform never removes a right it does not know about.

## Use

Once: `gcloud auth application-default login`. Then, from this folder:

```powershell
terraform init
terraform plan    # must show no change on a clean state
terraform apply   # only after reading the plan
```

The state is in the versioned bucket `docagent-lilia-tfstate`, never in git.
