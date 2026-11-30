locals {
  project        = "docagent-lilia"
  project_number = "51066993529"
  region         = "europe-west9"
  github_repo    = "lylyamm/docagent"

  # Service accounts that Google creates by itself: referenced, not managed here
  cloud_build_sa = "${local.project_number}-compute@developer.gserviceaccount.com"
  iap_agent      = "service-${local.project_number}@gcp-sa-iap.iam.gserviceaccount.com"

  apis = toset([
    "aiplatform.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "iap.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "storage.googleapis.com",
    "sts.googleapis.com",
  ])

  secrets = toset(["mistral-api-key", "langfuse-public-key", "langfuse-secret-key"])
}
