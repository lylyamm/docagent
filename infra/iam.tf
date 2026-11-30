# Who may do what. Every binding is additive (*_iam_member): Terraform never removes a
# right it does not know about.

# The API: call Vertex AI, read the index bucket and its three secrets
resource "google_project_iam_member" "run_vertex" {
  project = local.project
  role    = "roles/aiplatform.user"
  member  = google_service_account.run.member
}

resource "google_storage_bucket_iam_member" "run_index" {
  bucket = google_storage_bucket.index.name
  role   = "roles/storage.objectViewer"
  member = google_service_account.run.member
}

resource "google_secret_manager_secret_iam_member" "run_secret" {
  for_each = local.secrets

  secret_id = google_secret_manager_secret.secret[each.value].id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_service_account.run.member
}

# The deployer: build, deploy new revisions, call /health. Nothing else (no access to
# the data, the secrets or to who may call the services).
resource "google_project_iam_member" "deployer" {
  for_each = toset([
    "roles/cloudbuild.builds.editor",
    "roles/serviceusage.serviceUsageConsumer",
    "roles/storage.bucketViewer",
    "roles/run.developer",
  ])

  project = local.project
  role    = each.value
  member  = google_service_account.deployer.member
}

# Cloud Build's staging bucket (created by Cloud Build itself): upload the code to build
resource "google_storage_bucket_iam_member" "deployer_build_source" {
  for_each = toset(["roles/storage.objectAdmin", "roles/storage.legacyBucketReader"])

  bucket = "${local.project}_cloudbuild"
  role   = each.value
  member = google_service_account.deployer.member
}

resource "google_artifact_registry_repository_iam_member" "deployer_reader" {
  location   = google_artifact_registry_repository.docagent.location
  repository = google_artifact_registry_repository.docagent.name
  role       = "roles/artifactregistry.reader"
  member     = google_service_account.deployer.member
}

# Run the build and the services as their own accounts
resource "google_service_account_iam_member" "deployer_acts_as" {
  for_each = {
    cloud_build = "projects/${local.project}/serviceAccounts/${local.cloud_build_sa}"
    run         = google_service_account.run.name
    front       = google_service_account.front.name
  }

  service_account_id = each.value
  role               = "roles/iam.serviceAccountUser"
  member             = google_service_account.deployer.member
}
