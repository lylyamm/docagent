# Everything below existed before Terraform (created with gcloud and the console).
# These blocks bring it under Terraform without recreating anything: `terraform plan`
# must show only imports, then one `terraform apply` writes them into the state.
locals {
  p      = local.project
  run_sa = "docagent-run@${local.project}.iam.gserviceaccount.com"
  fr_sa  = "docagent-front@${local.project}.iam.gserviceaccount.com"
  dep_sa = "docagent-deployer@${local.project}.iam.gserviceaccount.com"
  api_id = "projects/${local.project}/locations/${local.region}/services/docagent-api"
  fr_id  = "projects/${local.project}/locations/${local.region}/services/docagent-front"
}

import {
  for_each = local.apis
  to       = google_project_service.api[each.value]
  id       = "${local.p}/${each.value}"
}

import {
  to = google_storage_bucket.index
  id = "docagent-lilia-index"
}

import {
  to = google_storage_bucket.tfstate
  id = "docagent-lilia-tfstate"
}

import {
  to = google_artifact_registry_repository.docagent
  id = "projects/${local.p}/locations/${local.region}/repositories/docagent"
}

import {
  for_each = local.secrets
  to       = google_secret_manager_secret.secret[each.value]
  id       = "projects/${local.p}/secrets/${each.value}"
}

import {
  to = google_service_account.run
  id = "projects/${local.p}/serviceAccounts/${local.run_sa}"
}

import {
  to = google_service_account.front
  id = "projects/${local.p}/serviceAccounts/${local.fr_sa}"
}

import {
  to = google_service_account.deployer
  id = "projects/${local.p}/serviceAccounts/${local.dep_sa}"
}

import {
  to = google_project_iam_member.run_vertex
  id = "${local.p} roles/aiplatform.user serviceAccount:${local.run_sa}"
}

import {
  to = google_storage_bucket_iam_member.run_index
  id = "b/docagent-lilia-index roles/storage.objectViewer serviceAccount:${local.run_sa}"
}

import {
  for_each = local.secrets
  to       = google_secret_manager_secret_iam_member.run_secret[each.value]
  id       = "projects/${local.p}/secrets/${each.value} roles/secretmanager.secretAccessor serviceAccount:${local.run_sa}"
}

import {
  for_each = toset([
    "roles/cloudbuild.builds.editor",
    "roles/serviceusage.serviceUsageConsumer",
    "roles/storage.bucketViewer",
    "roles/run.developer",
  ])
  to = google_project_iam_member.deployer[each.value]
  id = "${local.p} ${each.value} serviceAccount:${local.dep_sa}"
}

import {
  for_each = toset(["roles/storage.objectAdmin", "roles/storage.legacyBucketReader"])
  to       = google_storage_bucket_iam_member.deployer_build_source[each.value]
  id       = "b/${local.p}_cloudbuild ${each.value} serviceAccount:${local.dep_sa}"
}

import {
  to = google_artifact_registry_repository_iam_member.deployer_reader
  id = "projects/${local.p}/locations/${local.region}/repositories/docagent roles/artifactregistry.reader serviceAccount:${local.dep_sa}"
}

import {
  for_each = {
    cloud_build = local.cloud_build_sa
    run         = local.run_sa
    front       = local.fr_sa
  }
  to = google_service_account_iam_member.deployer_acts_as[each.key]
  id = "projects/${local.p}/serviceAccounts/${each.value} roles/iam.serviceAccountUser serviceAccount:${local.dep_sa}"
}

import {
  to = google_iam_workload_identity_pool.github
  id = "projects/${local.p}/locations/global/workloadIdentityPools/github"
}

import {
  to = google_iam_workload_identity_pool_provider.repo
  id = "projects/${local.p}/locations/global/workloadIdentityPools/github/providers/docagent-repo"
}

import {
  to = google_service_account_iam_member.github_is_deployer
  id = "projects/${local.p}/serviceAccounts/${local.dep_sa} roles/iam.workloadIdentityUser principalSet://iam.googleapis.com/projects/${local.project_number}/locations/global/workloadIdentityPools/github/attribute.repository/${local.github_repo}"
}

import {
  to = google_cloud_run_v2_service.api
  id = local.api_id
}

import {
  to = google_cloud_run_v2_service.front
  id = local.fr_id
}

import {
  for_each = {
    front    = local.fr_sa
    deployer = local.dep_sa
  }
  to = google_cloud_run_v2_service_iam_member.api_invoker[each.key]
  id = "${local.api_id} roles/run.invoker serviceAccount:${each.value}"
}

import {
  to = google_cloud_run_v2_service_iam_member.front_iap
  id = "${local.fr_id} roles/run.invoker serviceAccount:${local.iap_agent}"
}

import {
  to = google_iap_web_cloud_run_service_iam_member.demo_group
  id = "projects/${local.p}/iap_web/cloud_run-${local.region}/services/docagent-front roles/iap.httpsResourceAccessor group:docagent-demo@googlegroups.com"
}
