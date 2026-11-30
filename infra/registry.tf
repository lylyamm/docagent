# The images, one per commit. Only the 3 most recent are kept.
resource "google_artifact_registry_repository" "docagent" {
  location      = local.region
  repository_id = "docagent"
  description   = "DocAgent images"
  format        = "DOCKER"

  cleanup_policy_dry_run = false

  cleanup_policies {
    id     = "keep-last-3"
    action = "KEEP"
    most_recent_versions {
      keep_count = 3
    }
  }

  cleanup_policies {
    id     = "delete-older"
    action = "DELETE"
    condition {
      tag_state  = "ANY"
      older_than = "86400s"
    }
  }
}
