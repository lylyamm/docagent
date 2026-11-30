# The secrets themselves, not their values: the values are added in the console and never
# reach Terraform's state.
resource "google_secret_manager_secret" "secret" {
  for_each = local.secrets

  secret_id = each.value

  replication {
    auto {}
  }

  lifecycle {
    prevent_destroy = true
  }
}
