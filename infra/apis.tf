# The APIs the project uses. Never disabled by Terraform: other resources depend on them.
resource "google_project_service" "api" {
  for_each = local.apis

  service            = each.value
  disable_on_destroy = false
}
