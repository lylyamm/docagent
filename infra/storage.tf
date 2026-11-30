# The search index and the corpus PDFs, copied to the API's disk at start-up.
resource "google_storage_bucket" "index" {
  name                        = "docagent-lilia-index"
  location                    = "EUROPE-WEST9"
  uniform_bucket_level_access = true

  lifecycle {
    prevent_destroy = true
  }
}

# Terraform's own state (created by hand once: Terraform cannot store its state in a
# bucket it has not created yet). Versioned, so a broken state can be rolled back.
resource "google_storage_bucket" "tfstate" {
  name                        = "docagent-lilia-tfstate"
  location                    = "EUROPE-WEST9"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {
    enabled = true
  }

  lifecycle {
    prevent_destroy = true
  }
}
