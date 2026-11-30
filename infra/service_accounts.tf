# One identity per program, each with only the rights it needs.
resource "google_service_account" "run" {
  account_id   = "docagent-run" # the API
  display_name = "DocAgent on Cloud Run"
}

resource "google_service_account" "front" {
  account_id   = "docagent-front" # the Streamlit front end
  display_name = "DocAgent front"
}

resource "google_service_account" "deployer" {
  account_id   = "docagent-deployer" # GitHub Actions, through Workload Identity Federation
  display_name = "DocAgent deployer (GitHub Actions)"
}
