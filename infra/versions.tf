# Terraform and the Google provider. The state lives in a versioned bucket, never in git.
terraform {
  required_version = ">= 1.7" # import blocks with for_each

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
  }

  backend "gcs" {
    bucket = "docagent-lilia-tfstate"
    prefix = "infra"
  }
}

provider "google" {
  project = local.project
  region  = local.region
}
